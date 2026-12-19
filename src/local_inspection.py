"""Normal-only inspection by comparing local and whole-image ResNet features."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from threading import Lock

import cv2
import joblib
import numpy as np

from src.preprocessing import PreprocessingConfig
from src.representation import read_color


LOCAL_MODEL = "local_similarity"
LOCAL_SCHEMA = "resnet18_v1_spatial_and_global_neighbors_v1"
SPATIAL_SCHEMA = "resnet18_multiscale_patch_neighbors_v3"
BACKBONE_FILE = "resnet18-v1-7.onnx"
BACKBONE_SHA256 = "4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c"
IMAGE_CONFIG = PreprocessingConfig(256, 256)
SCREW_INPUT = PreprocessingConfig(768, 768)
MAX_REFERENCE_PATCHES = 4096
MAX_REGIONS = 6
FEATURE_LAYERS = tuple(f"onnx_node!resnetv15_stage{stage}_relu1_fwd" for stage in (1, 2, 3))
_NETWORK_LOCK = Lock()


class BackboneError(RuntimeError):
    """The pretrained feature extractor is missing or incompatible."""


@lru_cache(maxsize=3)
def _load_network(path: Path, modified: int, input_shape: tuple[int, int]):
    # OpenCV DNN reuses shape-dependent buffers. Switching sizes on the same Net can
    # change the feature maps even for identical pixels, invalidating calibrated scores.
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != BACKBONE_SHA256:
            raise BackboneError(f"Invalid ResNet18 weights: {path}")
    try:
        return cv2.dnn.readNetFromONNX(str(path))
    except cv2.error as exc:
        raise BackboneError(f"Cannot load ResNet18: {path}") from exc


def _unit_vectors(vectors: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8))


@lru_cache(maxsize=3)
def _projection(channels: int) -> np.ndarray:
    return np.random.default_rng(42 + channels).standard_normal((channels, 24), dtype=np.float32)


def _feature_maps(bgr: np.ndarray, backbone_path: Path):
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255
    rgb -= np.array((0.485, 0.456, 0.406), dtype=np.float32)
    rgb /= np.array((0.229, 0.224, 0.225), dtype=np.float32)
    with _NETWORK_LOCK:
        network = _load_network(backbone_path, backbone_path.stat().st_mtime_ns, bgr.shape[:2])
        network.setInput(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
        return network.forward(FEATURE_LAYERS)


def embeddings(image_path: Path, backbone_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Describe overlapping regions without dropping the image borders."""
    layers = _feature_maps(read_color(image_path, IMAGE_CONFIG), backbone_path)

    local_parts, global_parts = [], []
    for output in layers:
        layer = np.ascontiguousarray(output[0].transpose(1, 2, 0))
        global_parts.append(_unit_vectors(np.r_[layer.mean(axis=(0, 1)), layer.std(axis=(0, 1))]))
        pooled = cv2.blur(layer, (3, 3))
        resized = cv2.resize(pooled, (32, 32), interpolation=cv2.INTER_LINEAR)
        projected = cv2.gemm(resized.reshape(32 * 32, -1), _projection(layer.shape[-1]), 1, None, 0)
        local_parts.append(_unit_vectors(projected))
    return _unit_vectors(np.concatenate(local_parts, axis=1)), _unit_vectors(np.concatenate(global_parts))


def _nearest_distance(vectors: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # Unit vectors turn nearest squared Euclidean distance into 2 - 2 * cosine similarity.
    maxima = []
    for start in range(0, len(vectors), 128):
        similarities = cv2.gemm(vectors[start:start + 128], reference, 1, None, 0, flags=cv2.GEMM_2_T)
        maxima.append(similarities.max(axis=1))
    return np.sqrt(np.maximum(0, 2 - 2 * np.concatenate(maxima)))


def distances(features: tuple[np.ndarray, np.ndarray], bank: np.ndarray, global_bank: np.ndarray) -> np.ndarray:
    patches, whole = features
    local_distances = _nearest_distance(patches, bank)
    count = max(1, len(local_distances) // 100)
    return np.array([np.partition(local_distances, -count)[-count:].mean(),
                     _nearest_distance(whole[None], global_bank)[0]])


@dataclass(frozen=True)
class LocalInspection:
    category: str
    bank: np.ndarray
    global_bank: np.ndarray
    scales: np.ndarray
    threshold: float
    provenance: dict
    versions: dict
    schema: str = LOCAL_SCHEMA
    image_config = IMAGE_CONFIG

    def score(self, features: tuple[np.ndarray, np.ndarray]) -> float:
        return float(np.max(distances(features, self.bank, self.global_bank) / self.scales))

    def score_image(self, path: Path, backbone_path: Path) -> float:
        return self.score(embeddings(path, backbone_path))

    def predict_image(self, path: str | Path, backbone_path: Path) -> dict:
        return _prediction(self.category, self.score_image(Path(path), backbone_path), self.threshold)


def _prediction(category: str, score: float, threshold: float) -> dict:
    label = int(score > threshold)
    return {"category": category, "models": {LOCAL_MODEL: {
        "score": score, "threshold": threshold, "label": label,
        "decision": "anomaly" if label else "normal",
    }}}


def spatial_config(category: str) -> PreprocessingConfig:
    if category == "screw":
        return PreprocessingConfig(256, 640)
    return PreprocessingConfig(320, 320)


def _silhouette(image: np.ndarray, *, dark_object: bool) -> np.ndarray | None:
    """Estimate a single part against a uniform background, falling back to the full image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mode = cv2.THRESH_BINARY_INV if dark_object else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    if not 0.01 * gray.size <= cv2.contourArea(outline) <= 0.95 * gray.size:
        return None
    return outline


def _patch_mask(image: np.ndarray, outline: np.ndarray | None, affine: np.ndarray | None = None,
                size: tuple[int, int] | None = None) -> np.ndarray | None:
    if outline is None:
        return None
    # Keep a margin of one descriptor around the part, including damaged edges.
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [outline], -1, 255, cv2.FILLED)
    if affine is not None:
        mask = cv2.warpAffine(mask, affine, size, flags=cv2.INTER_NEAREST)
    height, width = mask.shape
    mask = cv2.resize(mask, (width // 8, height // 8), interpolation=cv2.INTER_AREA)
    return cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8)) > 0


def _align_screw(image: np.ndarray, config: PreprocessingConfig) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Orient the widest end left so head, shank and threads have consistent positions."""
    outline = _silhouette(image, dark_object=True)
    size = (config.width, config.height)
    if outline is None:
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA), None, None
    points = outline[:, 0, :].astype(np.float32)
    center, axes = cv2.PCACompute(points, mean=None)
    x, y = ((points - center) @ axes.T).T
    end = np.ptp(x) * 0.22
    if np.ptp(y[x < x.min() + end]) < np.ptp(y[x > x.max() - end]):
        axes *= -1
        x, y = -x, -y
    midpoint = np.array([x.min() + x.max(), y.min() + y.max()]) / 2
    scale = min(0.90 * config.width / np.ptp(x), 0.92 * config.height / np.ptp(y))
    rotation = axes * scale
    offset = np.array(size) / 2 - rotation @ center[0] - midpoint * scale
    affine = np.column_stack((rotation, offset))
    aligned = cv2.warpAffine(image, affine, size, borderMode=cv2.BORDER_REPLICATE)
    return aligned, _patch_mask(image, outline, affine, size), affine


def spatial_features(path: Path, backbone: Path, category: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return the stride-8 descriptors, optional foreground mask and source-to-model alignment."""
    config = spatial_config(category)
    affine = None
    if category == "screw":
        image, mask, affine = _align_screw(read_color(path, SCREW_INPUT), config)
    else:
        image = read_color(path, config)
        mask = None
        if category in {"capsule", "pill", "hazelnut", "metal_nut"}:
            mask = _patch_mask(image, _silhouette(image, dark_object=category == "capsule"))
    size = (config.width // 8, config.height // 8)
    parts = []
    for output in _feature_maps(image, backbone):
        layer = np.ascontiguousarray(output[0].transpose(1, 2, 0))
        pooled = cv2.blur(layer, (3, 3))
        parts.append(_unit_vectors(cv2.resize(pooled, size, interpolation=cv2.INTER_LINEAR)))
    return np.concatenate(parts, axis=2), mask, affine


def describe_deep(path: Path, backbone: Path, category: str) -> np.ndarray:
    """Strongest response of each channel over the part: small defects are not averaged out."""
    features, mask, _ = spatial_features(path, backbone, category)
    vectors = features[mask] if mask is not None and mask.any() else features.reshape(-1, features.shape[-1])
    return vectors.max(axis=0)


def describe_deviation(field: np.ndarray) -> np.ndarray:
    """Summarize how far the most atypical regions are from normal, from one region to a hundred."""
    active = np.sort(field[field > 0])[::-1]
    if not active.size:
        raise ValueError("The response map is empty.")
    levels = [active[:count].mean() for count in (1, 3, 10, 30, 100)]
    return np.log(np.array([*levels, np.median(active)], dtype=np.float64))


def _image_score(field: np.ndarray) -> float:
    # Small scratches affect few regions. Average only the three strongest responses.
    return float(np.partition(field.ravel(), -3)[-3:].mean())


def project_response(field: np.ndarray, affine: np.ndarray | None) -> np.ndarray:
    """Bring the response back to the photo frame before any region is measured."""
    # The outermost descriptors can be influenced by the network's padding.
    response = field.astype(np.float32, copy=True)
    response[[0, -1], :] *= 0.9
    response[:, [0, -1]] *= 0.9
    photo = (SCREW_INPUT.width, SCREW_INPUT.height)
    if affine is None:
        return cv2.resize(response, photo, interpolation=cv2.INTER_LINEAR)
    height, width = response.shape
    response = cv2.resize(response, (width * 8, height * 8), interpolation=cv2.INTER_LINEAR)
    return cv2.warpAffine(response, affine, photo, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def anomaly_boxes(field: np.ndarray, affine: np.ndarray | None, baseline: float, region_threshold: float,
                  *, require_region: bool = False) -> list[dict]:
    """Frame every region exceeding the level calibrated on normal images.

    Each peak is delimited relative to its own height, so a strong defect neither hides
    a weaker one nor inflates its frame. Coordinates are normalized to the original image.
    With `require_region`, an image already in alert keeps its main peak, if it has one.
    """
    active = field[field > 0]
    if not active.size or field.max() <= 1.1 * np.median(active):
        return []  # A uniform response does not locate anything.
    response = project_response(field, affine)
    height, width = response.shape
    peaks = (response >= cv2.dilate(response, np.ones((49, 49), np.uint8))) & (response >= region_threshold)
    ys, xs = np.where(peaks & (response > baseline))
    limit = MAX_REGIONS
    if not len(ys):
        if not require_region:
            return []
        ys, xs = (np.array([v]) for v in np.unravel_index(response.argmax(), response.shape))
        limit = 1
    boxes = []
    for i in np.argsort(-response[ys, xs], kind="stable"):
        y, x = int(ys[i]), int(xs[i])
        if any(left <= x < right and top <= y < bottom for left, top, right, bottom in boxes):
            continue
        # Below the calibrated level, the main peak only has its own height as a reference.
        floor = baseline + 0.5 * (min(region_threshold, float(response[y, x])) - baseline)
        level = max(floor, baseline + 0.5 * (float(response[y, x]) - baseline))
        _, labels, stats, _ = cv2.connectedComponentsWithStats((response >= level).astype(np.uint8))
        left, top, w, h, _ = map(int, stats[labels[y, x]])
        box = (max(0, left - 4), max(0, top - 4), min(width, left + w + 4), min(height, top + h + 4))
        boxes = _merge_box(boxes, box)
        if len(boxes) == limit:
            break
    return [{"x": l / width, "y": t / height, "width": (r - l) / width, "height": (b - t) / height}
            for l, t, r, b in boxes]


def _merge_box(boxes: list[tuple], box: tuple) -> list[tuple]:
    """Add a frame, absorbing those sharing at least 30% of the smaller one."""
    remaining = list(boxes)
    index = 0
    while index < len(remaining):
        other = remaining[index]
        w = min(box[2], other[2]) - max(box[0], other[0])
        h = min(box[3], other[3]) - max(box[1], other[1])
        smaller = min((b[2] - b[0]) * (b[3] - b[1]) for b in (box, other))
        if w > 0 and h > 0 and w * h > 0.3 * smaller:
            box = (min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3]))
            remaining.pop(index)
            index = 0
        else:
            index += 1
    return [*remaining, box]


@dataclass(frozen=True)
class SpatialInspection:
    """Distance to the closest normal patches, relative to the usual distance at each position."""
    category: str
    bank: np.ndarray
    typical: np.ndarray
    threshold: float
    baseline: float
    region_threshold: float
    provenance: dict
    versions: dict
    schema: str = SPATIAL_SCHEMA

    @property
    def image_config(self) -> PreprocessingConfig:
        return spatial_config(self.category)

    def response_map(self, path: Path, backbone_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
        features, mask, affine = spatial_features(path, backbone_path, self.category)
        relative = patch_distances(features, self.bank) / self.typical
        smoothed = cv2.GaussianBlur(relative, (3, 3), 0.7)
        if mask is not None:
            smoothed[~mask] = 0
        return smoothed, affine

    def score_image(self, path: Path, backbone_path: Path) -> float:
        return _image_score(self.response_map(path, backbone_path)[0])

    def predict_image(self, path: str | Path, backbone_path: Path, *, auxiliary: bool = False) -> dict:
        field, affine = self.response_map(Path(path), backbone_path)
        score = _image_score(field)
        alert = score > self.threshold
        result = _prediction(self.category, score, self.threshold)
        if alert or auxiliary:
            result["localization"] = {
                "source": "resnet18", "above_threshold": alert,
                "boxes": anomaly_boxes(field, affine, self.baseline, self.region_threshold, require_region=alert),
            }
        return result


def patch_distances(features: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Euclidean distance from each patch to its closest normal reference."""
    vectors = features.reshape(-1, features.shape[-1])
    norms = np.sum(bank * bank, axis=1)
    closest = [(np.sum(part * part, axis=1)[:, None] + norms - 2 * part @ bank.T).min(axis=1)
               for part in (vectors[start:start + 1024] for start in range(0, len(vectors), 1024))]
    return np.sqrt(np.maximum(0, np.concatenate(closest))).reshape(features.shape[:2])


def load_local(path: Path) -> LocalInspection | SpatialInspection:
    model = joblib.load(path)
    schemas = {LocalInspection: LOCAL_SCHEMA, SpatialInspection: SPATIAL_SCHEMA}
    if type(model) not in schemas or model.schema != schemas[type(model)] or not np.isfinite(model.threshold):
        raise ValueError("Unsupported local inspection artifact.")
    return model
