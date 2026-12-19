"""Local FastAPI boundary for Next.js: trusted models, measured results and images."""

import csv
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from src.extract_dataset import CATEGORIES
from src.local_inspection import BACKBONE_FILE, LOCAL_MODEL, BackboneError, SpatialInspection, load_local
from src.models import load_bundle
from src.predict import predict_image

COLLECTIONS = {"baseline": ("mvtec_baseline", "Baseline"),
               "refined": ("mvtec_refined", "Validation synthétique"),
               "resnet": ("mvtec_resnet_local", "Classiques + ResNet18"),
               "grid": ("mvtec_grid", "Grille · Analyse locale")}
MAX_UPLOAD = 10 * 1024 * 1024


def create_app(project_root: str | Path | None = None) -> FastAPI:
    """Build an independently testable API; no training or artifact uploads exposed."""
    root = Path(project_root or os.environ.get("VAD_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
    app = FastAPI(title="Visual Anomaly Detection API", version="1.0.0")
    collection_sources = COLLECTIONS.copy()
    backbone = root / "models" / BACKBONE_FILE
    if backbone.is_file():
        for directory in ("mvtec_spatial", "mvtec_local"):
            reports = root / "reports" / directory
            if not all((reports / name).is_file() for name in ("summary.json", "summary.csv")):
                continue
            if directory == "mvtec_spatial":
                summary = json.loads((reports / "summary.json").read_text(encoding="utf-8"))
                if set(summary["categories"]) != set(CATEGORIES) or not all(
                    (root / "models" / directory / f"{cat}.joblib").is_file() for cat in CATEGORIES
                ):
                    continue
            collection_sources["local"] = (directory, "Analyse locale")
            break
    grid_directory = "mvtec_grid_edges"
    if all((root / path).is_file() for path in (
        f"models/{grid_directory}/grid.joblib",
        f"reports/{grid_directory}/summary.json",
        f"reports/{grid_directory}/summary.csv",
    )):
        collection_sources["grid"] = (grid_directory, COLLECTIONS["grid"][1])

    def collection_path(collection: str):
        if collection not in collection_sources:
            raise HTTPException(404, "Collection inconnue.")
        return collection_sources[collection][0]

    def category_name(category: str):
        if category not in CATEGORIES:
            raise HTTPException(404, "Catégorie inconnue.")
        return category

    def model_path(collection: str, category: str):
        path = root / "models" / collection_path(collection) / f"{category_name(category)}.joblib"
        if not path.is_file():
            raise HTTPException(404, "Modèle indisponible pour cette catégorie.")
        return path

    @lru_cache(maxsize=8)
    def cached_bundle(path: str, modified: int, collection: str):
        return load_local(Path(path)) if collection == "local" else load_bundle(path)

    def get_bundle(collection: str, category: str):
        path = model_path(collection, category)
        try:
            return cached_bundle(str(path), path.stat().st_mtime_ns, collection)
        except ValueError as exc:
            raise HTTPException(503, f"Modèle incompatible : {exc}") from exc

    def read_json(path: Path):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/catalog")
    def catalog():
        collections = []
        for key, (directory, label) in collection_sources.items():
            categories = [category for category in CATEGORIES if (root / "models" / directory / f"{category}.joblib").is_file()]
            if not categories:
                continue
            tracking = read_json(root / "reports" / directory / "mlflow_runs.json")
            public_tracking = ({key: tracking[key] for key in ("experiment_id", "parent_run_id")}
                               if tracking else None)
            collections.append({"id": key, "label": label, "categories": categories,
                                "models_count": len(categories) * (1 if key == "local" else 2),
                                "tracking": public_tracking})
        return {"collections": collections, "total_models": sum(c["models_count"] for c in collections),
                "category_count": len(set(category for c in collections for category in c["categories"])),
                "mlflow_url": os.environ.get("VAD_MLFLOW_URL", "http://127.0.0.1:5000")}

    @app.get("/api/results/{collection}")
    def results(collection: str):
        folder = root / "reports" / collection_path(collection)
        summary = read_json(folder / "summary.json")
        if summary is None or not (folder / "summary.csv").is_file():
            raise HTTPException(404, "Évaluation indisponible pour cette collection.")
        with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
            rows = []
            for row in csv.DictReader(stream):
                converted = {key: value if key in ("category", "model") else float(value) if value else None
                             for key, value in row.items()}
                rows.append(converted)
        return {"summary": summary, "rows": rows, "exploratory": collection != "baseline"}

    @app.get("/api/models/{collection}/{category}")
    def details(collection: str, category: str):
        bundle = get_bundle(collection, category)
        if collection == "local":
            if isinstance(bundle, SpatialInspection):
                parameters = {"extracteur": "ResNet18", "régions analysées": bundle.typical.size,
                              "images de référence": bundle.provenance["n_train"],
                              "alignement des vis": "oui" if category == "screw" else "sans objet"}
            else:
                parameters = {"extracteur": "ResNet18", "zones de référence": len(bundle.bank),
                              "images de référence": len(bundle.global_bank)}
            return {"category": category, "profile": "local", "feature_schema": bundle.schema,
                    "versions": bundle.versions, "height": bundle.image_config.height, "width": bundle.image_config.width,
                    "counts": {key: bundle.provenance.get(key) for key in
                               ("n_train", "n_validation", "n_features")},
                    "models": {LOCAL_MODEL: {"threshold": bundle.threshold, "parameters": parameters}}}
        models = {}
        for name, model in bundle.models.items():
            parameters = model.pipeline.named_steps["estimator"].get_params()
            models[name] = {"threshold": model.threshold, "parameters": {
                key: parameters[key] for key in ("nu", "gamma", "kernel", "n_estimators", "max_features", "random_state")
                if key in parameters}}
        return {"category": category, "profile": bundle.features.profile,
                "feature_schema": bundle.feature_schema, "versions": bundle.versions,
                "height": bundle.preprocessing.height, "width": bundle.preprocessing.width,
                "counts": {key: bundle.provenance.get(key) for key in
                           ("n_train", "n_validation", "n_selection", "n_calibration", "n_features")},
                "models": models}

    def example_file(category: str, defect: str, filename: str):
        folder = root / "data/raw/mvtec_ad" / category_name(category) / "test"
        path = (folder / defect / filename).resolve()
        if (not path.is_relative_to(folder.resolve()) or not path.is_file()
                or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}):
            raise HTTPException(404, "Image introuvable.")
        return path

    def annotation_file(category: str, defect: str, filename: str) -> Path | None:
        folder = root / "data/raw/mvtec_ad" / category_name(category) / "ground_truth"
        path = (folder / defect / f"{Path(filename).stem}_mask.png").resolve()
        if defect == "good" or not path.is_relative_to(folder.resolve()) or not path.is_file():
            return None
        return path

    @app.get("/api/examples/{category}")
    def examples(category: str):
        folder = root / "data/raw/mvtec_ad" / category_name(category) / "test"
        images = []
        for group in sorted(folder.glob("*"), key=lambda p: (p.name != "good", p.name)):
            if not group.is_dir():
                continue
            for path in sorted(group.glob("*.png"))[:3 if group.name == "good" else 2]:
                images.append({"id": f"{group.name}/{path.name}", "filename": path.name,
                               "defect_type": group.name, "label": int(group.name != "good"),
                               "annotation_url": (f"/api/annotation/{category}/{group.name}/{path.name}"
                                                  if annotation_file(category, group.name, path.name) else None),
                               "url": f"/api/image/{category}/{group.name}/{path.name}"})
        return {"images": images[:18]}

    @app.get("/api/image/{category}/{defect}/{filename}")
    def image(category: str, defect: str, filename: str):
        return FileResponse(example_file(category, defect, filename))

    @app.get("/api/annotation/{category}/{defect}/{filename}")
    def annotation(category: str, defect: str, filename: str):
        """Optional gallery reference. Inference has no access to the example ID or the mask."""
        example_file(category, defect, filename)
        path = annotation_file(category, defect, filename)
        if path is None:
            raise HTTPException(404, "Annotation indisponible.")
        data = np.fromfile(path, np.uint8)
        mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
        if mask is None or not mask.any():
            raise HTTPException(404, "Annotation indisponible.")
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        return {"width": mask.shape[1], "height": mask.shape[0],
                "contours": [points[:, 0].tolist() for points in contours]}

    async def read_upload(image: UploadFile):
        data = await image.read(MAX_UPLOAD + 1)
        await image.close()
        if not data:
            raise HTTPException(400, "L’image est vide.")
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "L’image dépasse la limite de 10 Mo.")
        return data

    @app.post("/api/preview")
    async def preview(image: UploadFile = File(...)):
        """An oriented-as-decoded PNG for browsers without native TIFF support."""
        data = await read_upload(image)

        def render():
            try:
                pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                if pixels is None or pixels.dtype != np.uint8:
                    raise ValueError
                scale = min(1.0, 2048 / max(pixels.shape[:2]))
                if scale < 1:
                    h, w = pixels.shape[:2]
                    pixels = cv2.resize(pixels, (max(1, round(w * scale)), max(1, round(h * scale))),
                                        interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".png", pixels)
                if not ok:
                    raise ValueError
                return Response(encoded.tobytes(), media_type="image/png")
            except (ValueError, cv2.error) as exc:
                raise HTTPException(400, "Aperçu indisponible.") from exc

        return await run_in_threadpool(render)

    @app.post("/api/predict")
    async def predict(collection: str = Form(...), category: str = Form(...), image: UploadFile = File(...)):
        bundle = get_bundle(collection, category)
        data = await read_upload(image)

        def inference():
            start = time.perf_counter()
            with TemporaryDirectory(prefix="vad-api-") as temp:
                path = Path(temp) / "image.png"
                path.write_bytes(data)
                try:
                    if collection == "local":
                        result = bundle.predict_image(path, backbone)
                        # Shown for comparison only: the local model keeps the decision and frames.
                        result["references"] = None
                        for reference in ("resnet", "refined"):
                            try:
                                result["references"] = predict_image(get_bundle(reference, category), path, backbone)["models"]
                                result["references_collection"] = collection_sources[reference][1]
                                break
                            except (BackboneError, FileNotFoundError, ValueError, cv2.error, HTTPException):
                                continue
                    else:
                        result = predict_image(bundle, path, backbone)
                        # Classical models provide a decision only. For alerts, the spatial
                        # model can suggest a region without changing either classical score.
                        if (any(model["label"] for model in result["models"].values())
                                and collection_sources.get("local", (None,))[0] == "mvtec_spatial"):
                            try:
                                local = get_bundle("local", category)
                                spatial = local.predict_image(path, backbone, auxiliary=True)
                                result["localization"] = spatial["localization"]
                            except (BackboneError, FileNotFoundError, ValueError, cv2.error, HTTPException):
                                # A missing auxiliary extractor must not suppress a valid decision.
                                result["localization"] = None
                except (BackboneError, FileNotFoundError) as exc:
                    raise HTTPException(503, "Extracteur de caractéristiques indisponible.") from exc
                except (ValueError, cv2.error) as exc:
                    raise HTTPException(400, "Image invalide : utilisez une image PNG, JPEG, BMP ou TIFF 8 bits.") from exc
            return {**result, "collection": collection, "profile": "local" if collection == "local" else bundle.features.profile,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                    "request_id": uuid4().hex}

        return await run_in_threadpool(inference)

    return app


app = create_app()
