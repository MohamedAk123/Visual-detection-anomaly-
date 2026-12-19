"""Image-level descriptors that retain local deviations in a repeating grid."""

import cv2
import numpy as np


GRID_SCHEMA = "grid_v1_periodic_residuals_mesh_geometry"
GRID_EDGES_SCHEMA = "grid_v2_periodic_residuals_mesh_geometry_and_edges"


def _periodic_residuals(gray: np.ndarray, include_edges: bool) -> np.ndarray:
    """Compare the texture with translated copies aligned to the grid pattern."""
    texture = gray.astype(np.float32) / 255
    texture -= cv2.GaussianBlur(texture, (0, 0), 12)
    height, width = texture.shape
    radius = min(height, width) // 6
    spectrum = np.fft.rfft2(texture, s=(2 * height, 2 * width), axes=(0, 1))
    correlation = np.fft.fftshift(np.fft.irfft2(np.abs(spectrum) ** 2, axes=(0, 1)))
    offsets = np.arange(-radius, radius + 1)
    overlap = (height - np.abs(offsets[:, None])) * (width - np.abs(offsets))
    correlation = correlation[height - radius:height + radius + 1,
                              width - radius:width + radius + 1] / overlap
    distance_squared = offsets[:, None] ** 2 + offsets ** 2
    peaks = correlation == cv2.dilate(correlation, np.ones((7, 7), np.uint8))
    peaks &= (distance_squared >= 12 ** 2) & (distance_squared <= radius ** 2)
    peaks &= (offsets[:, None] > 0) | ((offsets[:, None] == 0) & (offsets > 0))
    rows, cols = np.where(peaks)
    strongest = np.argsort(-correlation[rows, cols], kind="stable")[:3]
    inner = texture[radius:-radius, radius:-radius]
    offsets_at_peaks = zip(offsets[rows[strongest]], offsets[cols[strongest]])
    shifts = [(dy, dx) for row, col in offsets_at_peaks for dy, dx in ((row, col), (-row, -col))]
    neighbors = [texture[radius + dy:height - radius + dy, radius + dx:width - radius + dx]
                 for dy, dx in shifts]
    reference = np.median(neighbors, axis=0) if neighbors else np.zeros_like(inner)
    residual = inner - reference
    # Smooth in small neighborhoods so isolated lighting noise contributes less.
    magnitudes = [cv2.blur(np.abs(residual), (size, size)) for size in (5, 13, 25)]
    interior = np.quantile(magnitudes, (0.5, 0.95, 0.99, 0.999, 1), axis=(1, 2)).ravel()
    if not include_edges:
        return interior
    return np.r_[interior, _edge_residuals(texture, radius, shifts)]


def _edge_residuals(texture: np.ndarray, radius: int, shifts: list[tuple[int, int]]) -> np.ndarray:
    """At the border use the periodic neighbors that are inside the image."""
    height, width = texture.shape
    border = np.ones(texture.shape, dtype=bool)
    border[radius:-radius, radius:-radius] = False
    rows, cols = np.where(border)
    neighbors = np.full((len(shifts), len(rows)), np.nan, dtype=np.float32)
    for index, (dy, dx) in enumerate(shifts):
        y, x = rows + dy, cols + dx
        valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        neighbors[index, valid] = texture[y[valid], x[valid]]

    # Ignore isolated positions with no periodic neighbor instead of inventing pixels.
    usable = np.isfinite(neighbors).any(axis=0)
    if not usable.any():
        return np.zeros(9)
    differences = np.abs(texture[rows[usable], cols[usable]] - np.nanmedian(neighbors[:, usable], axis=0))
    residuals = np.zeros_like(texture)
    residuals[rows[usable], cols[usable]] = differences
    weights = np.zeros_like(texture)
    weights[rows[usable], cols[usable]] = 1
    magnitudes = []
    for size in (5, 13, 25):
        kernel = (size, size)
        support = cv2.blur(weights, kernel)[border][usable]
        magnitudes.append(cv2.blur(residuals, kernel)[border][usable] / support)
    return np.quantile(magnitudes, (0.99, 0.999, 1), axis=1).ravel()


def _mesh_geometry(gray: np.ndarray) -> np.ndarray:
    """Quantify small, merged and distorted openings relative to a typical cell."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, openings = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, _, cells, _ = cv2.connectedComponentsWithStats(openings, connectivity=4)
    left, top, width, height, area = cells[1:].T
    valid = ((left > 0) & (top > 0) & (left + width < gray.shape[1])
             & (top + height < gray.shape[0]) & (area >= 16))
    area, width, height = area[valid], width[valid], height[valid]
    if not len(area):
        return np.zeros(13)
    ratios = np.stack((area / np.median(area), width / np.median(width),
                       height / np.median(height), area / (width * height)))
    return np.r_[len(area), np.quantile(ratios, (0.05, 0.95, 1), axis=1).ravel()]


def describe_grid(gray: np.ndarray, *, include_edges: bool = False) -> np.ndarray:
    """Keep extreme local changes in the same fixed-length vector for every image."""
    if min(gray.shape) < 96:
        raise ValueError("The grid profile requires image dimensions of at least 96 pixels.")
    return np.concatenate((_periodic_residuals(gray, include_edges), _mesh_geometry(gray))).astype(np.float32)
