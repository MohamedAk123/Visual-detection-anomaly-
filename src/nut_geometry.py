"""Compare the four arms of a metal nut after centering on the bore."""

import cv2
import numpy as np


def nut_geometry(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, metal = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(metal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(3, dtype=np.float32)
    outline = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(outline)
    if radius < 8:
        return np.zeros(3, dtype=np.float32)

    x, y = round(cx), round(cy)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(255 - metal)
    hole = labels[y, x]
    hole_area = stats[hole, cv2.CC_STAT_AREA]
    if hole > 0 and 0.01 * radius ** 2 < hole_area < 0.5 * radius ** 2:
        cx, cy = centers[hole]

    silhouette = np.zeros_like(gray)
    cv2.drawContours(silhouette, [outline], -1, 255, cv2.FILLED)
    polar_options = (128, 360), (cx, cy), radius * 1.15
    flags = cv2.WARP_POLAR_LINEAR | cv2.WARP_FILL_OUTLIERS
    shape = cv2.warpPolar(silhouette, *polar_options, flags)
    radii = np.max(np.where(shape > 0, np.arange(shape.shape[1]), 0), axis=1).reshape(4, 90)
    radial_deviation = np.abs(radii - np.median(radii, axis=0)) / shape.shape[1]

    colors = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    polar = cv2.warpPolar(colors, *polar_options, flags | cv2.INTER_LINEAR).reshape(4, 90, 128, 3)
    interior = (shape.reshape(4, 90, 128) > 0).all(axis=0)
    interior[:, :28] = False
    interior = cv2.erode(interior.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    difference = np.abs(polar - np.median(polar, axis=0))[:, interior]
    chroma = np.quantile(np.linalg.norm(difference[..., 1:], axis=-1), 0.995) if difference.size else 0.0
    illumination = np.quantile(difference[..., 0], 0.995) if difference.size else 0.0
    return np.array([np.quantile(radial_deviation, 0.99), chroma, illumination], dtype=np.float32)
