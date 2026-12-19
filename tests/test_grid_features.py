import cv2
import numpy as np

from src.grid_features import describe_grid


def test_grid_descriptor_retains_a_local_break():
    grid = np.full((192, 192), 210, dtype=np.uint8)
    for position in range(12, 192, 24):
        cv2.line(grid, (position, 0), (position, 191), 30, 3)
        cv2.line(grid, (0, position), (191, position), 30, 3)
    broken = grid.copy()
    broken[63:82, 81:88] = 210

    normal_features = describe_grid(grid)
    broken_features = describe_grid(broken)

    assert normal_features.shape == broken_features.shape == (28,)
    assert np.isfinite(broken_features).all()
    # The strongest 5x5 residual responds to one break in an otherwise regular grid.
    assert broken_features[12] > normal_features[12]


def test_grid_descriptor_retains_a_break_on_the_border():
    grid = np.full((192, 192), 210, dtype=np.uint8)
    for position in range(12, 192, 24):
        cv2.line(grid, (position, 0), (position, 191), 30, 3)
        cv2.line(grid, (0, position), (191, position), 30, 3)
    broken = grid.copy()
    broken[:10, 81:88] = 210

    normal_features = describe_grid(grid, include_edges=True)
    broken_features = describe_grid(broken, include_edges=True)

    assert normal_features.shape == broken_features.shape == (37,)
    assert np.isfinite(broken_features).all()
    assert broken_features[21] > normal_features[21]
