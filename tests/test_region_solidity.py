"""The integer hull count must match scikit-image's solidity exactly."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

from biocounter.core.geometry import region_solidity


def test_region_solidity_matches_regionprops() -> None:
    rng = np.random.default_rng(0)
    # Thin lines, single pixels, ragged blobs and regions with empty rows.
    shapes = [np.ones((1, 1), bool), np.ones((1, 7), bool), np.eye(9, dtype=bool)]
    shapes.append(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]], bool))
    for density in (0.35, 0.5, 0.65, 0.8):
        noise = ndi.gaussian_filter(rng.random((160, 160)), 1.5)
        labels, _ = ndi.label(noise > np.quantile(noise, density))
        shapes += [region.image for region in regionprops(labels)]

    assert len(shapes) > 100
    for shape in shapes:
        region = regionprops(shape.astype(np.uint8))[0]
        assert region_solidity(region.image, region.area) == region.solidity
