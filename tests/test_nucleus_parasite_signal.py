"""Parasite DNA takes the nuclear stain; the parasite channel tells them apart."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from biocounter.core.detection.nuclei import segment_nuclei
from biocounter.core.models import ImageSet
from biocounter.core.pipeline import detect_image_stages
from biocounter.profiles.tcruzi.detection.nuclei import nuclei_params
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE


def _scene() -> tuple[np.ndarray, np.ndarray]:
    """Two nuclei inside one parasite glow, a far-off dim parasite clump, a clean nucleus."""
    host = np.full((600, 900), 5.0, np.float32)
    parasite = np.full((600, 900), 5.0, np.float32)
    # Glow around the pair, with parasite signal.
    cv2.ellipse(host, (215, 200), (115, 68), 0, 0, 360, 80.0, -1)
    cv2.ellipse(parasite, (215, 200), (115, 68), 0, 0, 360, 120.0, -1)
    for center in ((165, 200), (265, 200)):
        cv2.circle(host, center, 42, 200.0, -1)
        cv2.circle(parasite, center, 38, 5.0, -1)
    # Parasites alone: dim in the host channel.
    cv2.circle(host, (650, 180), 30, 70.0, -1)
    cv2.circle(parasite, (650, 180), 34, 120.0, -1)
    # A nucleus with no parasites near it.
    cv2.circle(host, (450, 450), 42, 200.0, -1)
    return host, parasite


def test_parasite_signal_splits_trims_and_drops_false_nuclei():
    host, parasite = _scene()
    params = nuclei_params()

    alone, alone_labels = segment_nuclei(host, params)
    hosts, labels = segment_nuclei(host, params, parasite_image=parasite)

    # Without the parasite channel the glow inflates the pair and the clump counts.
    assert alone_labels[200, 108] > 0
    assert alone_labels[180, 650] > 0

    assert len(hosts) == 3
    pair = labels[200, 165], labels[200, 265]
    assert all(pair) and pair[0] != pair[1]
    assert labels[200, 108] == 0  # glow trimmed
    assert labels[180, 650] == 0  # parasite clump is not a nucleus
    for nucleus in pair:
        assert 0.8 < np.count_nonzero(labels == nucleus) / (np.pi * 42**2) < 1.2
    # A nucleus away from parasites keeps exactly the same pixels.
    assert np.array_equal(labels == labels[450, 450], alone_labels == alone_labels[450, 450])


def test_host_stage_alone_receives_the_parasite_channel(tmp_path):
    """The app runs stages with filtered channels; the host stage needs CH2 too."""
    channels = {}
    for channel_id, image in zip(("ch1", "ch2"), _scene()):
        channels[channel_id] = tmp_path / f"{channel_id}.png"
        Image.fromarray(image.astype(np.uint8)).save(channels[channel_id])

    detected = detect_image_stages(
        ImageSet("scene", {}, channels), TCRUZI_PROFILE, stages=["host_detection"]
    )

    assert len(detected.hosts) == 3
    assert detected.host_labels[180, 650] == 0
