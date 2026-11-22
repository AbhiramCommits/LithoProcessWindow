"""Scratch check: aerial-image contrast at 0 / 40 / 80 nm defocus.

Run:  python scripts/contrast_scan.py
"""

from __future__ import annotations

import numpy as np

from litho.config import OpticalConfig
from litho.imaging import abbe_image, image_contrast
from litho.masks import line_space


def main() -> None:
    cfg = OpticalConfig()
    mask = line_space(pitch_nm=88.0, cd_nm=45.0, grid_nm=1.0, n_periods=8)
    print("Dense 45 nm line, 88 nm pitch; ArF immersion annular 0.6-0.9")
    print("defocus_nm  contrast  min_intensity  max_intensity")
    for z in (0.0, 40.0, 80.0):
        img = abbe_image(mask, cfg, z)
        print(
            f"{z:10.1f}  {image_contrast(img, mask.meta):8.4f}"
            f"  {img.min():13.6f}  {img.max():13.6f}"
        )
    print("mask:", mask.transmission.shape, "grid_nm:", mask.meta["grid_nm"])


if __name__ == "__main__":
    main()
