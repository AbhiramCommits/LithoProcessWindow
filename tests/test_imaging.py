"""Physics and numerics checks for the scalar imaging model."""

import numpy as np
import pytest

from litho.config import OpticalConfig
from litho.imaging import (
    abbe_image,
    annular_source,
    coherent_image,
    image_contrast,
    incoherent_image,
    tcc_image,
)
from litho.masks import Mask, contact_array, line_space


@pytest.fixture(scope="module")
def cfg():
    return OpticalConfig()


def test_source_weights_sum_to_one(cfg):
    src = annular_source(cfg)
    assert np.isclose(np.sum(src.weights), 1.0)
    assert np.all(np.abs(src.points) <= cfg.sigma_outer + 1e-12)
    assert np.all(np.hypot(*src.points.T) >= cfg.sigma_inner - 1e-12)


@pytest.mark.parametrize("defocus", [0.0, 40.0, 80.0])
def test_open_frame_energy_conservation(cfg, defocus):
    m1 = Mask(np.ones(704, dtype=complex), {"grid_nm": 1.0})
    i1 = abbe_image(m1, cfg, defocus)
    assert np.max(np.abs(i1 - 1.0)) < 0.01

    m2 = Mask(np.ones((240, 240), dtype=complex), {"grid_nm": 1.0})
    i2 = abbe_image(m2, cfg, defocus)
    assert np.max(np.abs(i2 - 1.0)) < 0.01


def test_abbe_matches_tcc_at_zero_defocus(cfg):
    m = line_space(88.0, 45.0, 1.0, 8)
    i_abbe = abbe_image(m, cfg, 0.0)
    i_tcc = tcc_image(m, cfg, 0.0, n_kernels=20)
    rel_rms = np.sqrt(np.mean((i_abbe - i_tcc) ** 2)) / np.sqrt(
        np.mean(i_abbe**2)
    )
    assert rel_rms < 0.01, rel_rms
    assert np.max(np.abs(i_abbe - i_tcc)) < 0.01 * np.max(i_abbe)


def test_tcc_converges_with_kernel_count(cfg):
    m = line_space(88.0, 45.0, 1.0, 8)
    i_abbe = abbe_image(m, cfg, 0.0)
    errs = []
    for nk in (1, 2, 20):
        it = tcc_image(m, cfg, 0.0, n_kernels=nk)
        errs.append(np.sqrt(np.mean((i_abbe - it) ** 2)) / np.sqrt(np.mean(i_abbe**2)))
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-10


def test_contrast_monotonically_decreases_with_defocus(cfg):
    m = line_space(88.0, 45.0, 1.0, 8)
    z = [0.0, 40.0, 80.0, 120.0]
    c = [image_contrast(abbe_image(m, cfg, zz), m.meta) for zz in z]
    assert all(c[i] > c[i + 1] for i in range(len(c) - 1)), c
    assert c[0] > 0.2 and c[-1] > 0.0


def test_coherent_cutoff_follows_k1(cfg):
    # Coherent two-beam cutoff at pitch*NA/(2*lambda) = 0.5.
    p_pass, p_block = 160.0, 120.0
    m_pass = line_space(p_pass, p_pass / 2, 1.0, 6)
    m_block = line_space(p_block, p_block / 2, 1.0, 6)
    c_pass = image_contrast(coherent_image(m_pass, cfg, 0.0), m_pass.meta)
    c_block = image_contrast(coherent_image(m_block, cfg, 0.0), m_block.meta)
    k1_pass = p_pass * cfg.NA / (2 * cfg.wavelength_nm)
    k1_block = p_block * cfg.NA / (2 * cfg.wavelength_nm)
    assert k1_pass > 0.5
    assert k1_block < 0.5
    assert c_pass > 0.9
    assert c_block < 0.01


def test_annular_resolution_trend_with_k1(cfg):
    pitches = [180.0, 110.0, 88.0, 75.0, 60.0]
    contrasts, k1s = [], []
    for p in pitches:
        m = line_space(p, p / 2, 1.0, 8)
        contrasts.append(image_contrast(abbe_image(m, cfg, 0.0), m.meta))
        k1s.append(p * cfg.NA / (2 * cfg.wavelength_nm))
    assert contrasts[0] > 0.5
    assert contrasts[-1] < 0.02
    # Generally decreasing as the pitch approaches the resolution limit.
    assert contrasts[0] > contrasts[1] > contrasts[2] > contrasts[3]
    assert k1s == sorted(k1s, reverse=True)


def test_incoherent_and_coherent_paths_run(cfg):
    m = contact_array(60.0, 120.0, 1.0, 3)
    for f in (coherent_image, incoherent_image):
        i = f(m, cfg, 0.0)
        assert i.shape == m.transmission.shape
        assert np.all(np.isfinite(i))
        assert np.min(i) >= -1e-9
