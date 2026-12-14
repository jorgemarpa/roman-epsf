import sys
from types import SimpleNamespace

import numpy as np
from photutils.psf import GriddedPSFModel, ImagePSF

from roman_epsf import fetch_crds_epsf, load_crds_epsf


def _make_fake_epsf_ref_model():
    """Build a synthetic 5D EpsfRefModel-like object: (2 defocus, 2 SED, 4 grid, 15, 15)."""
    yy, xx = np.mgrid[0:15, 0:15]
    base = np.exp(-0.5 * (((xx - 7.0) ** 2 + (yy - 7.0) ** 2) / 2.0 ** 2))
    base /= base.sum()

    psf = np.zeros((2, 2, 4, 15, 15), dtype=np.float64)
    # Vary amplitude slightly across grid nodes so spatial interpolation is testable
    for g in range(4):
        psf[0, 1, g] = base * (1.0 + 0.1 * g)  # defocus=0, spectral_type="G2V"
        psf[1, 0, g] = base * 2.0

    meta = SimpleNamespace(
        oversample=3,
        pixel_x=[0.0, 4088.0, 0.0, 4088.0],
        pixel_y=[0.0, 0.0, 4088.0, 4088.0],
        defocus=[0, 2],
        spectral_type=["M0V", "G2V"],
    )
    return SimpleNamespace(psf=psf, meta=meta)


def test_fetch_crds_epsf_builds_header(monkeypatch, tmp_path):
    seen = {}

    def fake_getreferences(header, reftypes=None, context=None, observatory=None):
        seen["header"] = header
        seen["reftypes"] = reftypes
        seen["context"] = context
        seen["observatory"] = observatory
        return {"epsf": str(tmp_path / "roman_wfi_epsf_0001.asdf")}

    monkeypatch.setitem(sys.modules, "crds", SimpleNamespace(getreferences=fake_getreferences))
    out = fetch_crds_epsf(2, "f146", start_time="2026-10-02T03:25:39", cache_dir=tmp_path)

    assert out == tmp_path / "roman_wfi_epsf_0001.asdf"
    assert seen["reftypes"] == ["epsf"]
    assert seen["observatory"] == "roman"
    assert seen["header"]["ROMAN.META.INSTRUMENT.DETECTOR"] == "WFI02"
    assert seen["header"]["ROMAN.META.INSTRUMENT.OPTICAL_ELEMENT"] == "F146"
    assert seen["header"]["ROMAN.META.EXPOSURE.START_TIME"] == "2026-10-02T03:25:39"


def test_load_crds_epsf_interpolated_and_gridded():
    fake_model = _make_fake_epsf_ref_model()

    # Option A (default): 2D ImagePSF interpolated at detector position
    psf_2d, info_2d = load_crds_epsf(fake_model, position=(2044.0, 2044.0), gridded=False)
    assert isinstance(psf_2d, ImagePSF)
    assert np.isclose(psf_2d.data.sum(), 1.0)
    assert tuple(np.atleast_1d(psf_2d.oversampling)) in ((3,), (3, 3))
    assert info_2d["defocus"] == 0
    assert info_2d["spectral_type"] == "G2V"
    assert info_2d["gridded"] is False

    # Option B: GriddedPSFModel
    psf_grid, info_grid = load_crds_epsf(fake_model, gridded=True)
    assert isinstance(psf_grid, GriddedPSFModel)
    assert psf_grid.data.shape == (4, 15, 15)
    assert info_grid["gridded"] is True
