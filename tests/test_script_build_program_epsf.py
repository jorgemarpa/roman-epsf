"""Tests for roman_epsf.scripts.build_program_epsf CLI and workflow."""

from __future__ import annotations

import tarfile
from pathlib import Path
from unittest.mock import patch

import asdf
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("roman_lcs", reason="roman-lcs is required only for the roman-epsf-build CLI")

from astropy.time import Time
from astropy.wcs import WCS
from photutils.psf import ImagePSF
from roman_lcs.scripts.extract_lightcurve import find_epsf_path

from roman_epsf import load_epsf, save_epsf
from roman_epsf.scripts import build_program_epsf as cli_mod
from roman_epsf.scripts.build_program_epsf import (
    _prepare_catalog_for_star_selection,
    extract_observation_from_filename,
    parse_args,
    parse_detectors,
    process_detector,
    resolve_epsf_output_paths,
    run_program_epsf,
)


def _make_synthetic_gaussian_image_psf(
    cutout_size: int = 15,
    oversampling: int = 3,
    sigma: float = 1.15,
) -> ImagePSF:
    """Create a normalized synthetic ImagePSF matching EPSFBuilder grid size."""
    n = cutout_size * oversampling
    if n % 2 == 0:
        n += 1
    half = (n - 1) / (2.0 * oversampling)
    coords = np.linspace(-half, half, n)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    psf = np.exp(-0.5 * (xx**2 + yy**2) / (sigma**2))
    psf /= np.sum(psf)
    origin = ((n - 1) / 2.0, (n - 1) / 2.0)
    return ImagePSF(data=psf, flux=1.0, x_0=0.0, y_0=0.0, oversampling=oversampling, origin=origin)


def _make_synthetic_l2_asdf_and_csv(
    base_dir: Path,
    *,
    pid: int = 1055,
    det: int = 2,
    filt: str = "F146",
    exec_plan: int = 1,
    pass_num: int = 3,
    obs_num: int = 4,
    ny: int = 220,
    nx: int = 220,
) -> tuple[Path, Path, Path]:
    """Create a minimal realistic PID directory with L2 ASDF + CSV catalog."""
    pid_dir = base_dir / f"pid{pid:05d}"
    l2_dir = pid_dir / "l2"
    cat_dir = pid_dir / "catalogs"
    l2_dir.mkdir(parents=True, exist_ok=True)
    cat_dir.mkdir(parents=True, exist_ok=True)

    w = WCS(naxis=2)
    w.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    w.wcs.cdelt = [-0.11 / 3600.0, 0.11 / 3600.0]
    w.wcs.crval = [250.3, 36.4]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    rng = np.random.default_rng(123)
    image = 25.0 + rng.normal(0.0, 0.4, size=(ny, nx))
    dq = np.zeros((ny, nx), dtype=np.uint32)

    # Place a grid of well-separated Gaussian stars + a couple faint/extra sources
    yy, xx = np.mgrid[0:ny, 0:nx]
    star_rows = []
    idx = 0
    for cy in range(30, ny - 29, 32):
        for cx in range(30, nx - 29, 32):
            sx = cx + float(rng.uniform(-0.35, 0.35))
            sy = cy + float(rng.uniform(-0.35, 0.35))
            flux = float(rng.uniform(2500.0, 9000.0))
            sigma = 1.15
            gauss = (flux / (2.0 * np.pi * sigma**2)) * np.exp(
                -0.5 * (((xx - sx) ** 2 + (yy - sy) ** 2) / sigma**2)
            )
            image += gauss
            sky = w.pixel_to_world(sx, sy)
            mag = 31.40 - 2.5 * np.log10(flux * 67.5)
            star_rows.append(
                {
                    "roman_source_id": f"ROMAN_STAR_{idx:03d}",
                    "ra": float(sky.ra.deg),
                    "dec": float(sky.dec.deg),
                    "class": "star",
                    f"{filt.lower()}_mag": float(mag),
                    f"{filt.lower()}_mag_err": 0.01,
                }
            )
            idx += 1

    # Add a galaxy row to ensure class=='star' filtering works cleanly
    gal_sky = w.pixel_to_world(15.0, 15.0)
    star_rows.append(
        {
            "roman_source_id": "ROMAN_GAL_001",
            "ra": float(gal_sky.ra.deg),
            "dec": float(gal_sky.dec.deg),
            "class": "galaxy",
            f"{filt.lower()}_mag": 17.5,
            f"{filt.lower()}_mag_err": 0.02,
        }
    )

    asdf_name = (
        f"r{pid:05d}{exec_plan:02d}{pass_num:03d}001{obs_num:03d}001_0001_wfi{det:02d}_{filt.lower()}_cal.asdf"
    )
    asdf_path = l2_dir / asdf_name
    af = asdf.AsdfFile(
        {
            "roman": {
                "data": image,
                "dq": dq,
                "meta": {
                    "wcs": w,
                    "photometry": {
                        "conversion_megajanskys": 0.20976277,
                        "pixelarea_steradians": 2.7199976e-13,
                    },
                    "observation": {
                        "program": pid,
                        "execution_plan": exec_plan,
                        "pass": pass_num,
                        "observation": obs_num,
                    },
                    "exposure": {
                        "start_time": Time("2026-10-02T04:01:42.454", format="isot", scale="utc"),
                    },
                },
            }
        }
    )
    af.write_to(asdf_path)

    csv_path = cat_dir / f"{pid:05d}_sca{det:02d}_clean_export.csv"
    pd.DataFrame(star_rows).to_csv(csv_path, index=False)
    return pid_dir, asdf_path, csv_path


def test_parse_detectors():
    assert parse_detectors("all") == list(range(1, 19))
    assert parse_detectors(None) == list(range(1, 19))
    assert parse_detectors("2") == [2]
    assert parse_detectors("WFI04") == [4]
    assert parse_detectors("wfi07") == [7]
    assert parse_detectors("SCA09") == [9]
    assert parse_detectors("1,3,5") == [1, 3, 5]
    assert parse_detectors("1-4,8") == [1, 2, 3, 4, 8]
    with pytest.raises(ValueError):
        parse_detectors("0")
    with pytest.raises(ValueError):
        parse_detectors("19")


def test_extract_observation_from_filename():
    assert extract_observation_from_filename("r0105501001001006001_0001_wfi02_f146_cal.asdf") == 6
    assert extract_observation_from_filename("r0034001002001001001_0001_wfi01_f146_cal.asdf") == 1
    assert extract_observation_from_filename("invalid_filename.asdf") is None


def test_cli_parsing_defaults_and_flags():
    args_default = parse_args([])
    assert args_default.pid == 1055
    assert args_default.filter == "F146"
    assert args_default.detector == "all"
    assert args_default.execution_plan == 1
    assert args_default.workers == 1
    assert args_default.worker_backend == "process"
    assert args_default.plot is False
    assert args_default.stpsf is True

    args_custom = parse_args(
        [
            "--pid",
            "1055",
            "--filter",
            "F158",
            "--detector",
            "1-4",
            "--execution-plan",
            "2",
            "-j",
            "4",
            "--worker-backend",
            "thread",
            "--plot",
            "--no-stpsf",
            "--mast-l2",
            "--catalog-format",
            "xym",
            "--smdc",
        ]
    )
    assert args_custom.filter == "F158"
    assert args_custom.execution_plan == 2
    assert args_custom.workers == 4
    assert args_custom.worker_backend == "thread"
    assert args_custom.plot is True
    assert args_custom.stpsf is False
    assert args_custom.mast_l2 is True
    assert args_custom.catalog_format == "xym"
    assert args_custom.smdc is True


def test_resolve_epsf_output_paths_matches_find_epsf_path(tmp_path: Path):
    pid_dir = tmp_path / "pid01055"
    (pid_dir / "epsf").mkdir(parents=True)

    fits_path, fig_path = resolve_epsf_output_paths(
        pid=1055,
        detector=2,
        filter_name="F146",
        data_dir=str(tmp_path),
    )
    assert fits_path == pid_dir / "epsf" / "roman_epsf_pid1055_wfi02_f146_global.fits"
    assert fig_path == pid_dir / "figures" / "epsf" / "roman_epsf_pid1055_wfi02_f146_global_diag.png"

    # Touch file and verify roman_lcs.scripts.extract_lightcurve.find_epsf_path finds it directly
    fits_path.write_text("dummy")
    resolved = find_epsf_path(pid=1055, detector_int=2, filter_name="F146", data_dir=str(tmp_path))
    assert Path(resolved) == fits_path


def test_prepare_catalog_for_star_selection_variants():
    # CSV with class column and standardized target-band flux
    df_csv = pd.DataFrame(
        {
            "ra": [250.1, 250.2, 250.3],
            "dec": [36.1, 36.2, 36.3],
            "class": ["star", "galaxy", "star"],
            "f146_flux": [100.0, 200.0, -5.0],
        }
    )
    prepped_csv = _prepare_catalog_for_star_selection(
        df_csv,
        filter_name="F146",
        asdf_filename="r0105501001001004001_0001_wfi02_f146_cal.asdf",
        cat_path="01055_sca02_clean_export.csv",
    )
    assert len(prepped_csv) == 1
    assert prepped_csv["flux"].iloc[0] == 100.0

    # Matched vs unmatched L4 Parquet centroid handling
    df_l4 = pd.DataFrame(
        {
            "ra": [250.1],
            "dec": [36.1],
            "x_centroid": [123.4],
            "y_centroid": [456.7],
            "segment_flux": [500.0],
            "f146_flux": [500.0],
        }
    )
    matched = _prepare_catalog_for_star_selection(
        df_l4,
        filter_name="F146",
        asdf_filename="r0105501001001004001_0001_wfi02_f146_cal.asdf",
        cat_path="r0105501001001004001_0001_wfi02_f146_cat.parquet",
    )
    assert "x_centroid" in matched.columns

    unmatched = _prepare_catalog_for_star_selection(
        df_l4,
        filter_name="F146",
        asdf_filename="r0105501001001004001_0001_wfi02_f146_cal.asdf",
        cat_path="r0105501001001009999_0001_wfi02_f146_cat.parquet",
    )
    assert "x_centroid" not in unmatched.columns


def test_process_detector_end_to_end_csv_and_diagnostic_plot(tmp_path: Path):
    pid_dir, asdf_path, _ = _make_synthetic_l2_asdf_and_csv(tmp_path, pid=1055, det=2, filt="F146")
    out_root = tmp_path / "outputs"
    mock_stpsf = _make_synthetic_gaussian_image_psf(cutout_size=15, oversampling=3, sigma=1.15)

    with patch.object(cli_mod, "create_stpsf_epsf", return_value=mock_stpsf) as mock_init:
        res = process_detector(
            detector=2,
            pid=1055,
            filter_name="F146",
            execution_plan=1,
            data_dir=str(pid_dir),
            output_data_dir=str(out_root),
            cutout_size=15,
            oversampling=3,
            maxiters=3,
            background="global",
            flux_percentile_range=(0.0, 100.0),
            min_sep_factor=1.0,
            use_stpsf=True,
            make_plot=True,
            show_progress_bar=False,
        )
        assert mock_init.call_count == 1

    assert res["status"] == "success"
    assert res["n_stars_used"] >= 10
    fits_path = Path(res["fits_path"])
    plot_path = Path(res["plot_path"])
    assert fits_path.is_file()
    assert plot_path.is_file() and plot_path.stat().st_size > 20_000

    loaded_model, hdr = load_epsf(fits_path)
    assert loaded_model.data.shape == (45, 45)
    assert hdr["PROGRAM"] == 1055
    assert hdr["DETECTOR"] == "WFI02"
    assert hdr["FILTER"] == "F146"
    assert hdr["EXECPLAN"] == 1
    assert hdr["PASSNUM"] == 3
    assert hdr["OBSNUM"] == 4
    assert hdr["OBSDATE"] == "2026-10-02T04:01:42"
    assert hdr["NSTARS"] == res["n_stars_used"]
    assert hdr["NCAT"] == res["n_catalog"]
    assert hdr["ASDF_REF"] == asdf_path.name
    assert hdr["INIT_MOD"] == "stpsf"


def test_run_program_epsf_thread_and_process_dispatch():
    args_thread = parse_args(["--detector", "1,2,4", "-j", "2", "--worker-backend", "thread"])
    seen: list[int] = []

    def _fake_process(**kwargs):
        seen.append(kwargs["detector"])
        return {"detector": kwargs["detector"], "status": "success"}

    with patch.object(cli_mod, "process_detector", side_effect=_fake_process):
        results = run_program_epsf(args_thread)

    assert sorted(seen) == [1, 2, 4]
    assert [r["detector"] for r in results] == [1, 2, 4]
    assert all(r["status"] == "success" for r in results)

    args_proc = parse_args(["--detector", "1,2", "-j", "2", "--worker-backend", "process"])
    with patch.object(cli_mod, "ProcessPoolExecutor") as mock_pool:
        fut1 = type("Fut", (), {"result": staticmethod(lambda: {"detector": 1, "status": "success"})})()
        fut2 = type("Fut", (), {"result": staticmethod(lambda: {"detector": 2, "status": "success"})})()
        mock_pool.return_value.submit.side_effect = [fut1, fut2]
        with patch.object(cli_mod, "as_completed", return_value=[fut2, fut1]):
            res_proc = run_program_epsf(args_proc)
    assert mock_pool.call_count == 1
    assert [r["detector"] for r in res_proc] == [1, 2]


def test_plot_wfi_focal_plane_epsf(tmp_path: Path):
    yy, xx = np.mgrid[-22:23, -22:23]
    arr = np.exp(-(xx**2 + yy**2) / (2.0 * 3.0**2))
    arr /= arr.sum()
    model = ImagePSF(arr, oversampling=3)

    results = []
    for det in (1, 2, 10):
        fits_p = tmp_path / f"roman_epsf_pid1055_wfi{det:02d}_f146_global.fits"
        save_epsf(
            model=model,
            filename=fits_p,
            extra_header={
                "DETECTOR": f"WFI{det:02d}",
                "FILTER": "F146",
                "NSTARS": 40 + det,
                "OBSDATE": "2026-10-02T04:01:42",
                "ASDF_REF": f"r0105501_wfi{det:02d}_f146_cal.asdf",
                "CAT_REF": f"r0105501_wfi{det:02d}_f146_cat.parquet",
            },
            overwrite=True,
        )
        results.append({"detector": det, "status": "success", "fits_path": str(fits_p)})

    out_png = tmp_path / "focal_plane.png"
    saved = cli_mod.plot_wfi_focal_plane_epsf(out_png, results, pid=1055, filter_name="F146")
    assert saved == out_png
    assert out_png.is_file() and out_png.stat().st_size > 10_000


def test_plot_wfi_focal_plane_epsf_loads_from_archive_and_disk(tmp_path: Path):
    yy, xx = np.mgrid[-12:13, -12:13]
    arr = np.exp(-(xx**2 + yy**2) / (2.0 * 2.5**2))
    arr /= arr.sum()
    model = ImagePSF(arr, oversampling=3)

    epsf_dir = tmp_path / "epsf"
    epsf_dir.mkdir()
    fits_02 = epsf_dir / "roman_epsf_pid1055_wfi02_f146_global.fits"
    save_epsf(
        model=model,
        filename=fits_02,
        extra_header={"DETECTOR": "WFI02", "FILTER": "F146", "NSTARS": 55},
        overwrite=True,
    )

    fits_10 = tmp_path / "roman_epsf_pid1055_wfi10_f146_global.fits"
    save_epsf(
        model=model,
        filename=fits_10,
        extra_header={"DETECTOR": "WFI10", "FILTER": "F146", "NSTARS": 66},
        overwrite=True,
    )
    arch_path = epsf_dir / "pid01055_epsf.tar.gz"
    with tarfile.open(arch_path, "w:gz") as tf:
        tf.add(fits_10, arcname=fits_10.name)
    fits_10.unlink()

    out_png = tmp_path / "focal_plane_arch.png"
    saved = cli_mod.plot_wfi_focal_plane_epsf(
        out_png,
        results=[],
        pid=1055,
        filter_name="F146",
        epsf_dir=epsf_dir,
    )
    assert saved == out_png
    assert out_png.is_file() and out_png.stat().st_size > 10_000


def test_plot_epsf_diagnostics_with_crds_resampling(tmp_path: Path):
    yy3, xx3 = np.mgrid[-22:23, -22:23]
    arr3 = np.exp(-(xx3**2 + yy3**2) / (2.0 * 3.0**2))
    arr3 = (arr3 / arr3.sum()) * 9.0
    model = ImagePSF(arr3, oversampling=3)

    yy4, xx4 = np.mgrid[-30:31, -30:31]
    arr4 = np.exp(-(xx4**2 + yy4**2) / (2.0 * 4.0**2))
    arr4 /= arr4.sum()

    img = np.ones((64, 64), dtype=np.float64)
    selected_df = pd.DataFrame({"x_pix": [32.0], "y_pix": [32.0]})
    star_mock = type("Star", (), {"data": img[20:45, 20:45], "cutout_center": (12.0, 12.0)})()

    out_png = tmp_path / "diag_crds.png"
    saved = cli_mod.plot_epsf_diagnostics(
        output_png=out_png,
        image_data=img,
        cat_x_pix=np.array([32.0]),
        cat_y_pix=np.array([32.0]),
        selected_df=selected_df,
        fitted_stars=[star_mock],
        epsf_model=model,
        stpsf_ref_data=arr3 / 9.0,
        crds_ref_data=arr4,
        crds_oversampling=4.0,
        metadata={
            "pid": 1055,
            "detector": "WFI02",
            "filter": "F146",
            "exec_plan": 1,
            "pass_num": 1,
            "observation": 1,
            "obs_date": "2026-10-02",
            "image_name": "test.asdf",
            "catalog_name": "test.parquet",
            "catalog_format": "mast_l4",
            "n_catalog_total": 10,
            "n_catalog_in_bounds": 10,
            "n_stars_used": 1,
            "oversampling": 3,
            "cutout_size": 25,
            "maxiters": 5,
            "background": "2d",
        },
    )
    assert saved == out_png
    assert out_png.is_file() and out_png.stat().st_size > 10_000
