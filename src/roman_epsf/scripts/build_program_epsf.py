#!/usr/bin/env python3
"""
CLI tool to build global ``photutils`` ePSF models for Roman WFI detectors.

Uses:
- ``roman_lcs`` path resolution (``resolve_pid_dir``, ``find_l2_files``) and
  unified catalog loading (``roman_lcs.catalog.load_catalog`` supporting local
  CSV, Parquet, ASCII ``MATCHUP.MASTER.XYM``, and MAST L4 Parquet catalogs).
- ``roman_epsf.build_global_epsf`` in Global mode with optional ``stpsf``
  warm-starting.
- Canonical output locations matching ``roman-lcs`` batch extraction:
  ``<out_pid_dir>/epsf/roman_epsf_pid<PID>_wfi<DD>_<filter>_global.fits`` and
  ``<out_pid_dir>/figures/epsf/roman_epsf_pid<PID>_wfi<DD>_<filter>_global_diag.png``.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Prevent BLAS/OpenMP oversubscription in multi-process/multi-thread runs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.visualization import ImageNormalize, LogStretch, SqrtStretch, simple_norm
from matplotlib import gridspec
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from roman_cuts.com.io import _get_default_mission, _open_asdf
from roman_lcs.catalog import load_catalog, parse_asdf_filename
from roman_lcs.scripts.extract_batch_lightcurves import (
    _load_env_file,
    _resolve_output_pid_dir,
)
from roman_lcs.scripts.extract_lightcurve import (
    find_l2_files,
    normalize_detector,
    resolve_pid_dir,
)

from roman_epsf import build_global_epsf, create_stpsf_epsf, save_epsf

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("build_program_epsf")


def parse_detectors(detector_arg: Optional[str]) -> List[int]:
    """Parse detector argument into a sorted list of detector integers (1–18).

    Accepts ``None`` or ``'all'`` (1..18), single integers or names such as
    ``'2'``, ``'WFI02'``, ``'SCA02'``, comma-separated lists ``'1,3,5'``,
    and ranges ``'1-4,8'``.
    """
    if detector_arg is None or detector_arg.strip().lower() in ("all", "*"):
        return list(range(1, 19))

    detectors: List[int] = []
    for part in detector_arg.split(","):
        token = part.strip().upper()
        if not token:
            continue
        if token.startswith("WFI") or token.startswith("SCA"):
            token = token[3:]
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            detectors.extend(range(start, end + 1))
        else:
            detectors.append(int(token))

    out = sorted(set(detectors))
    for det in out:
        if det < 1 or det > 18:
            raise ValueError(f"Invalid detector index '{det}'. Must be between 1 and 18.")
    if not out:
        raise ValueError(f"No valid detectors parsed from {detector_arg!r}.")
    return out


def extract_observation_from_filename(filename: str) -> Optional[int]:
    """Extract the 3-digit observation number (OOO) from a Roman product filename."""
    parsed = parse_asdf_filename(filename)
    if "observation" in parsed:
        return int(parsed["observation"])
    base = os.path.basename(str(filename))
    if base.startswith("r") and len(base) >= 17:
        try:
            return int(base[14:17])
        except ValueError:
            return None
    return None


def resolve_epsf_output_paths(
    pid: int,
    detector: Union[int, str],
    filter_name: str,
    data_dir: Optional[str] = None,
    output_data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    figure_dir: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Resolve canonical FITS model path and diagnostic PNG path.

    Follows the same PID hierarchy as ``extract_batch_lightcurves.py`` and
    writes filenames matching ``roman_lcs.scripts.extract_lightcurve.find_epsf_path``.
    """
    det_int, _ = normalize_detector(detector)
    filt_low = filter_name.strip().lower()

    pid_dir = resolve_pid_dir(pid, data_dir=data_dir)
    out_pid_dir = _resolve_output_pid_dir(pid, output_data_dir) if output_data_dir else pid_dir

    fits_name = f"roman_epsf_pid{int(pid)}_wfi{det_int:02d}_{filt_low}_global.fits"
    fig_name = f"roman_epsf_pid{int(pid)}_wfi{det_int:02d}_{filt_low}_global_diag.png"

    epsf_dir = Path(os.path.expanduser(output_dir)) if output_dir else Path(out_pid_dir) / "epsf"
    fig_out_dir = (
        Path(os.path.expanduser(figure_dir))
        if figure_dir
        else Path(out_pid_dir) / "figures" / "epsf"
    )
    return epsf_dir / fits_name, fig_out_dir / fig_name


def _configure_runtime_env(
    smdc: bool,
    data_dir: Optional[str],
    output_data_dir: Optional[str],
    env_file: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Apply SMDC defaults and load environment credentials if configured."""
    if smdc:
        os.environ["ROMAN_ENV"] = "smdc"
        if data_dir is None:
            data_dir = "/home/jimartin/romcom"
        if output_data_dir is None:
            output_data_dir = "/data/jimartin/romcom"
        if env_file is None and os.path.isfile("/home/jimartin/trexs/env_config/romcom_config.env"):
            env_file = "/home/jimartin/trexs/env_config/romcom_config.env"

    if env_file is not None:
        _load_env_file(env_file)

    return data_dir, output_data_dir, env_file


def _format_obs_date(exp_meta: Dict[str, Any]) -> str:
    """Format exposure timestamp cleanly for FITS headers and diagnostic plots."""
    for key in ("start_time", "mid_time", "end_time"):
        val = exp_meta.get(key)
        if val is None:
            continue
        if hasattr(val, "isot"):
            return str(val.isot)[:19]
        sval = str(val).strip()
        if sval:
            return sval[:19]
    return "unknown"


def _prepare_catalog_for_star_selection(
    cat_df: pd.DataFrame,
    filter_name: str,
    asdf_filename: str,
    cat_path: str,
) -> pd.DataFrame:
    """Bridge ``roman_lcs.catalog.load_catalog`` output to ``roman_epsf.select_stars``.

    Ensures target-filter flux is exposed via a ``flux`` column (if no L4 flux column
    already takes precedence), filters CSV ``class == 'star'`` rows when present, and
    strips stale pixel columns unless the catalog comes from an exposure-matched L4 file.
    """
    df = cat_df.copy()
    if "class" in df.columns:
        class_mask = df["class"].astype(str).str.strip().str.lower() == "star"
        if class_mask.any():
            df = df.loc[class_mask].copy()

    filt_low = filter_name.strip().lower()
    target_flux_col = f"{filt_low}_flux"
    epsf_flux_cols = ("segment_flux", "psf_flux", "aper_flux", "flux", "kron_flux")

    if target_flux_col in df.columns:
        if "flux" not in df.columns:
            df["flux"] = pd.to_numeric(df[target_flux_col], errors="coerce")
        valid_flux = df["flux"] if "flux" in df.columns else df[target_flux_col]
        valid_mask = np.isfinite(valid_flux.to_numpy(dtype=float)) & (valid_flux.to_numpy(dtype=float) > 0)
        if valid_mask.any():
            df = df.loc[valid_mask].copy()
    elif not any(c in df.columns for c in epsf_flux_cols):
        log.warning("Catalog has no target flux column (%s) or L4 flux column; percentile filtering skipped.", target_flux_col)

    asdf_prefix = parse_asdf_filename(asdf_filename).get("prefix", "")
    cat_base = os.path.basename(str(cat_path))
    is_matched_l4 = bool(
        asdf_prefix
        and cat_base.lower().endswith((".parquet", ".pq"))
        and asdf_prefix in cat_base
    )
    if not is_matched_l4:
        for pix_col in ("x_centroid", "y_centroid", "xcentroid", "ycentroid", "x", "y"):
            if pix_col in df.columns:
                df = df.drop(columns=[pix_col])

    return df


def _project_catalog_to_pixels(
    cat_df: pd.DataFrame,
    gwcs: Any,
    image_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute in-bounds detector ``(x_pix, y_pix)`` positions for catalog sources."""
    if {"x_centroid", "y_centroid"}.issubset(cat_df.columns):
        x_pix = cat_df["x_centroid"].to_numpy(dtype=float)
        y_pix = cat_df["y_centroid"].to_numpy(dtype=float)
    elif {"ra", "dec"}.issubset(cat_df.columns) and gwcs is not None:
        ra_vals = cat_df["ra"].to_numpy(dtype=float)
        dec_vals = cat_df["dec"].to_numpy(dtype=float)
        finite = np.isfinite(ra_vals) & np.isfinite(dec_vals)
        x_pix = np.full(len(cat_df), np.nan, dtype=float)
        y_pix = np.full(len(cat_df), np.nan, dtype=float)
        if np.any(finite):
            coords = SkyCoord(ra=ra_vals[finite] * u.deg, dec=dec_vals[finite] * u.deg)
            xp, yp = gwcs.world_to_pixel(coords)
            x_pix[finite] = np.asarray(xp, dtype=float)
            y_pix[finite] = np.asarray(yp, dtype=float)
    else:
        return np.array([], dtype=float), np.array([], dtype=float)

    ny, nx = image_shape
    in_bounds = (
        np.isfinite(x_pix)
        & np.isfinite(y_pix)
        & (x_pix >= 0.0)
        & (x_pix < float(nx))
        & (y_pix >= 0.0)
        & (y_pix < float(ny))
    )
    return x_pix[in_bounds], y_pix[in_bounds]


def _safe_norm(arr: np.ndarray, stretch: str = "sqrt", percent: float = 99.0) -> Any:
    """Create a resilient normalization that never fails on constant/sparse arrays."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or np.nanmin(finite) == np.nanmax(finite):
        return None
    try:
        return simple_norm(arr, stretch, percent=percent)
    except Exception:
        vmin = float(np.nanpercentile(finite, 1.0))
        vmax = float(np.nanpercentile(finite, percent))
        if vmax <= vmin:
            vmax = vmin + 1.0
        stretch_obj = LogStretch() if stretch == "log" else SqrtStretch()
        return ImageNormalize(vmin=vmin, vmax=vmax, stretch=stretch_obj)


def plot_epsf_diagnostics(
    *,
    output_png: Union[str, Path],
    image_data: np.ndarray,
    cat_x_pix: np.ndarray,
    cat_y_pix: np.ndarray,
    selected_df: pd.DataFrame,
    fitted_stars: Any,
    epsf_model: Any,
    stpsf_ref_data: Optional[np.ndarray],
    metadata: Dict[str, Any],
) -> Path:
    """Render and save a multi-panel ePSF construction diagnostic figure."""
    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(18.5, 13.0), dpi=150)
    FigureCanvasAgg(fig)
    gs = gridspec.GridSpec(3, 4, figure=fig, height_ratios=[1.15, 1.15, 1.05], hspace=0.34, wspace=0.28)

    # 1. Detector image with catalog and selected star overlays (top-left, 2x2 span)
    ax_img = fig.add_subplot(gs[0:2, 0:2])
    img_norm = _safe_norm(image_data, stretch="sqrt", percent=99.0)
    ax_img.imshow(image_data, origin="lower", cmap="Greys_r", norm=img_norm)
    if len(cat_x_pix) > 0:
        large_cat = len(cat_x_pix) > 5000
        ax_img.scatter(
            cat_x_pix,
            cat_y_pix,
            s=6 if large_cat else 18,
            facecolors="none",
            edgecolors="tab:red",
            linewidths=0.5 if large_cat else 0.7,
            alpha=0.25 if large_cat else 0.55,
            rasterized=large_cat,
            label=f"Catalog in-bounds (N={len(cat_x_pix):,})",
        )
    if {"x_pix", "y_pix"}.issubset(selected_df.columns) and len(selected_df) > 0:
        ax_img.scatter(
            selected_df["x_pix"],
            selected_df["y_pix"],
            s=36,
            facecolors="none",
            edgecolors="lime",
            linewidths=1.0,
            label=f"Selected ePSF stars (N={len(fitted_stars):,})",
        )
    ax_img.set_xlabel("Detector X [px]")
    ax_img.set_ylabel("Detector Y [px]")
    ax_img.set_title(
        f"Exposure Image & Star Selection ({metadata['detector']} | {metadata['filter']})"
    )
    ax_img.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

    # 2. Sample of 5x5 star cutout stamps (top-right, 2x2 span)
    gs_stamps = gridspec.GridSpecFromSubplotSpec(5, 5, subplot_spec=gs[0:2, 2:4], wspace=0.12, hspace=0.26)
    n_avail = len(fitted_stars) if fitted_stars is not None else 0
    if n_avail > 0:
        if n_avail <= 25:
            sample_idx = list(range(n_avail))
        else:
            sample_idx = np.linspace(0, n_avail - 1, 25, dtype=int).tolist()
    else:
        sample_idx = []

    for cell_idx in range(25):
        ax_s = fig.add_subplot(gs_stamps[cell_idx // 5, cell_idx % 5])
        if cell_idx < len(sample_idx):
            star_obj = fitted_stars[sample_idx[cell_idx]]
            stamp = np.asarray(star_obj.data, dtype=float)
            s_norm = _safe_norm(stamp, stretch="log", percent=99.5)
            ax_s.imshow(stamp, origin="lower", cmap="viridis", norm=s_norm)
            if hasattr(star_obj, "cutout_center") and star_obj.cutout_center is not None:
                cx_s, cy_s = star_obj.cutout_center
                ax_s.plot(cx_s, cy_s, "r+", ms=5, mew=0.9)
            ax_s.set_title(f"#{sample_idx[cell_idx]}", fontsize=7.5, pad=2)
            ax_s.set_xticks([])
            ax_s.set_yticks([])
        else:
            ax_s.axis("off")

    # Section title above 5x5 stamp subgrid via invisible framing axes or figure text
    ax_stamp_hdr = fig.add_subplot(gs[0:2, 2:4], frameon=False)
    ax_stamp_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_stamp_hdr.set_title(
        f"Sample of {len(sample_idx)}/25 Selected Star Cutouts (5x5 grid)",
        fontsize=11,
        pad=14,
    )

    # 3-5. Bottom row: final ePSF, central X/Y cross-sections, residual vs STPSF
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2, :], wspace=0.44)
    epsf_data = np.asarray(epsf_model.data, dtype=np.float64)
    ov = np.atleast_1d(getattr(epsf_model, "oversampling", metadata["oversampling"]))
    oversamp_val = float(ov[0])

    # 3. Resulting global ePSF 2D model
    ax_psf = fig.add_subplot(gs_bot[0, 0])
    psf_peak = float(np.nanmax(epsf_data)) if np.any(np.isfinite(epsf_data)) else 1.0
    if psf_peak > 1e-5:
        psf_disp = np.clip(epsf_data, 1e-6 * psf_peak, None)
        psf_norm: Any = ImageNormalize(vmin=1e-5 * psf_peak, vmax=psf_peak, stretch=LogStretch())
    else:
        psf_disp = epsf_data
        psf_norm = _safe_norm(epsf_data, stretch="log", percent=99.9)
    im_psf = ax_psf.imshow(psf_disp, origin="lower", cmap="viridis", norm=psf_norm)
    fig.colorbar(im_psf, ax=ax_psf, fraction=0.046, pad=0.04, label="Normalized Flux")
    ax_psf.set_title(
        f"Global ePSF Model ({epsf_data.shape[1]}x{epsf_data.shape[0]}, os={oversamp_val:g})"
    )
    ax_psf.set_xlabel("Oversampled X [px]")
    ax_psf.set_ylabel("Oversampled Y [px]")

    # 4. Central cross-sections along column (X) and row (Y)
    ax_slice = fig.add_subplot(gs_bot[0, 1])
    cy, cx = np.unravel_index(np.nanargmax(epsf_data), epsf_data.shape)
    dx_nat = (np.arange(epsf_data.shape[1]) - cx) / oversamp_val
    dy_nat = (np.arange(epsf_data.shape[0]) - cy) / oversamp_val

    row_slice = np.clip(epsf_data[cy, :], 1e-10, None)
    col_slice = np.clip(epsf_data[:, cx], 1e-10, None)
    ax_slice.plot(dx_nat, row_slice, "o-", ms=2.8, lw=1.3, label="Final ePSF Row (X)")
    ax_slice.plot(dy_nat, col_slice, "s--", ms=2.5, lw=1.2, label="Final ePSF Col (Y)")

    if stpsf_ref_data is not None and stpsf_ref_data.shape == epsf_data.shape:
        ax_slice.plot(
            dx_nat,
            np.clip(stpsf_ref_data[cy, :], 1e-10, None),
            ":",
            color="tab:gray",
            lw=1.2,
            label="STPSF Init Row (X)",
        )
        ax_slice.plot(
            dy_nat,
            np.clip(stpsf_ref_data[:, cx], 1e-10, None),
            "-.",
            color="black",
            alpha=0.55,
            lw=1.0,
            label="STPSF Init Col (Y)",
        )

    ax_slice.set_yscale("log")
    ax_slice.set_xlabel("Offset from Peak [native px]")
    ax_slice.set_ylabel("Normalized Flux (log)")
    ax_slice.set_title("Central Row & Column Cross-Sections")
    ax_slice.grid(True, alpha=0.3)
    ax_slice.legend(fontsize=8)

    # 5. Residual map (Final ePSF - STPSF)
    ax_res = fig.add_subplot(gs_bot[0, 2])
    if stpsf_ref_data is not None and stpsf_ref_data.shape == epsf_data.shape:
        diff = epsf_data - stpsf_ref_data
        max_abs = float(np.nanmax(np.abs(diff))) if np.any(np.isfinite(diff)) else 0.0
        rms = float(np.sqrt(np.nanmean(diff**2))) if np.any(np.isfinite(diff)) else 0.0
        vlim = max(max_abs, 1e-12)
        im_res = ax_res.imshow(diff, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        fig.colorbar(im_res, ax=ax_res, fraction=0.046, pad=0.04, label="Final ePSF - STPSF")
        ax_res.set_title(f"Residual (ePSF - STPSF)\nRMS={rms:.2e} | Max|res|={max_abs:.2e}")
        ax_res.set_xlabel("Oversampled X [px]")
        ax_res.set_ylabel("Oversampled Y [px]")
    else:
        ax_res.text(
            0.5,
            0.5,
            "Residual unavailable\n(built without STPSF initial model\nor shape mismatch)",
            ha="center",
            va="center",
            fontsize=10,
            transform=ax_res.transAxes,
        )
        ax_res.set_title("Residual (ePSF - STPSF)")
        ax_res.set_xticks([])
        ax_res.set_yticks([])

    # Metadata header banner
    suptitle = (
        f"Roman WFI Global ePSF Diagnostics — PID {metadata['pid']} | {metadata['detector']} | "
        f"{metadata['filter']} | Exec Plan {metadata['exec_plan']} | Pass {metadata['pass_num']} | "
        f"Obs Date {metadata['obs_date']}"
    )
    subtitle = (
        f"Image: {metadata['image_name']}  |  Catalog: {metadata['catalog_name']} ({metadata['catalog_format']})  |  "
        f"Catalog Stars: {metadata['n_catalog_total']:,} ({metadata['n_catalog_in_bounds']:,} in bounds)  |  "
        f"Stars Used: {metadata['n_stars_used']:,}  |  Oversampling: {metadata['oversampling']}  |  "
        f"Cutout: {metadata['cutout_size']}px  |  MaxIters: {metadata['maxiters']}  |  Bkg: {metadata['background']}"
    )
    fig.suptitle(f"{suptitle}\n{subtitle}", fontsize=10.5, y=0.985)
    fig.subplots_adjust(top=0.90, bottom=0.06, left=0.05, right=0.94)
    fig.savefig(out_path, dpi=150)
    log.info("[%s] Saved diagnostic plot to: %s", metadata["detector"], out_path)
    return out_path


def process_detector(
    detector: int,
    pid: int,
    filter_name: str,
    *,
    execution_plan: int = 1,
    observation: Optional[int] = None,
    exposure_idx: int = 0,
    catalog: Optional[str] = None,
    catalog_format: Optional[str] = None,
    image_list: Optional[str] = None,
    data_dir: Optional[str] = None,
    output_data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    figure_dir: Optional[str] = None,
    mast_l2: bool = False,
    mission: Optional[Any] = None,
    cutout_size: int = 25,
    oversampling: int = 3,
    maxiters: int = 5,
    background: str = "2d",
    flux_percentile_range: Tuple[float, float] = (50.0, 99.0),
    min_sep_factor: float = 1.0,
    use_stpsf: bool = True,
    make_plot: bool = False,
    skip_existing: bool = False,
    overwrite: bool = True,
    show_progress_bar: bool = True,
    smdc: bool = False,
    env_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and save a global ePSF model (and optional diagnostic plot) for one detector."""
    data_dir, output_data_dir, _ = _configure_runtime_env(smdc, data_dir, output_data_dir, env_file)
    det_int, _ = normalize_detector(detector)
    det_str = f"WFI{det_int:02d}"
    filter_upper = filter_name.strip().upper()

    fits_path, diag_png_path = resolve_epsf_output_paths(
        pid=pid,
        detector=det_int,
        filter_name=filter_upper,
        data_dir=data_dir,
        output_data_dir=output_data_dir,
        output_dir=output_dir,
        figure_dir=figure_dir,
    )
    fits_path.parent.mkdir(parents=True, exist_ok=True)

    if skip_existing and fits_path.exists() and (not make_plot or diag_png_path.exists()):
        log.info("[%s] Output already exists (%s); skipping.", det_str, fits_path)
        return {"detector": det_int, "status": "skipped", "fits_path": str(fits_path)}

    mission_obj = mission
    if mission_obj is None and (
        mast_l2
        or (catalog is not None and str(catalog).strip().lower() in ("mast", "mast_l4", "l4"))
        or (catalog_format == "mast_l4")
    ):
        mission_obj = _get_default_mission()

    # 1. Resolve L2 ASDF exposures (image list, local directory, or MAST query)
    if image_list is not None and os.path.isfile(image_list):
        with open(image_list, "r") as fh:
            l2_files = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
        log.info("[%s] Loaded %d exposures from image list: %s", det_str, len(l2_files), image_list)
    else:
        l2_files = find_l2_files(
            pid=pid,
            detector_int=det_int,
            filter_name=filter_upper,
            data_dir=data_dir,
            force_mast=mast_l2,
            mission=mission_obj,
            execution_plan=execution_plan,
        )

    if observation is not None:
        obs_filtered = [
            f for f in l2_files if extract_observation_from_filename(f) == int(observation)
        ]
        if not obs_filtered:
            log.error(
                "[%s] No L2 exposures matched observation=%d (available=%d). Skipping.",
                det_str,
                observation,
                len(l2_files),
            )
            return {"detector": det_int, "status": "failed", "error": "No L2 matching observation"}
        l2_files = obs_filtered

    l2_files = sorted(l2_files)
    if not l2_files:
        log.error("[%s] No L2 exposures found. Skipping.", det_str)
        return {"detector": det_int, "status": "failed", "error": "No L2 exposures found"}

    actual_idx = exposure_idx
    if actual_idx < 0 or actual_idx >= len(l2_files):
        log.warning(
            "[%s] Requested exposure index %d out of bounds (%d available); falling back to 0.",
            det_str,
            exposure_idx,
            len(l2_files),
        )
        actual_idx = 0

    asdf_filename = str(l2_files[actual_idx])
    is_remote = not os.path.isfile(asdf_filename) and not asdf_filename.startswith("s3://")
    if mission_obj is None and is_remote:
        mission_obj = _get_default_mission()
    log.info("[%s] Selected L2 image (%d/%d): %s", det_str, actual_idx, len(l2_files), asdf_filename)

    # 2. Load Image, DQ, GWCS, Photometry, and Observation Metadata
    with _open_asdf(asdf_filename, mission=mission_obj) as af:
        roman_node = af["roman"]
        image_data = np.asarray(roman_node["data"], dtype=np.float64).copy()
        dq = np.asarray(roman_node["dq"]).copy() if "dq" in roman_node else None
        meta_node = roman_node.get("meta", {}) if hasattr(roman_node, "get") else roman_node["meta"]
        gwcs = meta_node.get("wcs", None)
        phot_dict = dict(meta_node.get("photometry", {}) or {})
        obs_meta = dict(meta_node.get("observation", {}) or {})
        exp_meta = dict(meta_node.get("exposure", {}) or {})

    parsed_fn = parse_asdf_filename(asdf_filename)
    resolved_plan = obs_meta.get("execution_plan", parsed_fn.get("execution_plan", execution_plan))
    resolved_pass = obs_meta.get("pass", parsed_fn.get("pass_num", "N/A"))
    resolved_obs = obs_meta.get("observation", parsed_fn.get("observation", observation if observation is not None else 0))
    obs_date = _format_obs_date(exp_meta)

    # 3. Load Source Catalog via roman_lcs.catalog (CSV / XYM / Parquet / MAST L4)
    cat_df_raw = load_catalog(
        source=catalog,
        pid=pid,
        detector=det_int,
        filter_name=filter_upper,
        data_dir=data_dir,
        l2_files=[asdf_filename],
        format=catalog_format,
        phot_meta=phot_dict,
        mission=mission_obj,
        mast_fallback=True,
        keep_extra=True,
    )
    cat_path = str(cat_df_raw.attrs.get("catalog_path", catalog or "mast_l4"))
    cat_fmt = str(cat_df_raw.attrs.get("catalog_format", catalog_format or "auto"))
    log.info(
        "[%s] Loaded catalog (%s) with %d sources from: %s",
        det_str,
        cat_fmt,
        len(cat_df_raw),
        cat_path,
    )

    cat_df = _prepare_catalog_for_star_selection(
        cat_df_raw,
        filter_name=filter_upper,
        asdf_filename=asdf_filename,
        cat_path=cat_path,
    )
    cat_x_inb, cat_y_inb = _project_catalog_to_pixels(cat_df, gwcs=gwcs, image_shape=image_data.shape)

    # 4. Initial STPSF Model (for warm-start and diagnostic residuals)
    stpsf_ref_data: Optional[np.ndarray] = None
    initial_epsf_arg: Union[bool, Any] = False
    if use_stpsf:
        log.info(
            "[%s] Generating initial STPSF model (detector=%s, filter=%s, cutout_size=%d, oversampling=%d)...",
            det_str,
            det_str,
            filter_upper,
            cutout_size,
            oversampling,
        )
        init_model = create_stpsf_epsf(
            detector=det_str,
            filter_name=filter_upper,
            oversampling=oversampling,
            cutout_size=cutout_size,
        )
        stpsf_ref_data = np.asarray(init_model.data, dtype=np.float64).copy()
        initial_epsf_arg = init_model

    # 5. Build Global ePSF
    bg_arg: Optional[str] = None if background.lower() == "none" else background.lower()
    log.info(
        "[%s] Building global ePSF (cutout_size=%d, oversampling=%d, maxiters=%d, bkg=%s, stpsf=%s)...",
        det_str,
        cutout_size,
        oversampling,
        maxiters,
        bg_arg,
        use_stpsf,
    )
    epsf_model, fitted_stars, selected_df = build_global_epsf(
        image=image_data,
        catalog=cat_df,
        dq=dq,
        gwcs=gwcs,
        cutout_size=cutout_size,
        oversampling=oversampling,
        maxiters=maxiters,
        flux_percentile_range=flux_percentile_range,
        min_sep_factor=min_sep_factor,
        background=bg_arg,
        initial_epsf=initial_epsf_arg,
        detector=det_str,
        filter_name=filter_upper,
        progress_bar=show_progress_bar,
    )

    n_stars_used = int(len(fitted_stars))
    if n_stars_used < 1:
        log.error("[%s] No valid stars remained after cutout filtering. Skipping.", det_str)
        return {"detector": det_int, "status": "failed", "error": "0 stars used"}

    # 6. Save ePSF FITS with Complete Metadata (including NSTARS)
    pass_val = int(resolved_pass) if str(resolved_pass).isdigit() else str(resolved_pass)
    extra_header: Dict[str, Any] = {
        "INSTRUME": ("WFI", "Roman Wide Field Instrument"),
        "DETECTOR": (det_str, "Detector identifier"),
        "FILTER": (filter_upper, "Optical element / filter"),
        "PROGRAM": (int(pid), "Roman program ID"),
        "EXECPLAN": (int(resolved_plan), "Execution plan number"),
        "PASSNUM": (pass_val, "Execution pass number"),
        "OBSNUM": (int(resolved_obs), "Observation number"),
        "OBSDATE": (obs_date, "Obs UTC start date"),
        "CUTSIZE": (int(cutout_size), "Cutout size [native px]"),
        "OVERSAMP": (int(oversampling), "ePSF oversampling factor"),
        "MAXITERS": (int(maxiters), "EPSFBuilder max iterations"),
        "NSTARS": (n_stars_used, "Total stars used for ePSF"),
        "NCAT": (int(len(cat_df_raw)), "Total catalog sources"),
        "NCATINB": (int(len(cat_x_inb)), "In-bounds catalog sources"),
        "ASDF_REF": (os.path.basename(asdf_filename), "Reference L2 exposure"),
        "CAT_REF": (os.path.basename(cat_path), "Source catalog file"),
        "CAT_FMT": (cat_fmt.upper(), "Source catalog format"),
        "INIT_MOD": ("stpsf" if use_stpsf else "none", "Initial PSF warm-start"),
        "BKG_MODE": (background.lower(), "Background mode"),
    }

    saved_fits = save_epsf(
        model=epsf_model,
        filename=fits_path,
        extra_header=extra_header,
        overwrite=overwrite,
    )
    log.info("[%s] Saved global ePSF (%d stars used) to: %s", det_str, n_stars_used, saved_fits)

    # 7. Optional Multi-Panel Diagnostic Plot
    saved_plot: Optional[Path] = None
    if make_plot:
        diag_meta = {
            "pid": int(pid),
            "detector": det_str,
            "filter": filter_upper,
            "exec_plan": resolved_plan,
            "pass_num": resolved_pass,
            "observation": resolved_obs,
            "obs_date": obs_date,
            "image_name": os.path.basename(asdf_filename),
            "catalog_name": os.path.basename(cat_path),
            "catalog_format": cat_fmt,
            "n_catalog_total": int(len(cat_df_raw)),
            "n_catalog_in_bounds": int(len(cat_x_inb)),
            "n_stars_used": n_stars_used,
            "oversampling": int(oversampling),
            "cutout_size": int(cutout_size),
            "maxiters": int(maxiters),
            "background": background.lower(),
        }
        saved_plot = plot_epsf_diagnostics(
            output_png=diag_png_path,
            image_data=image_data,
            cat_x_pix=cat_x_inb,
            cat_y_pix=cat_y_inb,
            selected_df=selected_df,
            fitted_stars=fitted_stars,
            epsf_model=epsf_model,
            stpsf_ref_data=stpsf_ref_data,
            metadata=diag_meta,
        )

    return {
        "detector": det_int,
        "status": "success",
        "fits_path": str(saved_fits),
        "plot_path": str(saved_plot) if saved_plot is not None else None,
        "n_stars_used": n_stars_used,
        "n_catalog": int(len(cat_df_raw)),
    }


def _worker_process_detector(task_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable worker entry for ProcessPoolExecutor/ThreadPoolExecutor."""
    return process_detector(**task_kwargs)


def run_program_epsf(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Run global ePSF extraction sequentially or in parallel across detectors."""
    detectors = parse_detectors(args.detector)
    filter_upper = args.filter.strip().upper()
    data_dir, output_data_dir, env_file = _configure_runtime_env(
        args.smdc, args.data_dir, args.output_data_dir, args.env_file
    )

    log.info("==================================================")
    log.info("Roman ePSF Global Model Builder")
    log.info("Program ID     : %d", args.pid)
    log.info("Filter         : %s", filter_upper)
    log.info("Execution Plan : %d", args.execution_plan)
    log.info("Detectors      : %s (%d total)", detectors, len(detectors))
    log.info("Workers        : %d (%s)", args.workers, args.worker_backend)
    log.info("==================================================")

    shared_mission = _get_default_mission() if args.mast_l2 else None
    n_workers = max(1, min(int(args.workers), len(detectors)))

    base_kwargs: Dict[str, Any] = {
        "pid": args.pid,
        "filter_name": filter_upper,
        "execution_plan": args.execution_plan,
        "observation": args.observation,
        "exposure_idx": args.exposure_idx,
        "catalog": args.catalog,
        "catalog_format": args.catalog_format,
        "image_list": args.image_list,
        "data_dir": data_dir,
        "output_data_dir": output_data_dir,
        "output_dir": args.output_dir,
        "figure_dir": args.figure_dir,
        "mast_l2": args.mast_l2,
        "cutout_size": args.cutout_size,
        "oversampling": args.oversampling,
        "maxiters": args.maxiters,
        "background": args.background,
        "flux_percentile_range": tuple(args.flux_percentile_range),
        "min_sep_factor": args.min_sep_factor,
        "use_stpsf": args.stpsf,
        "make_plot": args.plot,
        "skip_existing": args.skip_existing,
        "overwrite": not args.no_overwrite,
        "show_progress_bar": n_workers == 1 and len(detectors) == 1,
        "smdc": args.smdc,
        "env_file": env_file,
    }

    results: List[Dict[str, Any]] = []
    if n_workers == 1 or len(detectors) == 1:
        for det in detectors:
            try:
                res = process_detector(detector=det, mission=shared_mission, **base_kwargs)
                results.append(res)
            except Exception as exc:
                log.exception("[WFI%02d] Failed: %s", det, exc)
                results.append({"detector": det, "status": "failed", "error": str(exc)})
        return results

    if args.worker_backend == "thread":
        executor: Union[ThreadPoolExecutor, ProcessPoolExecutor] = ThreadPoolExecutor(max_workers=n_workers)
        worker_mission = shared_mission
    else:
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"))
        worker_mission = None  # MastMissions session cannot be pickled across processes

    with executor:
        future_map = {}
        for det in detectors:
            task = dict(base_kwargs, detector=det, mission=worker_mission)
            future_map[executor.submit(_worker_process_detector, task)] = det

        for fut in as_completed(future_map):
            det = future_map[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                log.exception("[WFI%02d] Worker failed: %s", det, exc)
                results.append({"detector": det, "status": "failed", "error": str(exc)})

    results.sort(key=lambda r: int(r["detector"]))
    return results


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``roman-epsf-build``."""
    parser = argparse.ArgumentParser(
        description="Build global photutils ePSF models for Roman WFI detectors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pid", "-p", type=int, default=1055, help="Roman Program ID (e.g. 1055).")
    parser.add_argument("--filter", "-f", type=str, default="F146", help="Roman WFI filter (e.g. F146).")
    parser.add_argument(
        "--detector",
        "-d",
        type=str,
        default="all",
        help="Detector selection: 'all' (1-18), single ('2', 'WFI02', 'SCA02'), list ('1,2'), or range ('1-4').",
    )
    parser.add_argument(
        "--execution-plan",
        type=int,
        default=1,
        help="Roman execution plan number used when discovering/filtering L2 exposures.",
    )
    parser.add_argument(
        "--observation",
        "-o",
        type=int,
        default=None,
        help="Optional 3-digit observation number filter (OOO).",
    )
    parser.add_argument(
        "--exposure-idx",
        "-e",
        type=int,
        default=0,
        help="Index of the L2 exposure to use from the sorted file list.",
    )
    parser.add_argument(
        "--catalog",
        type=str,
        default=None,
        help="Catalog path (.csv, .parquet, .XYM), 'mast_l4', or omit to auto-discover.",
    )
    parser.add_argument(
        "--catalog-format",
        type=str,
        choices=["csv", "parquet", "xym", "mast_l4"],
        default=None,
        help="Explicit catalog format overriding file extension detection.",
    )
    parser.add_argument(
        "--image-list",
        type=str,
        default=None,
        help="Text file listing L2 ASDF paths (one per line).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Input base/PID directory containing catalogs/ and l2/.",
    )
    parser.add_argument(
        "--output-data-dir",
        type=str,
        default=None,
        help="Base output directory for pid<PID>/{epsf,figures} (defaults to --data-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Explicit directory where ePSF FITS files are written.",
    )
    parser.add_argument(
        "--figure-dir",
        type=str,
        default=None,
        help="Explicit directory where diagnostic PNG plots are written.",
    )
    parser.add_argument(
        "--mast-l2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Query MAST directly for L2 exposures instead of searching --data-dir locally.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Path to env/config file setting MAST_API_TOKEN (e.g. romcom_config.env).",
    )
    parser.add_argument(
        "--smdc",
        action="store_true",
        default=False,
        help="Use SMDC compute-node defaults (/home/jimartin/romcom inputs, /data/jimartin/romcom outputs).",
    )
    parser.add_argument("--cutout-size", type=int, default=25, help="Star cutout stamp size in pixels (odd).")
    parser.add_argument("--oversampling", type=int, default=3, help="ePSF oversampling factor.")
    parser.add_argument("--maxiters", type=int, default=5, help="Maximum EPSFBuilder iterations.")
    parser.add_argument(
        "--background",
        type=str,
        choices=["global", "2d", "none"],
        default="2d",
        help="Background subtraction method prior to cutout extraction.",
    )
    parser.add_argument(
        "--flux-percentile-range",
        type=float,
        nargs=2,
        default=[50.0, 99.0],
        metavar=("LOW", "HIGH"),
        help="Target flux percentile window used to select bright, unsaturated stars.",
    )
    parser.add_argument(
        "--min-sep-factor",
        type=float,
        default=1.0,
        help="Minimum neighbor isolation distance in units of --cutout-size.",
    )
    parser.add_argument(
        "--stpsf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm-start EPSFBuilder with an initial stpsf model.",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate multi-panel diagnostic PNG plots.",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent workers when processing multiple detectors.",
    )
    parser.add_argument(
        "--worker-backend",
        type=str,
        choices=["process", "thread"],
        default="process",
        help="Parallelism backend used when --workers > 1 across multiple detectors.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip detector if target ePSF FITS (and plot if --plot) already exists.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail instead of overwriting existing ePSF FITS files.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    return build_parser().parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ``roman-epsf-build``."""
    args = parse_args(argv)
    results = run_program_epsf(args)

    succeeded = [r["detector"] for r in results if r["status"] in ("success", "skipped")]
    failed = [r["detector"] for r in results if r["status"] not in ("success", "skipped")]

    log.info("==================================================")
    log.info("Run Summary: %d succeeded/skipped (%s) | %d failed (%s)", len(succeeded), succeeded, len(failed), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
