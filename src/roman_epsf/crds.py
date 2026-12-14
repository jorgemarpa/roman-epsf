"""
roman_epsf.crds
===============
Query, download, and load Roman WFI ePSF reference models from STScI's
Calibration Reference Data System (CRDS).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from astropy.nddata import NDData
from photutils.psf import GriddedPSFModel, ImagePSF
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

log = logging.getLogger(__name__)

DEFAULT_CRDS_SERVER_URL = "https://roman-crds.stsci.edu"
DEFAULT_CRDS_CACHE_DIR = "~/.crds_cache"

__all__ = ["fetch_crds_epsf", "load_crds_epsf"]


def _normalize_detector_name(detector: int | str) -> str:
    """Normalize detector specifier (e.g., 2, '02', 'WFI02') to 'WFI##'."""
    if isinstance(detector, str):
        tok = detector.strip().upper()
        for prefix in ("WFI", "SCA"):
            if tok.startswith(prefix):
                tok = tok[len(prefix) :]
        det_int = int(tok)
    else:
        det_int = int(detector)
    if det_int < 1 or det_int > 18:
        raise ValueError(f"Roman WFI detector must be 1..18, got {detector!r}.")
    return f"WFI{det_int:02d}"


def fetch_crds_epsf(
    detector: int | str,
    filter_name: str,
    *,
    start_time: str | None = None,
    context: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Query Roman CRDS for the best-matching ``epsf`` reference ASDF file.

    Parameters
    ----------
    detector : int or str
        WFI detector (1–18 or ``'WFI02'``).
    filter_name : str
        Optical element (e.g. ``'F146'``).
    start_time : str, optional
        ISO exposure start time (defaults to ``'2026-10-01T00:00:00'``).
    context : str, optional
        CRDS ``.pmap`` context; ``None`` uses the operational default.
    cache_dir : str or Path, optional
        Local CRDS cache directory (defaults to ``$CRDS_PATH`` or ``~/.crds_cache``).

    Returns
    -------
    Path
        Local path to the cached ``roman_wfi_epsf_*.asdf`` reference file.
    """
    os.environ.setdefault("CRDS_SERVER_URL", DEFAULT_CRDS_SERVER_URL)
    os.environ.setdefault("CRDS_OBSERVATORY", "roman")
    if cache_dir is not None:
        os.environ["CRDS_PATH"] = os.path.expanduser(str(cache_dir))
    else:
        os.environ.setdefault("CRDS_PATH", os.path.expanduser(DEFAULT_CRDS_CACHE_DIR))

    try:
        import crds
    except ImportError as exc:
        raise ImportError(
            "The 'crds' package is required to query Roman CRDS. "
            "Install it with: pip install 'roman-epsf[crds]'"
        ) from exc

    det_str = _normalize_detector_name(detector)
    filt_str = filter_name.strip().upper()
    header = {
        "ROMAN.META.INSTRUMENT.NAME": "WFI",
        "ROMAN.META.INSTRUMENT.DETECTOR": det_str,
        "ROMAN.META.INSTRUMENT.OPTICAL_ELEMENT": filt_str,
        "ROMAN.META.EXPOSURE.START_TIME": start_time or "2026-10-01T00:00:00",
        "ROMAN.META.EXPOSURE.TYPE": "WFI_IMAGE",
    }

    refs = crds.getreferences(
        header,
        reftypes=["epsf"],
        context=context,
        observatory="roman",
    )
    epsf_path = Path(refs["epsf"])
    log.info("CRDS resolved epsf for %s %s -> %s", det_str, filt_str, epsf_path)
    return epsf_path


def _select_axis_index(values: Any, target: Any, *, is_numeric: bool) -> tuple[int, Any]:
    """Select the index in *values* matching *target* (nearest if numeric)."""
    if values is None or len(values) == 0:
        return 0, target
    seq = list(values)
    if is_numeric:
        arr = np.asarray(seq, dtype=float)
        idx = int(np.argmin(np.abs(arr - float(target))))
        return idx, seq[idx]
    if target in seq:
        idx = seq.index(target)
        return idx, seq[idx]
    # Fallback to middle SED if requested spectral type is not in the file
    idx = len(seq) // 2
    log.warning(
        "Requested spectral_type %r not in %s; using %r.",
        target,
        seq,
        seq[idx],
    )
    return idx, seq[idx]


def _interpolate_grid_stamp(
    psf_3d: np.ndarray,
    pixel_x: np.ndarray,
    pixel_y: np.ndarray,
    position: tuple[float, float],
) -> np.ndarray:
    """Interpolate a (n_grid, ny, nx) PSF stack at detector (x, y)."""
    if psf_3d.shape[0] == 1:
        return np.asarray(psf_3d[0], dtype=np.float64).copy()

    px, py = float(position[0]), float(position[1])
    pts = np.column_stack([np.asarray(pixel_x, dtype=float), np.asarray(pixel_y, dtype=float)])
    n_grid, ny, nx = psf_3d.shape
    flat_vals = np.asarray(psf_3d, dtype=np.float64).reshape(n_grid, ny * nx)

    lin = LinearNDInterpolator(pts, flat_vals)
    interp_flat = lin(px, py)
    if np.any(~np.isfinite(interp_flat)):
        near = NearestNDInterpolator(pts, flat_vals)
        interp_flat = near(px, py)
    return np.asarray(interp_flat, dtype=np.float64).reshape(ny, nx)


def load_crds_epsf(
    source: str | Path | Any,
    *,
    defocus: float = 0.0,
    spectral_type: str | None = "G2V",
    position: tuple[float, float] | None = None,
    gridded: bool = False,
) -> tuple[ImagePSF | GriddedPSFModel, dict[str, Any]]:
    """Load a Roman CRDS ``EpsfRefModel`` ASDF file as a photutils PSF model.

    Parameters
    ----------
    source : str, Path, or EpsfRefModel
        Path to a CRDS ``roman_wfi_epsf_*.asdf`` file or an opened ``EpsfRefModel``.
    defocus : float, default=0.0
        Defocus wave value to select from ``psf`` axis 0.
    spectral_type : str or None, default='G2V'
        SED spectral type to select from ``psf`` axis 1.
    position : (float, float), optional
        Detector ``(x, y)`` pixel position at which to evaluate the 2D ``ImagePSF``
        when ``gridded=False`` (defaults to detector center ``(2044.0, 2044.0)``).
    gridded : bool, default=False
        If ``False`` (default), interpolate the spatial grid at *position* and
        return a 2D :class:`photutils.psf.ImagePSF`. If ``True``, return a
        :class:`photutils.psf.GriddedPSFModel` over all ``(pixel_x, pixel_y)`` nodes.

    Returns
    -------
    model : ImagePSF or GriddedPSFModel
        Photutils PSF model ready for ``PhotutilsPSFAdapter``.
    meta : dict
        Extracted CRDS ePSF metadata (``oversample``, ``defocus``, ``spectral_type``,
        ``pixel_x``, ``pixel_y``, ``position``, ``source``).
    """
    opened = False
    if isinstance(source, (str, os.PathLike)):
        try:
            import roman_datamodels as rdm
        except ImportError as exc:
            raise ImportError(
                "The 'roman-datamodels' package is required to open CRDS EpsfRefModel files. "
                "Install it with: pip install 'roman-epsf[crds]'"
            ) from exc
        model_obj = rdm.open(str(source))
        opened = True
    else:
        model_obj = source

    try:
        if isinstance(source, GriddedPSFModel):
            psf_3d = np.asarray(source.data, dtype=np.float64)
            xypos = np.asarray(source.meta.get("grid_xypos", [(2044.0, 2044.0)]), dtype=float)
            pixel_x, pixel_y = xypos[:, 0], xypos[:, 1]
            ov = np.atleast_1d(source.meta.get("oversampling", 1))
            oversample = int(ov[0])
            chosen_def = defocus
            chosen_sed = spectral_type
        else:
            meta_node = model_obj.meta
            psf_arr = np.asarray(model_obj.psf, dtype=np.float64)
            if psf_arr.ndim != 5:
                raise ValueError(
                    f"Expected 5D CRDS EpsfRefModel.psf (defocus, spectral_type, grid, y, x), got {psf_arr.shape}."
                )

            oversample = int(getattr(meta_node, "oversample", 1))
            pixel_x = np.asarray(meta_node.pixel_x, dtype=float)
            pixel_y = np.asarray(meta_node.pixel_y, dtype=float)
            def_idx, chosen_def = _select_axis_index(getattr(meta_node, "defocus", None), defocus, is_numeric=True)
            sed_idx, chosen_sed = _select_axis_index(
                getattr(meta_node, "spectral_type", None),
                spectral_type if spectral_type is not None else "G2V",
                is_numeric=False,
            )

            psf_3d = psf_arr[def_idx, sed_idx]  # (n_grid, ny, nx)

        pos = (2044.0, 2044.0) if position is None else (float(position[0]), float(position[1]))

        if gridded:
            psf_norm = psf_3d.copy()
            sums = psf_norm.sum(axis=(1, 2), keepdims=True)
            sums = np.where(sums > 0, sums, 1.0)
            psf_norm /= sums
            nd = NDData(
                data=psf_norm,
                meta={
                    "grid_xypos": list(zip(pixel_x.tolist(), pixel_y.tolist())),
                    "oversampling": oversample,
                },
            )
            psf_out: ImagePSF | GriddedPSFModel = GriddedPSFModel(nd)
        else:
            psf_2d = _interpolate_grid_stamp(psf_3d, pixel_x, pixel_y, pos)
            s = float(psf_2d.sum())
            if s > 0 and np.isfinite(s):
                psf_2d /= s
            psf_out = ImagePSF(psf_2d, oversampling=oversample)

        info = {
            "source": "CRDS",
            "oversample": oversample,
            "defocus": chosen_def,
            "spectral_type": chosen_sed,
            "pixel_x": pixel_x,
            "pixel_y": pixel_y,
            "position": pos,
            "gridded": gridded,
        }
        return psf_out, info
    finally:
        if opened and hasattr(model_obj, "close"):
            model_obj.close()
