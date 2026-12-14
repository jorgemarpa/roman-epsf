[![PyPI](https://img.shields.io/pypi/v/roman-epsf.svg)](https://pypi.org/project/roman-epsf)
[![pytest](https://github.com/jorgemarpa/roman-epsf/actions/workflows/pytest.yaml/badge.svg)](https://github.com/jorgemarpa/roman-epsf/actions/workflows/pytest.yaml)
[![mypy](https://github.com/jorgemarpa/roman-epsf/actions/workflows/mypy.yaml/badge.svg)](https://github.com/jorgemarpa/roman-epsf/actions/workflows/mypy.yaml)
[![ruff](https://github.com/jorgemarpa/roman-epsf/actions/workflows/ruff.yaml/badge.svg)](https://github.com/jorgemarpa/roman-epsf/actions/workflows/ruff.yaml)
[![Docs](https://github.com/jorgemarpa/roman-epsf/actions/workflows/deploy-mkdocs.yaml/badge.svg)](https://github.com/jorgemarpa/roman-epsf/actions/workflows/deploy-mkdocs.yaml)

# roman-epsf

`roman-epsf` provides effective Point Spread Function (ePSF) modeling algorithms tailored for the **Nancy Grace Roman Space Telescope Wide Field Instrument (WFI)**. It provides two pluggable, high-precision algorithms for constructing empirical and semi-analytical ePSFs from calibrated Roman WFI exposures.

---

## About NASA Roman & the Galactic Bulge Time Domain Survey

The **Nancy Grace Roman Space Telescope** is NASA's new flagship observatory, engineered to explore the infrared universe with unprecedented speed and precision. Its primary imaging camera, the **Wide Field Instrument (WFI)**, combines 18 Sensor Chip Assemblies (SCAs) totaling 300 megapixels to yield a 0.281 deg² field of view—roughly 100 times that of the Hubble Space Telescope at comparable resolution (0.11 arcsec/pixel).

A cornerstone community initiative of Roman is the **Galactic Bulge Time Domain Survey (GBTDS)**. By continuously monitoring ~2 square degrees in the dense, dust-obscured Milky Way bulge with ~12-minute sampling over six 62-day seasons in the near-infrared, the GBTDS will detect tens of thousands of exoplanets via the transiting method, discover stellar oscillations, and measure billions of stellar positions.

### The TRExS Project: Transits in the Roman Galactic EXoplanet Survey

**TRExS** ([Transits in the Roman Galactic EXoplanet Survey](https://www.stsci.edu/contents/events/roman/2023/november/transits-in-the-roman-galactic-exoplanet-survey-trexs)) is a Wide Field Science initiative and a Roman Cycle 1 designed to maximize the transit science return from Roman's GBTDS. While the GBTDS is nominally optimized for gravitational microlensing, its high-cadence time-series imaging of hundreds of millions of stars toward the Galactic Center makes it one of the most powerful transiting exoplanet surveys ever conceived.

Key pillars of TRExS include:
- **Massive Exoplanet Yields:** TRExS is predicted to discover between **~100,000 transiting exoplanets**, expanding the catalog of known exoplanets by orders of magnitude compared to Kepler and TESS.
- **Statistical Demographics of Rare Systems:** The enormous sample size places stringent demographic constraints on intrinsically rare planetary architectures, ultra-short-period planets, planets orbiting evolved or giant stars, and brown dwarf companions.
- **Galactic Depth & Diversity:** Probing deep through the Galactic disk into the inner bulge, TRExS observes stars across diverse stellar populations, metallicities, and Galactic environments, mapping how planet occurrence varies throughout the Milky Way.
- **Near-Infrared Atmospheres:** Leveraging Roman's near-infrared bandpass (WFI F146 and companion filters), TRExS enables direct atmospheric detection and thermal emission measurements (e.g., secondary eclipses and phase curves) for thousands of transiting giant planets at a population level.
- **Survey Synergy:** By pairing transit discoveries with microlensing detections in the same survey footprint, Roman and TRExS will establish a unified census of planetary systems spanning orbital separations from <0.1 AU out to free-floating planets.

Within the TRExS software ecosystem, `roman-epsf` generates the high-fidelity empirical and semi-analytical effective PSF (ePSF) models required by `roman-lcs` for precision crowded-field photometry.

---

## Modeling Methods

| Module | Algorithm | Best suited for |
|--------|-----------|-----------------|
| `roman_epsf.photutils` | `photutils.psf.EPSFBuilder` — iterative stamp-stacking & sub-pixel centroiding | Bright, isolated stars; high-fidelity core modeling; global and spatial grid ePSF maps. |
| `roman_epsf.psfmachine` | Polar B-spline modeling (NumPy/SciPy, inspired by PSFMachine) | Large star samples in crowded fields; faint or moderately blended stars; compact parameter storage. |

Both methods share the `roman_epsf.star_selection` module for isolation filtering, flux-percentile selection, and Data Quality (DQ) bitmasking.

---

## Installation

`roman-epsf` requires Python ≥ 3.11.

### User Installation with `pip`

Install the latest release from PyPI:

```bash
pip install roman-epsf
```

To include Roman Data Quality (`dq`) handling from `roman-datamodels`:

```bash
pip install "roman-epsf[dq]"
```

To install the CLI builder (`roman-epsf-build`) with `roman-lcs` catalog support, `matplotlib`, and `stpsf`:

```bash
pip install "roman-epsf[cli]"
```

Or install from a local clone with all optional extras:

```bash
git clone https://github.com/jorgemarpa/roman-epsf.git
cd roman-epsf
pip install -e ".[all]"
```

### Development Installation with `uv`

We recommend [uv](https://docs.astral.sh/uv/) for development. When developing across the TRExS Roman toolchain, `roman-epsf` can link to a local editable copy of `roman-cuts`:

```bash
# Clone repository
git clone https://github.com/jorgemarpa/roman-epsf.git
cd roman-epsf

# Sync environment with all development and optional extras
uv sync --all-extras

# Run tests
uv run pytest -v

# Run linting and type checking
uv run ruff check .
uv run mypy src/

# Build and preview documentation locally
uv run mkdocs serve
```

---

## Quickstart Guide

### 1. Star Selection

Select suitable PSF stars from a catalog and extract background-subtracted cutouts:

```python
from roman_epsf import select_stars, extract_star_cutouts

# Filter stars by isolation and flux distribution
stars_df = select_stars(
    catalog=catalog,              # pd.DataFrame with coordinates
    image_shape=image.shape,      # (ny, nx)
    cutout_size=25,
    flux_percentile_range=(60, 99),
    min_sep_factor=1.2,           # Isolation radius factor
    gwcs=wcs,                     # Optional GWCS if catalog contains RA/Dec
)

# Extract calibrated star cutouts with Data Quality masking
# dq_mask="soft" (default) flags DO_NOT_USE | SATURATED | JUMP_DET | DEAD | HOT;
# use dq_mask="hard" (or RomanDQMask.from_flags([...])) for stricter masking
nddata, cutouts, stars_df, bkg_std = extract_star_cutouts(
    image=image,
    dq=dq,
    stars_df=stars_df,
    cutout_size=25,
    background="global",          # "global", "2d", or None
    dq_mask="soft",
)
```

### 2. `photutils` Method — Iterative Stamp-Stacking [RECOMMENDED]

#### Global ePSF from an Exposure

```python
from roman_epsf import build_global_epsf, save_epsf, load_epsf

# Build global ePSF model across an exposure
epsf, fitted_stars, stars_df = build_global_epsf(
    image=image,
    catalog=catalog,
    dq=dq,
    cutout_size=25,
    oversampling=3,
    background="global",
)

# Save to standard FITS format
save_epsf(epsf, "roman_epsf.fits", extra_header={"FILTER": "F146", "SCA": 2})

# Reload from FITS
loaded_epsf, header = load_epsf("roman_epsf.fits")
```

The figure below shows an example global ePSF built from real Roman WFI data (Program `1055`, `WFI04`, `F146`) with `oversampling=3`: the 2D oversampled ePSF (left) and log-scale horizontal/vertical central cross-sections (right):

![Global ePSF from Roman WFI PID 1055 WFI04 F146](./pid01055_wfi04_f146_epsf.png)

#### Spatially Varying Grid ePSF

```python
from roman_epsf import build_grid_epsf, save_epsf

# Build a 4x4 spatial grid of ePSF models across the detector
grid = build_grid_epsf(
    image=image,
    catalog=catalog,
    dq=dq,
    n_grid_x=4,
    n_grid_y=4,
    cutout_size=25,
    oversampling=3,
)

# Save multi-cell grid model to FITS
save_epsf(grid, "roman_grid_epsf.fits")
```

#### Multi-Epoch ePSF

```python
from roman_epsf import build_multiepoch_epsf

# Build composite ePSF from multiple dithered cutouts
# cutout_list: list of dicts with keys 'data', 'dq', 'cutout_center', 'origin'
epsf, fitted_stars = build_multiepoch_epsf(cutout_list, oversampling=3)
```

### 3. `psfmachine` Method — Polar B-Spline Modeling

The polar B-spline method represents the PSF using continuous 2D radial and azimuthal B-splines, providing stable convergence even in dense star fields:

```python
from roman_epsf import select_stars
from roman_epsf.psfmachine import (
    build_pixel_arrays,
    fit_epsf,
    evaluate_epsf,
    save_model,
    load_model,
)

# Select stars (can include fainter sources)
stars_df = select_stars(catalog, image.shape, cutout_size=25, flux_percentile_range=(20, 98))

# Assemble normalized pixel coordinate arrays
dx, dy, norm_flux, star_idx = build_pixel_arrays(image, dq, stars_df, cutout_size=25)

# Fit continuous polar B-spline model
model = fit_epsf(
    dx=dx,
    dy=dy,
    norm_flux=norm_flux,
    n_r_knots=12,
    n_phi_knots=15,
    rmin=0.5,
    rmax=12.0,
)

# Evaluate on an oversampled grid for photometry
psf_array = evaluate_epsf(model, cutout_size=25, oversampling=4)

# Save compact B-spline weights to FITS
save_model(model, "roman_psm_weights.fits")
loaded_model, header = load_model("roman_psm_weights.fits")
```

---

## Command-Line Tool (`roman-epsf-build`)

`roman-epsf` installs the `roman-epsf-build` CLI (requires `[cli]` extras: `pip install "roman-epsf[cli]"`) to construct global `photutils` ePSF models across single detectors, detector lists, or all 18 WFI SCAs using the same directory layout and catalog loader as `roman-lcs`.

> [!WARNING]
> The `roman-epsf-build` CLI is **only available when `roman-lcs` is also installed** in the environment (it imports `roman_lcs.catalog` and `roman_lcs` path/L2 helpers; install both via `pip install "roman-epsf[cli]" roman-lcs` or `uv pip install -e roman-epsf[cli] -e roman-lcs`).

### Key Capabilities

- **Global `photutils` mode**: Builds global ePSFs via `build_global_epsf` warm-started with `stpsf` (`--stpsf` / `--no-stpsf`).
- **Unified catalog support (`roman_lcs.catalog`)**: Auto-discovers or reads local `MATCHUP.MASTER.XYM` (default), CSV exports (`*_clean_export.csv`), local Parquet files, or remote **MAST L4** Parquet catalogs (`--catalog`, `--catalog-format`).
- **L2 image discovery & execution plans**: Searches local `<pid_dir>/l2/` filtered by `--execution-plan` (and optional `--observation`), reads explicit `--image-list` files, or queries MAST directly with `--mast-l2`.
- **Canonical `roman-lcs` output paths**:
  - Models: `<out_pid_dir>/epsf/roman_epsf_pid<PID>_wfi<DD>_<filter>_global.fits` (directly discoverable by `roman-lc-extract` / `roman-lc-extract-batch`), storing `NSTARS`, `NCAT`, `NCATINB`, `EXECPLAN`, `PASSNUM`, `OBSNUM`, `OBSDATE`, `ASDF_REF`, and `CAT_REF` in the PrimaryHDU header.
  - Diagnostic plots (`--plot`): `<out_pid_dir>/figures/epsf/roman_epsf_pid<PID>_wfi<DD>_<filter>_global_diag.png`.
- **Parallel detector execution**: Run all 18 detectors concurrently using `-j/--workers` and `--worker-backend {process,thread}`.

### CLI Usage Examples

```bash
# Single detector using local pid01055 L2 images and catalogs, with diagnostic plot
roman-epsf-build --pid 1055 --filter F146 --detector 2 --execution-plan 1 \
    --data-dir /path/to/romcom --plot

# Build ePSFs for all 18 detectors in parallel across 6 processes
roman-epsf-build --pid 1055 --filter F146 --detector all --execution-plan 1 \
    -j 6 --worker-backend process --data-dir /path/to/romcom --plot

# Query MAST L2 images & L4 catalogs with SMDC defaults
roman-epsf-build --pid 1055 --filter F146 --detector 1-4 --smdc --mast-l2 --plot
```

When `--plot` is enabled, the multi-panel diagnostic PNG displays: (1) the full detector exposure with in-bounds catalog stars and selected ePSF stars overlaid, (2) a 5×5 subgrid of up to 25 selected star cutout stamps, (3) the resulting 2D oversampled global ePSF model, (4) central horizontal/vertical log cross-sections compared to `stpsf`, (5) the 2D `ePSF - stpsf` residual map, and a metadata banner with PID, detector, filter, execution plan, pass, observation date, exposure filename, star counts, and oversampling.

---

## Working with Real Roman Data

To build ePSF models from calibrated Roman WFI Level-2 (`_cal.asdf`) exposures and Level-4 (`_cat.parquet`) or local catalogs:

1. **Install DQ & cloud data support**:
   ```bash
   pip install "roman-epsf[dq]" "roman-cuts[com]"
   ```
2. **Load L2 exposures & catalogs**: Use `roman_cuts.com.query_mast_files`, `_open_asdf`, and `open_parquet` (or local `.asdf` / `.parquet` / `.csv` files) to extract `roman["data"]`, `roman["dq"]`, and `roman["meta"]["wcs"]` (GWCS).
3. **Warm-start with `stpsf` (optional)**: Set `STPSF_PATH` in your environment pointing to your `stpsf-data` directory and pass `initial_epsf=True, detector="WFI02", filter_name="F146"` to `build_global_epsf` or `build_grid_epsf`.
4. **Canonical output naming**: Save models as `roman_epsf_pid<PID>_wfi<DD>_<filter>_global.fits` inside `<data_dir>/pid<PID>/epsf/` so `roman-lcs` discovers them automatically.

```python
from astroquery.mast import MastMissions, Observations
from roman_cuts.com import query_mast_files
from roman_cuts.com.io import _open_asdf, open_parquet
from roman_epsf import build_global_epsf, save_epsf

mission = MastMissions(mission="roman")
Observations.enable_cloud_dataset()

products_l2, _ = query_mast_files(program_id=1055, detector=2, filter_name="F146", file_type="l2", mission=mission)
products_l4, _ = query_mast_files(program_id=1055, detector=2, filter_name="F146", file_type="l4", mission=mission)

with _open_asdf(products_l2["filename"][0], mission=mission) as af:
    image = af["roman"]["data"][:]
    dq = af["roman"]["dq"][:]
    gwcs = af["roman"]["meta"]["wcs"]

catalog = open_parquet(products_l4["filename"][0])
epsf, fitted_stars, selected_df = build_global_epsf(
    image=image, catalog=catalog, dq=dq, gwcs=gwcs,
    cutout_size=25, oversampling=3, background="2d", initial_epsf=True,
    detector="WFI02", filter_name="F146",
)
save_epsf(epsf, "roman_epsf_pid1055_wfi02_f146_global.fits")
```

---

## Tutorials

Step-by-step Jupyter notebook walkthroughs for real Roman data are available in [`docs/`](./):

- [Global ePSF with Photutils (`tutorial-photutils-epsf.ipynb`)](./tutorial-photutils-epsf.ipynb) — Querying MAST L2/L4 products, star selection, `stpsf` warm-starting, building/saving a global ePSF, and FITS round-trip verification.
- [Global ePSF with PSFMachine (`tutorial-psfmachine-epsf.ipynb`)](./tutorial-psfmachine-epsf.ipynb) — Polar B-spline PSF modeling in crowded Roman fields, centroid refinement, and spline weight serialization.

---

## FITS Serialization Formats

`roman-epsf` outputs self-documenting FITS files compatible with standard astronomy tooling:
- **Single ePSF**: `PrimaryHDU` containing the 2D oversampled PSF image, with keywords `OVERSMPX`, `OVERSMPY`, `ORIGIN_X`, `ORIGIN_Y`, and `EPSFGRID=False`.
- **Grid ePSF**: `PrimaryHDU` metadata + one `ImageHDU` per spatial grid cell (`CELL_IY_IX`) + `BinTableHDU` (`GRID_GEOM`) storing cell centers and star counts (`EPSFGRID=True`).
- **PSFMachine Spline**: `PrimaryHDU` metadata + `ImageHDU "WEIGHTS"` (B-spline coefficients) + `ImageHDU "R_KNOTS"` (radial knot locations).

---

## Changelog

See [CHANGELOG.md](https://github.com/jorgemarpa/roman-epsf/blob/main/CHANGELOG.md) for a complete release history.
