# Changelog

All notable changes to disp-xr. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Correction layers in virtual frames. `build_virtual_frame(..., corrections=True)`
  also references each granule's `/corrections` layers (`ionospheric_delay`,
  `solid_earth_tide`, `perpendicular_baseline`) in a `corrections` group under the
  frame's group, on the same `time` and `reference_time`; a group keeps them in
  step as it is extended. `add_virtual_corrections` adds them to a group built
  without them, in one commit, without touching its other layers.
  `open_virtual(..., corrections=True)` returns them as in the granules (relative
  to each ministack's reference, like `open_disp(..., corrections=True)`), and
  `validate_virtual` checks them against `/corrections` when the group has them.
- `open_frame(..., corrections=True)` chains the correction layers like
  displacement as they are read (nothing more is stored), zero at the start date,
  and lists them in `attrs["corrections_chained"]`. `correct` accepts such a frame:
  chaining is linear, so subtracting chained corrections from the chained
  displacement equals chaining the corrected granules (checked to 1e-6 m).

### Changed

- `correct` still refuses chained data whose correction layers were not chained
  with it, and external corrections on chained data, with a message that points
  at `open_frame(..., corrections=True)`.

## [0.7.0] - 2026-11-03

Per-series models and rate changes. `fit_series` runs geepers' smooth trend and
linearity test on every multilooked cell, both provisional; the linearity test is
read through `significant`, after a V&V on DISP-S1 (`docs/studies/series_vnv.md`).
`Trajectory` takes changes of rate at known dates. The `gnss` extra now installs
from PyPI (geepers 0.4.0). No value changes to existing functions. DISP-NISAR
support moves to 0.8.

### Added

- `fit_series(cube, model)` (provisional; `gnss` extra): geepers per-series
  models as maps, on 5 x 5 median cells in 30-day bins by default. A Dataset that
  is not chained raises, and one that is not re-referenced warns.
  - `"smooth"`: a time-varying rate without an assumed shape, with the
    random-walk limit of 5 mm/sqrt(yr) geepers recommends for DISP-S1.
  - `"linearity"`: whether a single rate is enough, and for how long. Read
    `significant` (smaller p-value below `alpha`, 0.01, and `departure` above
    `min_departure_mm`, 10 mm), not `linearity_model`, which flags 59 % of straight
    lines at typical noise. `velocity`, `velocity_sigma` and `validity_years` come
    from a second fit with `uncertainty_noise` (`"RWFNWN"`; `None` for one fit).
    Checked for false alarms on two regions and for detection, of departures above
    about 20 mm, on one. `breakpoint` and `rate_after` are not fit for dating or
    extrapolation.
- `Trajectory(rate_changes=("2021-06-01",))`: changes of rate at known dates
  (hinges `max(0, t - t_change)`, the series stays continuous), as in geepers
  `estimate_trend(rate_change_dates=...)`. `fit_trajectory` and
  `fit_velocity(method="ols")` also return `present_velocity` and
  `present_velocity_sigma`, the rate after the last change, with the
  covariance of the terms in the sigma; `velocity` stays the rate before the
  first change. The other `fit_velocity` methods report one rate, so they
  refuse rate changes rather than return the first segment's rate.
- `docs/studies/series_vnv.md`: the V&V of the linearity test and of change
  points (synthetic series, GNSS pairs on F11116, F38502 and F08882, two tracks,
  holdout).

### Changed

- The `gnss` extra installs from PyPI: it needs geepers 0.4.0, now released.

## [0.6.0] - 2026-10-21

Frame repositories: a whole DISP frame as one Icechunk repository of virtual
references to its granules, one group per production, plus the rebasing
between ministacks stored once (`add_chain_offsets`), so `open_frame` returns
the continuous series, equal to `chain(open_disp(...))` bit for bit, in
seconds and with late epochs read in 2-3 s instead of 35-48 s (F11116, 389
granules). References can be parsed from local copies and point at the
published granules (`reference_urls`). No value changes to existing
functions. DISP-NISAR support moves to 0.7.

### Added

- `build_virtual_frame(..., reference_urls={name: url})`: parse local
  copies of granules and store other URLs in the references, for example
  ASF's `s3://` objects (copies must be byte-identical; CMR lists an MD5
  per granule). The virtual chunk container is registered for the URLs'
  location, and writing needs no credentials.
- Frame repositories (`disp_xr.frame`): `add_chain_offsets(repo)` stores,
  in a native `chain` group next to a virtual frame, the offset map of each
  ministack (the chained displacement at its reference date), and
  `open_frame(repo, tag=...)` returns the continuous series from it, equal
  to `chain(open_disp(granules))` bit for bit, reading every epoch as itself
  and one offset map. New ministacks only need their own offsets
  (incremental), every `production/*` group is read in time order (mixed
  precisions cast to float32, as in `open_disp`), and the offsets are plain
  Zarr for readers without disp-xr. On F11116 (389 granules, three
  productions), a last-epoch map took 2 s against 37-48 s with `chain`.

- `group=` in `build_virtual_frame`, `open_virtual`, `validate_virtual` and
  `open_icechunk`: one repository can hold a frame whose granules come from
  several productions (one group each, since one virtual array cannot mix
  dtypes), next to other groups such as stored chain offsets. On F11116
  (2025-04 float32, 2025-11 and 2026-08 float64 productions) the three groups
  plus native chain offsets reproduce `chain(open_disp(...))` bit for bit.

## [0.5.2] - 2026-10-19

Icechunk stores and virtual frames open with dask chunks fit for
processing, as Zarr stores do since 0.5.1: `open_icechunk` by shard, and
`open_virtual` as `open_disp` does. Before, both opened without dask, so
chaining a virtual frame, or any computation on an Icechunk store, loaded
all of it into memory (also in `disp_xr serve`). The Icechunk gallery page
is now a full tutorial. No value changes.

### Changed

- `open_icechunk` gives one dask chunk per shard by default
  (`chunks="shards"`), like `open_zarr`. Before, its default (`chunks=None`)
  gave no dask at all, so any computation loaded the whole store, and
  `chunks={}` gave one chunk per 64 x 64 read chunk. Values are unchanged;
  `chunks=None` still gives no dask.

### Fixed

- `open_virtual` chunks a virtual frame as `open_disp` does
  (`chunks="native"`: one epoch by `chunks.read_block` pixels). Without dask,
  `chain(open_virtual(...))` loaded the whole frame when called, and so did
  `disp_xr serve` on a virtual frame, whose docs said it chained lazily.

### Documentation

- The Icechunk gallery page (`virtual_frames`) became a full tutorial: when
  to use a virtual frame or a versioned store, chunks for processing, the
  commit history and its provenance, branches, and S3.

## [0.5.1] - 2026-10-15

Full frames now fit the memory budget (8 GB per worker, about 4 GB for the
coordinator) when processed from a store: `dxr.open_zarr` opens a store
with one dask chunk per shard, which cuts graphs 30 to 120 times, and GLS
no longer exceeds 8 GB per worker on masked data (follow-ups #93 and #94 of
the T37 profile; numbers in `docs/performance.md`). No value changes.

### Added

- `dxr.open_zarr(store)`: opens a Zarr store with one dask chunk per shard
  (#93). `xarray.open_zarr` chunks a `to_zarr` store by its 64 x 64 read
  chunks, about 16,000 per variable on a full DISP-S1 frame, and every graph
  built on it carries them: on five epochs of F11116, an OLS fit was 146,773
  tasks, a 1 km downsample 2.16 M and a quadtree 1.87 M; by shard they are
  217, 2,022 and 3,357. `disp_xr serve` (`open_store`) uses it; values and
  decoding are unchanged.
- `benchmarks/profile_frame.py --read-block N --store PATH`: profile with a
  larger read block, or the store-first path (write the chained cube once,
  then process the store).

### Changed

- PyPI classifiers for Python 3.12, 3.13 and 3.14, the versions CI tests.

### Fixed

- `fit_velocity(method="gls")` memory on masked data (#94). Pixels missing
  `k` epochs were solved as one `(pixels, k, k)` stack; on a masked
  full-frame block (median 150 of 390 epochs missing) that took 18.7 GB for
  256 x 256 pixels on one thread. The stacks are now solved in pieces of at
  most 64 MB: 2.7 GB for the same block, results identical.
- GLS noise sampling sets the one-BLAS-thread limit once around its thread
  pool instead of inside each thread; the BLAS thread count is process-wide,
  so a per-thread limit could be undone by another thread mid-call (#94).
- GLS embeds its in-memory noise-group labels in the dask graph in the
  smallest integer type (int8 for coherence groups): 66 MB on a full
  DISP-S1 frame instead of 530 MB, a 511 MB graph sent to the scheduler.
  `noise_group` keeps its type (#94).

## [0.5.0] - 2026-10-14

The first release on PyPI (`pip install disp-xr`), with the documentation
at <https://mgovorcin.github.io/disp-xr/>. Benchmarks and memory hardening
(plan task T37) are done: storage on S3, the core-operation suite on a
dedicated instance, and every core operation profiled on a full frame, with
recommendations for full-frame runs in `docs/performance.md`. The profile
found and fixed two memory problems in the median re-reference and made
per-pixel fits twice as fast. No value changes, except a median of eager
(NumPy) data by at most one float32 ulp; see Fixed.

### Added

- Publishing: `publish.yml` builds and publishes to PyPI on a GitHub release
  (trusted publishing); `bench.yml` runs the benchmark suite nightly; the
  test workflow writes a coverage badge; the documentation site
  (`mkdocs.public.yml`) is published on GitHub Pages.
- `benchmarks/profile_frame.py` results for every core operation on a full
  frame, with recommendations for full-frame runs (`docs/performance.md`).

### Changed

- Zarr writers compress integer layers (masks, connected components, SHP
  counts) in one-epoch chunks with Blosc (zstd, bit shuffle), as float
  layers, which stores them 7-46% smaller than plain zstd on DISP-S1
  granules; in chunks that span time they keep plain zstd. Lossless: no
  value changes. Only boolean layers always keep plain zstd.
- Per-pixel work (`fit_trajectory`, `fit_velocity`) on a cube opened one
  epoch per chunk merges time within each input block (halved to fit the
  chunk-size target) with dask's in-memory rechunk, instead of reshuffling
  to the `"timeseries"` preset: OLS on 32 full-frame epochs took 366 s
  instead of 811 s, with the same values.

### Fixed

- `rereference(ds, "median")` (and `"high_coherence"`, which takes the
  same median) built a pandas index of every pixel: 10 GB and 3 minutes in
  the calling process on a full frame before any data was read, and dask
  workers over 8 GB that were restarted. The median is now taken over `y`
  and `x` directly; values are unchanged. Found by the T37.3 full-frame
  profile.
- The same medians still ran 8 GB dask workers out of memory on a full
  frame: `np.nanmedian` peaked at about 11 times a map's bytes (3 GB for
  one epoch of 66 million pixels). A median kernel that copies the kept
  pixels once and partitions them in place peaks at the map itself, and on
  a chunked cube each epoch is merged into one chunk, re-referenced there
  and split back to the input chunks. Same values as `np.nanmedian` (lazy
  input already used it; eager input moves by at most one float32 ulp,
  about 1e-10 m, from xarray's float64 average of the two middle values).

- `build_virtual_frame` and `open_virtual` failed on granules in S3 with
  icechunk 2.3 (`'S3Credentials.Static' object is not an instance of
  'Credentials'`): the per-container credentials are now wrapped with
  `icechunk.containers_credentials`. Local virtual frames were not affected.
  Found by the T37.3b storage benchmark.

- Remote HTTPS reads sent the Earthdata Login as aiohttp's `auth=` client
  argument, which aiohttp 3.14 no longer accepts; they now send a Basic
  `Authorization` header, as opera-utils does since `4125484` (ported with
  the rest of that release check: an ASF credential endpoint for NISAR, and
  affine transforms applied with `@` instead of the deprecated `*`).

## [0.4.0] - 2026-10-12

The core API is frozen from this release (`docs/api_policy.md`): the API
review of 2026-10-11 settled its seven open questions, and renamed or
removed names now follow the deprecation process. Also new: a read-only REST
service over stores (`disp_xr serve`, provisional), and the quadtree
benchmark (T28.5) that completes milestone M2. Two fixes **change values**:
the NaN-crossover offset under `nan_policy="omit"`, and the correction
default for DISP-NISAR; both are marked below.

### Added

- `dxr.search_granules(...)`: the CMR search (`disp_xr.search.search`) at the
  top level, imported on first use since it needs the aws extra (API review
  question 4).

- `disp_xr serve STORE ...` and `disp_xr.serve.make_app`: a read-only REST
  service over stores (an xpublish plugin, `serve` extra). Under
  `/datasets/{id}/disp/` it serves:
  - `timeseries`: displacement at a point, the median over a buffer, with
    the quality layers and the reference date;
  - `velocity`: the stored velocity and its sigma;
  - `cells`: grid or quadtree cells of a bounding box as GeoJSON, computed
    on request up to 4 M pixels;
  - `gnss`: the stored station residuals;
  - `provenance`: the operation history, input granules and versions;
  - map tiles through xpublish-tiles.

  Every response carries the CRS and the units, and the response schemas are
  on the OpenAPI page. Nothing heavy runs on request: velocity and GNSS
  residuals are served only when the store holds them. A point series on a
  time-series-chunked store answers in about 20 ms, 0.2 s on a process's
  first request (plan task T40, PRD C7).
- `disp_xr serve` serves virtual frames (`disp_xr virtual`) as well as Zarr
  stores and Icechunk repositories, chaining them lazily on open.
- `Comparison.to_dataset` and `Comparison.to_zarr`: the GNSS station
  residuals and summary as a `station` Dataset, written as a `gnss` group
  next to a cube, where `disp_xr serve` finds it.

### Changed

The API review of 2026-10-11 (`docs/api_review.md`) settled seven
questions; the core API is frozen from this release (`docs/api_policy.md`).

- `dxr.chain` and `.disp.chain()` are the names of chaining; the history
  records the operation as `chain` (question 1).
- `correct(ds)` subtracts what the product has not applied
  (`which="product"`), as the command line does: unchanged for DISP-S1,
  the solid-earth tide only for DISP-NISAR, where it used to raise. A single
  correction can be passed as a string (question 2).
- Every writer takes `overwrite: bool = False` and refuses an existing
  output unless it is set: `to_zarr`, `to_geozarr`, `to_pyramid`, and
  `to_netcdf` and `to_geotiff`, which used to overwrite silently; a
  per-epoch `to_geotiff` checks every file before writing any
  (question 3).
- `.disp.mask()` refuses chained data, as `.disp.correct()` does: the order
  is mask, then chain. `dxr.mask` still masks chained data (question 7).

### Deprecated

Each warns with a `DeprecationWarning` and is removed in 1.0:

- `stack_disp` and `.disp.stack()`: use `chain` (question 1).
- `mode=` on `to_zarr`, `to_geozarr` and `to_pyramid`: use `overwrite`
  (question 3).
- `rechunk` and `.disp.rechunk()` without a layout (still `"timeseries"`
  for now) (question 6).

### Fixed

- `nan_policy="omit"`: a NaN at a crossover set the offset of later
  ministacks to zero, discarding what earlier ministacks had accumulated.
  Later epochs now carry the previous offset (no motion over the gap).
  **Changes chained values** for pixels with a NaN at a crossover after
  the first (question 5).
- `open_virtual` returned `time` and `reference_time` with the sub-second
  parts of the granules' own time variables (0.44 s on the tutorial
  granules), while `open_disp` keeps whole seconds as in granule names, so
  the same frame read both ways did not align on time. Both now give whole
  seconds.


## [0.3.0] - 2026-10-10

Science features (milestone M2), released with the core API of milestone M1.
There is no 0.2.0: the M1 API review with Cal/Val users has not taken place,
so the core API is **not frozen yet**. Renames that come out of that review
will land in a later 0.x release with deprecation shims (see
`docs/api_policy.md`).

This release passes the M2 gate, "GNSS tie validated"
(`docs/studies/gnss_validation.md`). On three DISP-S1 frames, disp-xr's GNSS
comparison matches the geepers workflow to rounding once both are
double-differenced to a common GNSS station. The GNSS tie improves the
leave-one-station-out score on every frame: the median after the tie is about
1 mm/yr. Several fixes from that validation change values; they are marked
**changes values** or **changes results** below.

### Added

- `cross_validate_tie` reports `median_before` and `median_after` in
  `attrs`, the median of the per-station leave-one-out scores. The RMSE is
  driven by single stations (local subsidence, short records). On the T29
  frames the median improves on every frame, while the RMSE does not.

- `gnss.drop_relocations`, applied by `gnss.load(max_step_m=10.0)`: a 3-D
  step above 10 m between consecutive solutions marks a monument moved under
  the same station id, not ground motion (near-field coseismic steps reach
  about 5 m). The record is split there and only the longest segment is
  kept. The new `relocated` coordinate flags
  such stations. Found on GINN (UNR, Canberra): a 1 km jump between 2019
  and 2020 that reached `compare` as a 7e5 mm/yr velocity.

- `downsample(spread=...)` and `downsample_hex(spread=...)`: the spatial
  variation of each layer within a cell, weighted like the cell value:
  `<layer>_std`, `<layer>_rmse` (about the cell mean or median) and
  `<layer>_mad` (weighted median absolute deviation, robust to outlier
  pixels).

- `disp_xr.batch`: build a frame cube with independent region jobs aligned
  to shards (`init_store`, `plan_jobs`, `RegionJob` as JSON for AWS Batch
  array jobs, `run_region`, a manifest and `failed_jobs` to resubmit).

- `.disp` accessor on Datasets and DataArrays, with an operation history
  recorded in every result; `to_units`; `validate_disp`.
- Quality: `mask` and `valid_mask` (`recommended`, `strict` or per criterion),
  `quality_summary`.
- `rereference` by point, area, scene median, border, high-coherence pixels
  or a deterministic stable pixel (`auto`).
- Static layers: `open_static` (DISP-S1-STATIC, CSLC-STATIC), LOS helpers,
  `enu_to_los`.
- Corrections: `correct` (ionosphere, solid-earth tide, external layers) and
  `remove_plate_motion` (ITRF2014 plate motion model).
- Export: `to_zarr` (Zarr v3, sharded, zstd), `to_netcdf`, `to_geotiff`
  (Cloud Optimized GeoTIFF), `to_mintpy`, all with provenance; `to_icechunk`,
  `open_icechunk`, and virtual frames (`build_virtual_frame`, `open_virtual`,
  `validate_virtual`) with the `cloud` extra.
- `disp_xr` command line: `info`, `stack`, `export`, `geometry`, `search`,
  `virtual`.
- Quick-look plots: `plot_map`, `plot_point` (`plot` extra).
- `rechunk` and a `native` chunk preset; `disp_xr.tutorial.make_disp_stack`
  for synthetic granules.
- Documentation site (mkdocs) with a gallery of executed examples.
- `fit_trajectory` with `Trajectory` terms (polynomial, seasonal, steps,
  postseismic log/exp) and `predict_trajectory`: velocity, amplitudes and
  their white-noise sigmas for every pixel.
- `fit_noise`: colored-noise trajectory fit for one series (WN, FNWN, PLWN,
  RWFNWN by restricted maximum likelihood, or Whittle), ported from geepers;
  returns realistic velocity sigmas, kappa, noise amplitudes, AIC and BIC.
- `fit_velocity(ds, method="ols" | "whittle" | "midas")` for every pixel:
  OLS, Whittle colored-noise sigmas (reliable from about 200 epochs), or the
  robust MIDAS estimator.
- `fit_velocity(method="gls")`: exact colored-noise GLS for every pixel, with
  the noise shape estimated per group of pixels (coherence bins or a label
  map) by exact maximum likelihood and the amplitude per pixel;
  `noise="auto"` picks the model per group by BIC.
- `fit_velocity` and `fit_trajectory` refuse data marked denoised unless
  `allow_denoised=True`.
- `quality_weights`: per-epoch and static pixel weights from phase
  similarity, temporal coherence and inversion residuals (cycle jumps in
  2 pi down-weight, never exclude); `residual_cycle_histogram`,
  `network_degree`.
- `downsample` (weighted mean or median to a regular coarse grid, with cell
  sigma, effective count, valid fraction and quality; mode or any for masks)
  and `to_points`.
- `quadtree`: quality-weighted quadtree leaves (displacement, velocity or
  structure split metric), by threshold or by a target number of points
  (`n_points`).
- `residuals.compare` scores the OPERA DISP-S1 requirements by default:
  relative displacement 3 (1 + sqrt(L)) mm on the pairwise RMSE profile and
  relative velocity 2 mm/yr on station-pair velocity differences
  (`Requirement`, `DISP_S1_DISPLACEMENT`, `DISP_S1_VELOCITY`,
  `Comparison.velocity_pairs`).
- `disp_xr.tutorial.make_gnss_source` and `vertical_los`: synthetic GNSS
  stations that follow a DISP frame, through the geepers source interface.
- Gallery: comparing DISP with GNSS, and tying DISP to GNSS.
- Gallery: serving results as web map tiles with xpublish-tiles (docs
  environment only, `tiles` pixi feature).

### Changed

- `residuals.compare(min_epochs=10, min_span_years=2.0)`: a station's
  velocities count only with at least 10 epochs shared by DISP and GNSS,
  over at least 2 years. Below that, `insar_velocity`, `gps_velocity` and
  their sigmas are NaN and the new `velocity_usable` column is False. The
  station's displacement series still enters the pairs and the epoch RMSE.
  Without the gate, rates from 2 epochs (94 mm/yr on a DISP-S1 frame)
  entered the velocity residuals, the outlier flag and the GNSS tie.
  **This changes results** for short records. Pass `min_span_years=0` to
  compare short stacks.

- `quadtree` splits by the `"structure"` metric by default (was
  `"displacement"`), the best of the three in the T29 trade study
  (`docs/studies/split_metric.md`). Pass `metric="displacement"` to keep the
  old behavior; thresholds of the two metrics are in different units. The
  study recommends the regular grid of `downsample` as the default
  downsampling.

- `to_zarr` compresses float layers with Blosc (zstd, bit shuffle) instead of
  plain zstd: displacement stores 16% smaller and coherence maps 32% smaller
  at the same speed. Quality layers keep zstd in chunks that span time (it
  compresses them twice as well there), as do integer and boolean layers.
  Lossless; stores written before read as before.

- `residuals.compare` flags fewer stations: the reduced `chi2` now adds a
  DISP noise term (`disp_sigma`, estimated from all stations' residuals by
  default) to the GNSS sigma, which alone flagged almost every station on
  real frames (9 of 10 on F08882). `normalized_residual` is computed from the
  new `relative_residual`, the velocity residual less the datum offset (the
  median over stations, now `summary["datum_offset"]`), since DISP is
  relative to its reference and GNSS is absolute.

- Export and plotting check `max_load_bytes` from shape and dtype before
  loading, and raise `LoadTooLargeError` (a `ValueError`) naming the size,
  the limit and the remedy. New page: large frames and batch jobs.

- `open_disp` keeps the file layout by default (`chunks="native"`), and
  `stack_disp` keeps the input chunks, so a map or a point reads only what it
  needs. Per-pixel functions rechunk themselves.
- Plots and exports compute with at most 32 dask threads
  (`config["num_workers"]`).
- `stack_disp(start=)` accepts a plain date.
- `to_geotiff` accepts a Dataset and a `layer`, and tags the input granules,
  history and package versions.

### Deprecated

- `get_disp_info` and `combine_disp_product` (already warning) are no longer
  in `disp_xr.__all__`; they stay importable until T38.

### Fixed

- `residuals.compare` dropped every station without a GNSS solution on the
  DISP reference date (installed later, or a gap that day): `gnss.align`
  zeroes GNSS there, so the whole series was NaN. On the T29 frames this
  was 12–23 % of the stations with 10 or more GNSS epochs. `compare` now
  references both InSAR and GNSS per station to the first epoch they share
  (new `reference_epoch` column in `stations`). This leaves stations with
  GNSS on the reference date unchanged, and gives the others a double
  difference in time with no offset. `gnss.align` on its own references
  such a station to its first GNSS epoch (new `gnss_reference`
  coordinate). **This changes results:** stations are added to the
  velocities, pairs and epoch statistics.

- `gnss.align` and `residuals.compare` matched each DISP epoch to the GNSS
  solution with the nearest timestamp. Daily solutions are stamped at
  midnight, so every acquisition after 12:00 UTC took the next day's
  solution. Daily series are now treated as stamped at noon (new
  `gnss.centred`), so an epoch takes the solution of its own UTC day, for
  both the `nearest` and `linear` methods and for the GNSS sigma. **This
  changes values** on afternoon frames: on DISP-S1 F11116 (14:07 UTC) and
  F39362 (19:16 UTC) the GNSS at an epoch moves by 2–3 mm (median), and
  velocities by up to 0.4 mm/yr (95th percentile). Frames acquired near
  00:00 UTC are unchanged. Found in the T34 validation
  (`docs/studies/gnss_validation.md`).

- `fit_trajectory` and `fit_velocity` (OLS, Whittle) took hours to build their
  graph on a full frame: default weights were a NumPy array broadcast to the
  frame, which dask hashed whole (2 h on a 389-epoch DISP-S1 frame, now 0.1 s
  on 60 epochs). `downsample`, `downsample_hex` and `quadtree` embedded
  frame-sized x/y grids (about 500 MB each) in their graphs; they are now
  built lazily.

- `fit_velocity`, `fit_trajectory` and `downsample` outputs lacked the
  `grid_mapping` attribute on their map variables, so readers that look up
  the CRS per variable (GDAL, xpublish-tiles) missed it.

- `quality_weights` (and so `downsample` and `quadtree` with
  `weights="quality"`) loaded the whole inversion-residual stack into memory:
  `np.round` on a dask-backed DataArray falls back to `np.asarray`. It now
  stays lazy (53 GB for a 91-epoch DISP-S1 frame before).
- `open_disp` refused DISP-S1 frames that span the November 2025 production
  change (displacement stored as float64 instead of float32, every other
  layer alike). Granules that differ only in float precision are now read
  together with a `MixedPrecisionWarning`, cast to float32 and listed in
  `attrs["mixed_precision"]`; virtual stores still refuse them.
- Ministacks of DISP-S1 productions from November 2025 did not chain to
  earlier ones (`MissingCrossoverError`): their time is float seconds since
  2010 and decodes nanoseconds off. `open_disp` now reads times to the whole
  second, as granule names give them.

- The command line failed at start-up (logging formatter name).
- `fit_timeseries_block` fitted each chunk's epochs separately when time was
  split across chunks, and failed on `open_disp` output.
- Re-exporting a store split its `input_granules` list into characters.
- Trajectory steps and postseismic terms never fired: their onsets were
  compared in absolute years with time relative to the reference.
- `rereference("area")` read every chunk of the frame for the median of a
  small box; it now reads only the rows and columns around the area.
- `quadtree` cells on the frame edge (and cells larger than the frame) never
  split: `min_reliable` counted the children's pixels outside the frame. It
  is now a share of the pixels inside the frame.
- `fit_velocity`, `downsample`, `quadtree` and the other functions that align
  chunks failed on a stack read back from Zarr, whose per-epoch coordinate
  `reference_time` is one chunk while the data have one chunk per epoch.

## [0.1.0] - 2026-10-02

First tagged release: a tested, installable foundation for opening and chaining
OPERA DISP frames.

### Added

- `find_products`: one row per granule from a folder, a file list or a remote
  prefix; duplicates resolve to the highest version, then the latest
  production; unsupported versions and mixed frames are refused.
- `ProductSpec` registry for DISP-S1 and DISP-NISAR (DISP-NISAR provisional:
  identified from file metadata until an official granule name exists).
- `open_disp` and `open_disp_tree`: a lazy `(time, y, x)` dataset or DataTree
  with the CRS attached; integer layers keep their dtype; granules from
  mixed productions or other grids are refused.
- `stack_disp`: ministacks chained to one reference date, with offsets taken
  from the crossover epoch by date; `NaNPolicy` for NaN crossovers.
- Remote access over S3, HTTPS and other fsspec URLs, with Earthdata Login and
  ASF temporary credentials.
- `disp_xr.config` with `DISP_XR_*` environment overrides; chunk presets sized
  from a byte target.
- `search` takes an HTTP session and a CMR collection name.
- `disp_xr.timeseries` (from the `timeseries_fitting` branch), with JAX
  optional.
- pixi environments, a test suite on synthetic granules that copy the real
  layout, CI on Python 3.12 to 3.14.

### Fixed

- Product versions were compared as strings (1.10 lost to 1.9).
- `get_disp_info` crashed under pandas 3 when versions differed.
- With `start_date`, the chained stack's zero epoch had the wrong date, and its
  quality layers were filled with zeros.
- `search` dropped the frame filter when no product version was given.
- The `disp_xr` command-line entry point did not resolve.
- `pip install` installed no dependencies.

### Changed

- Modules moved: `quality_metrics` to `quality`, `io` to `export.raster`,
  `mintpy` to `export.mintpy`, `static_layers` to `geometry.static`,
  `download` to `search`, and `utils` helpers to `geometry` and `reference`.

### Deprecated

- The old module names above, `get_disp_info`, `combine_disp_product`,
  `rebase_disp`, `create_rebased_displacement` and `geometry.get_extent`. They
  still work with a `DeprecationWarning` and will be removed before 1.0.

### Removed

- The dependency on opera-utils. The functions disp-xr needs are ported with
  attribution (see `THIRD_PARTY_NOTICES.md`).
