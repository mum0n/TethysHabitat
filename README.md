# TethysHabitat.jl

Local truth of habitat characterization for a spatial domain.

TethysHabitat couples animal capture records -- position and date -- to
environmental predictors sampled from the Tethys ecosystem, fits a habitat
suitability model, and predicts suitability in space and time into a
catalogued lakehouse product.

```
Tethys        geospatial model, storage backends, CRS, geometry, sources
TethysPlots   static and interactive graphics, Makie extension
TethysBathy   bathymetry and coastline repository  ->  depth, slope, curvature
TethysBayes   Bayesian spatio-temporal inference   ->  posterior habitat models
TethysHabitat habitat characterization repository  <- this package
TethysBio, TethysPath, TethysDrift, ... consumers
```

## What it provides

- **Capture ingestion**: CSV capture tables with `lon`, `lat`, `time` (or
  `year`/`month`/`day`), `count`, `effort`, and `species`, validated rather
  than silently cleaned.
- **Covariate engineering**: depth, slope, and curvature from TethysBathy sea
  floor products; substrate hardness and grain size from class grids; time
  varying fields (temperature, degree days, variance, ...) as dynamic
  covariates; a single sampling path for capture points and prediction grids.
- **Model families**: binomial, Poisson, and negative-binomial GLMs (GLM.jl,
  dispersion profiled for the negative binomial), a regression forest,
  distance-weighted k-nearest neighbours, Bayesian binomial and
  negative-binomial models sampled with NUTS through TethysBayes, and
  user-supplied fit/predict closures.
- **Prediction**: suitability maps or spatio-temporal cubes over a
  `HabitatDomain`, packaged as Tethys datasets.
- **Evaluation**: AUC, Brier score, log loss, true skill statistic, confusion
  counts, count-model RMSE/MAE, spatially blocked cross-validation, and
  partial dependence.
- **Repository**: `lakehouse/TethysHabitat` with a catalog, tiers, SHA-256
  checksums, and lineage -- the same `BathyRepository` machinery TethysBathy
  uses, rooted in the habitat store.
- **Plotting**: TethysPlots gains `plot_habitat_suitability` and
  `plot_partial_effect`; this package adds product, repository, and model
  methods to them.

## Installation

```julia
using Pkg
Pkg.develop(path = "Tethys")
Pkg.develop(path = "TethysPlots")
Pkg.develop(path = "TethysBathy")
Pkg.develop(path = "TethysBayes")
Pkg.develop(path = "TethysHabitat")
```

## Quick start

```julia
using Tethys, TethysBathy, TethysHabitat, DataFrames

# 1. Sea-floor covariates from a bathymetry product.
bathy = resolve_bathymetry(region = (-64.0, -62.0, 43.0, 45.0))
stack = terrain_covariates(bathy)

# 2. Captures: one row per capture event.
captures = read_captures("data/captures.csv")

# 3. Fit and predict.
config = HabitatConfig(
    domain = HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0),
                           resolution_deg = 0.05,
                           time_range = (DateTime(2020, 1, 1),
                                         DateTime(2020, 12, 31)),
                           time_step = Day(30)),
    covariates = [:depth, :slope, :curvature],
    model = HabitatModelSpec(kind = :glm, family = :binomial),
    key = :snowcrab_habitat,
    cv_folds = 5,
)
result = assimilate_habitat(habitat_repository();
                            captures = captures,
                            covariates = stack,
                            config = config)

# 4. Inspect and plot.
result.metrics
plot_habitat_suitability(result.product)
plot_partial_effect(result.model, result.design.X, 2,
                    range(0, 400; length = 25))
```

## Data conventions

- Positions are degrees East/North; regions are
  `(lon_min, lon_max, lat_min, lat_max)`, shared with TethysBathy.
- Elevation is metres positive up; **depth** is `max(0, -elevation)`,
  positive down.
- Slope is degrees from horizontal, computed with latitude-corrected metric
  spacing. Curvature is the Laplacian of elevation in m⁻¹: positive in
  depressions, negative on peaks.
- Substrate classes map to hardness in `[0, 1]` and grain size in millimetres
  through `SUBSTRATE_CLASSES`.
- Capture tables are validated to `lon, lat, time, count, effort, species`.
  A record is a presence when `count > presence_threshold`.

## Covariates

| Group | Name | Units | Source |
| :--- | :--- | :--- | :--- |
| terrain | `:depth` | m | TethysBathy elevation |
| terrain | `:slope` | degrees | gradient with metric spacing |
| terrain | `:curvature` | 1/m | Laplacian of elevation |
| substrate | `:hardness` | relative | `SUBSTRATE_CLASSES` |
| substrate | `:grain_size` | mm | `SUBSTRATE_CLASSES` |
| dynamic | user named | user declared | `DynamicCovariate` (temperature, degree days, variance, ...) |

A predictor that is requested but absent raises with the available names; a
covariate that is `NaN` at a capture raises with the row index. Species
composition can be supplied as a dynamic covariate once TethysComposition
exists, or as a user column now.

## Models

| `HabitatModelSpec.kind` | Method |
| :--- | :--- |
| `:glm` | binomial / Poisson / negative-binomial GLM with optional effort offset |
| `:forest` | bootstrap-aggregated regression forest |
| `:knn` | distance-weighted k-nearest neighbours |
| `:bayes` | NUTS posterior via TethysBayes (Turing) |
| `:areal_bayes` | aggregated areal-temporal BYM2 + RW1 + interaction via TethysBayes |
| `:user` | caller-supplied `user_fit` and `user_predict` closures |

All families share `predict_suitability`, `model_coefficients`, and
`model_summary`.

Areal-temporal models aggregate captures into spatial units and time bins
with `build_areal_temporal` (Tethys `assign_spatiotemporal_units`), sample a
hierarchical Bayesian model with `fit_areal_temporal`, summarize the unit-time
lattice with `predict_areal_temporal`, and can be run end to end with
`assimilate_areal_habitat` or `config.model.kind = :areal_bayes`.

## HSI series

The Habitat Suitability Index is the probability metric of the ocean bottom.
TethysHabitat is its canonical owner:

- `HSISeries` holds a `(unit, step, draw)` array with unit identifiers and
  calendar steps; `hsi_mean`/`hsi_sd` summarize the draws.
- `store_hsi!` / `load_hsi` persist and retrieve it in the habitat
  repository; `hsi_repository_product` reports whether one is stored.
- `read_hsi_bundle` parses legacy Zarr, Arrow, and Tethys dataset bundles;
  `convert_hsi_bundle!` migrates one into the repository.
- `convert_hsi_rds!` converts an RDS bundle through Rscript, resolved from the
  `RSCRIPT` environment variable or `PATH`.
- `habitat_suitability(temperature, depth; ...)` is the shared benthic HSI
  kernel, `HSI = S_T(T) S_z(z)`, with the two legacy parameterizations of
  TethysBio and TethysPath expressed as keyword settings.

Consumers resolve the series through TethysBio (`hsi_repository_path`), which
prefers the repository over run-local `hsi.zarr` and treats `hsi.jld2` as a
legacy last resort. Migrating the existing GeoMotion series:

```julia
using TethysHabitat
repo = habitat_repository()
convert_hsi_bundle!(repo, "../lakehouse/GeoMotion/hsi.zarr")

# RDS origin (one-time):
convert_hsi_rds!(repo, "hsi.rds"; rscript = "C:/Program Files/R/R-4.6.2/bin/Rscript.exe")
```

## Repository layout

```
lakehouse/TethysHabitat/
├── catalog.toml     product registry (key, model, bounds, tier, checksum, lineage)
├── raw/             source capture tables and covariate extracts
├── processed/       design matrices and fitted-model records
└── derived/         spatio-temporal suitability products
```

Configured in `default_storage.toml`:

```toml
[storage]
store_root = "../lakehouse/TethysHabitat"
verify_checksum = true
```

## Testing

```julia
julia --project=TethysHabitat -e 'using Pkg; Pkg.test()'
```

The suite is offline and synthetic: capture tables, covariate stacks, every
model family (including a short NUTS run), prediction, evaluation, the
assimilation pipeline, and plot smoke tests.

## Documentation

- `TethysHabitat.md` -- architecture, statistical formulations, and API,
  built with pandoc through the `Makefile`.
