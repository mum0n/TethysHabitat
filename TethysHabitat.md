---
title: "TethysHabitat.jl: A Local Habitat Characterization Repository for the Tethys Ecosystem"
subtitle: "Capture-based suitability models in space and time"
author:
  - name: Jae S. Choi
    affiliation: Bedford Institute of Oceanography, Fisheries and Oceans Canada, Dartmouth, Nova Scotia, Canada
    email: choi.jae.seok@gmail.com
    orcid: 0000-0003-3632-5723
date: "December 2026"
abstract: |
  Habitat characterization asks where and when a species can persist, from
  observations of where it was captured. The observations are sparse and
  uneven, the predictors come from different repositories and scales, and the
  model families range from generalized linear models to Bayesian
  spatio-temporal processes. TethysHabitat.jl consolidates this workflow for
  the Tethys ecosystem. It ingests validated capture tables of position,
  date, count, and effort; derives terrain predictors (depth, slope,
  curvature) from TethysBathy sea-floor products, substrate hardness and grain
  size from class grids, and accepts time-varying covariates such as
  temperature, degree days, and temperature variance. A common sampling path
  builds design matrices at capture points and on prediction grids. Models
  are binomial, Poisson, or negative-binomial GLMs with profiled dispersion, a
  regression forest, k-nearest neighbours, Bayesian models sampled with NUTS
  through TethysBayes, or user-supplied closures, all sharing one prediction
  interface. Suitability is predicted over a spatial domain and date range,
  evaluated with AUC, Brier score, log loss, true skill statistic, and
  spatially blocked cross-validation, and stored in a catalogued lakehouse
  repository with provenance and checksums. Plotting is provided by the
  TethysPlots layer of Tethys.jl. This paper documents the architecture, the statistical
  formulations, and the public API.
keyword: |
  Keywords: Habitat suitability, Species distribution, Bayesian inference,
  Spatial cross-validation, Bathymetry, Substrate, Data lakehouse, Julia
bibliography: references.bib
citeproc: true
documentclass: article
papersize: letterpaper
fontsize: 11pt
geometry: margin=2.5cm
colorlinks: true
linkcolor: NavyBlue
urlcolor: RoyalBlue
---

# Introduction

A habitat model is a statement about a conditional distribution: given a
position $\mathbf{s}$, a time $t$, and an environment $\mathbf{x}(\mathbf{s}, t)$,
what is the probability or rate of occurrence of a species? The data that
answer it are captures -- presence, count, and effort at unevenly sampled
positions and dates -- and the environment is assembled from several
repositories with different conventions. Doing this once is a script; doing it
consistently across projects is infrastructure.

TethysHabitat.jl is the habitat layer of the Tethys ecosystem. Tethys.jl
[@Choi2026Tethys] supplies the geospatial data model, storage backends
[@ZarrSpec; @ApacheParquet; @ApacheArrow], coordinate reference systems
[@CoordRefSystems], spatial partitioning, the sea floor and shoreline
repository (its TethysBathy layer, with explicit source coverage and
native-resolution soundings), and graphics (its TethysPlots layer
[@Choi2026TethysPlots]). TethysBayes.jl supplies Bayesian inference through
Turing.jl [@Turing] and DynamicPPL.

The package follows the conventions of its siblings: a catalogued lakehouse
repository, explicit failure instead of silent substitution, declared
covariates with units, and validation before fitting.

# Architecture

```
TethysHabitat/
|-- Project.toml
|-- default_storage.toml          # store_root and checksum policy
|-- src/
|   |-- TethysHabitat.jl         # module, includes, exports
|   |-- core/
|   |   `-- types.jl           # captures, domain, covariates, model spec, config
|   |-- storage/
|   |   |-- lakehouse.jl       # habitat store root
|   |   `-- repository.jl      # HabitatRepository alias and helpers
|   |-- covariates/
|   |   |-- terrain.jl         # depth, slope, curvature from TethysBathy
|   |   |-- substrate.jl       # hardness and grain size
|   |   `-- sampling.jl        # point sampling and design matrices
|   |-- models/
|   |   |-- base.jl            # AbstractHabitatModel interface
|   |   |-- glm.jl             # binomial / Poisson / negative binomial
|   |   |-- ml.jl              # k-NN and regression forest
|   |   |-- bayes.jl           # Turing models through TethysBayes
|   |   |-- areal_temporal.jl  # aggregated BYM2 + RW1 lattice models
|   |   `-- registry.jl        # spec dispatch
|   |-- prediction/
|   |   |-- grid.jl            # spatio-temporal prediction products
|   |   `-- evaluate.jl        # metrics, cross-validation, partial dependence
|   |-- assimilation/pipeline.jl
|   `-- plotting.jl
|-- scripts/
|-- test/runtests.jl
`-- TethysHabitat.md
```

The dependency direction is
`TethysHabitat -> TethysBayes -> Tethys`, with the TethysBathy and TethysPlots
layers of Tethys used directly. Storage, regridding, coordinate handling, and
spatial blocking are Tethys functions; the repository is Tethys's
catalog-backed store rooted in the habitat lakehouse directory.

# Data model and conventions

## Captures

A capture record is $(\lambda, \varphi, t, c, e, \text{taxon})$: longitude,
latitude, date, count $c \in \mathbb{N}_0$, effort $e > 0$, and an optional
species label. A table is validated to the columns `lon`, `lat`, `time`,
`count`, `effort`, `species`; a date may be given as `time` or as
`year`/`month`/`day`, and textual dates are parsed as ISO-8601. Non-finite
positions, negative counts, and non-positive effort are errors that name the
row, not rows to drop.

For presence/absence models the response is

$$
y_i = \mathbb{1}\left[c_i > c_{\text{threshold}}\right],
$$

with $c_{\text{threshold}}$ the configured presence threshold. For abundance
models $y_i = c_i$ and effort enters as an offset.

## Domain

A `HabitatDomain` is a region $R = (\lambda_{\min}, \lambda_{\max},
\varphi_{\min}, \varphi_{\max})$, a grid spacing $\Delta$, and an optional date
range $[t_0, t_1]$ with step $\Delta t$. The prediction axes are regular
(shared with TethysBathy's `region_axes`), and the dates are
$t_k = t_0 + k \Delta t$.

## Covariates

A covariate is static, $x(\lambda, \varphi)$, or dynamic,
$x(\lambda, \varphi, t)$. Both carry a name, units, ascending axes, and a
`(lon, lat[, time])` field. A `CovariateStack` holds the static and dynamic
groups. Requesting a name that is not present raises with the available names;
a value that is `NaN` at a capture raises with the row index.

# Covariate engineering

## Terrain from the sea floor

From an elevation field $z(\lambda, \varphi)$ in metres (positive up), with
metric spacings

$$
\Delta x_j = 111\,320 \cos\varphi_j \, \Delta\lambda,
\qquad \Delta y = 110\,570 \, \Delta\varphi,
$$

the depth, slope, and curvature are

$$
h = \max(0, -z), \qquad
\beta = \arctan\!\sqrt{\left(\frac{\partial z}{\partial x}\right)^2
+ \left(\frac{\partial z}{\partial y}\right)^2},
\qquad
\kappa = \nabla^2 z.
$$

Gradients use central differences with one-sided edges; $\kappa$ is the
discrete Laplacian in $\mathrm{m}^{-1}$, positive in depressions and negative
on peaks. The elevation comes from a TethysBathy product, so the sea floor is
the same one the hydrodynamic models see.

## Substrate

Substrate classes map to a relative hardness $H \in [0, 1]$ and a
characteristic grain diameter $d$ in millimetres through a declared table,
with the Krumbein scale
$\phi = -\log_2 d$. Unknown classes raise with the declared list. These
predictors are optional: a request for one that is not implemented raises
rather than returning zeros.

## Sampling and design matrices

Static covariates are sampled bilinearly with flat extrapolation; dynamic
ones bilinearly in space and either nearest or linear in time. For capture
$i$ with predictors $\mathbf{x}_i \in \mathbb{R}^p$, the design matrix is
$\mathbf{X} = [\mathbf{1}, \mathbf{x}_1, \dots]$ (intercept first). Prediction
grids are filled column-major over $(\lambda, \varphi)$ so a prediction vector
reshapes directly to the grid.

# Statistical models

Let $\eta_i = \mathbf{x}_i^\top \boldsymbol{\beta}$ be the linear predictor.

## Generalized linear models

Binomial (logit link):

$$
y_i \sim \mathrm{Bernoulli}(\mu_i), \qquad
\mu_i = \frac{1}{1 + e^{-\eta_i}}.
$$

Poisson (log link) with effort offset $o_i = \log e_i$:

$$
y_i \sim \mathrm{Poisson}(\mu_i), \qquad
\mu_i = \exp(\eta_i + o_i).
$$

Negative binomial with shape $\theta$:

$$
y_i \sim \mathrm{NB}(\theta, p_i), \qquad
p_i = \frac{\theta}{\theta + \mu_i}, \qquad
\mu_i = \exp(\eta_i + o_i),
$$

so $\mathbb{E}[y_i] = \mu_i$ and
$\operatorname{Var}(y_i) = \mu_i + \mu_i^2/\theta$. When $\theta$ is not
given, it is profiled: a candidate grid (including the Pearson moment
estimate $\theta = 1/\hat\alpha$ with
$\hat\alpha = \max(10^{-3}, (\hat\phi - 1)/\text{dof})$) is fitted and the
maximizer of the log likelihood is kept. Coefficients are estimated by
iteratively reweighted least squares via GLM.jl [@GLM; @McCullagh1989]. The AIC is
$-2\ell + 2k$ with $k$ counting the dispersion parameter when estimated, and
the explained deviance is $1 - D/D_0$.

## Regression forest

Each tree is grown on a bootstrap sample. At a node with observation set
$S$, a random subset of $m \approx \sqrt{p}$ features is considered and the
split maximizing the sum-of-squares reduction

$$
\Delta(S, f, \tau) =
\mathrm{SSE}(S) - \mathrm{SSE}(S_L) - \mathrm{SSE}(S_R),
\qquad
\mathrm{SSE}(S) = \sum_{i \in S}(y_i - \bar y_S)^2,
$$

with $S_L = \{i \in S : x_{if} \le \tau\}$ and $S_R = S \setminus S_L$, is
chosen among up to ten candidate thresholds per feature. Growth stops at
`max_depth` or below `min_leaf` observations. Predictions average leaf values
across trees [@Breiman2001]. Feature importance accumulates the selected
gains and is normalized to one.

## k-nearest neighbours

Features are standardized, $x' = (x - \bar x)/s$, and

$$
\hat y(\mathbf{x}) =
\frac{\sum_{j \in N_k(\mathbf{x})} w_j y_j}
     {\sum_{j \in N_k(\mathbf{x})} w_j},
\qquad w_j = \frac{1}{\lVert \mathbf{x} - \mathbf{x}_j \rVert + \epsilon},
$$

where $N_k$ is the $k$ nearest training neighbours.

## Bayesian models

Through TethysBayes (Turing) [@Turing], the binomial model is

$$
\beta \sim \mathcal{N}(0, \sigma_p^2 I), \qquad
y_i \sim \mathrm{Bernoulli}\left((1 + e^{-\mathbf{x}_i^\top\beta})^{-1}\right),
$$

and the count model is the negative binomial with
$\mu_i = \exp(\mathbf{x}_i^\top\beta + o_i)$ and
$\phi \sim \mathrm{LogNormal}(0, 1)$. Posterior draws are obtained with NUTS
[@Hoffman2014]; suitability is the posterior mean of the inverse-link
prediction.

## Areal-temporal models

When captures are aggregated to areal units $s = 1,\dots,S$ and time bins
$t = 1,\dots,T$ -- the units produced by `Tethys.assign_spatiotemporal_units`
with adjacency $W$ -- the linear predictor is

$$
\eta_{st} = \mathbf{z}_{st}^\top \boldsymbol{\beta} + b_s + v_t
+ \sigma_\delta\,\delta_{st},
$$

with a BYM2-style spatial term

$$
b_s = \sqrt{\kappa}\left(\sqrt{\rho}\,u_s + \sqrt{1-\rho}\,\phi_s\right),
\qquad u \sim \mathrm{ICAR}(W),\quad \phi_s \sim \mathcal{N}(0,1),\quad
\rho \sim \mathrm{Beta}(2,2),
$$

where $\kappa$ is the BYM2 scaling factor of the graph; a random-walk temporal
term $v_t$ with precision $D_t - W_t$ (tridiagonal of the first differences);
and an iid interaction $\delta_{st} \sim \mathcal{N}(0,1)$ scaled by
$\sigma_\delta \sim \mathrm{LogNormal}(0,1)$. The likelihood is
$\mathrm{Binomial}(n_{st}, \operatorname{logit}^{-1}(\eta_{st}))$ for presence
counts or a Poisson/negative-binomial count with log effort,
$\lambda_{st} = \exp(\eta_{st} + \log e_{st})$. Covariates are standardized
before sampling and rescaled at prediction. Fitting uses NUTS through
TethysBayes [@Turing], and the unit-time summaries (posterior mean and
interval) are stored as a product in the habitat repository.

## Habitat Suitability Index series

The HSI is the probability metric of the ocean bottom that movement, drift,
and individual-based models consume. Its canonical representation is
`HSISeries`: values $h_{u,t,d} \in [0,1]$ over areal units $u$, time steps
$t$, and posterior draws $d$, with unit identifiers and calendar labels. The
posterior mean and standard deviation are

$$
\bar h_{ut} = \frac{1}{D}\sum_{d=1}^{D} h_{u,t,d},
\qquad
s_{ut} = \sqrt{\frac{1}{D-1}\sum_{d=1}^{D}(h_{u,t,d} - \bar h_{ut})^2}.
$$

Series are stored in the habitat repository as a Tethys dataset over
`:unit`, `:step`, and `:draw`, with step dates in seconds since 1970 and the
calendar years recorded. Legacy bundles (Zarr, Arrow, Tethys datasets) are
read by `read_hsi_bundle` and migrated with `convert_hsi_bundle!`; RDS
bundles are converted through Rscript by `convert_hsi_rds!`. Consumers such
as TethysBio and TethysPath resolve the series from the repository rather
than their own copies.

The benthic suitability kernel itself is shared:

$$
\mathrm{HSI}(T, z) = S_T(T)\,S_z(z),
\qquad
S_T = \frac{1}{1 + e^{k(T - T_{50})}}\,\omega_T(T),
\qquad
S_z = e^{-\frac{(z - z_{\mathrm{opt}})^2}{2\sigma_z^2}}\,\omega_z(z),
$$

where the taper functions $\omega_T, \omega_z$ are cosine windows to the
declared temperature and depth bounds. The TethysBio parameterization adds a
cold-side thermal taper and an open deep tail; the TethysPath one uses a
bounded depth window. Both are keyword settings of `habitat_suitability`, and
each project keeps a thin wrapper with its own defaults.

## User models

`HabitatModelSpec(kind = :user)` accepts `user_fit(X, y)` and
`user_predict(fitted, X)` closures, so a model from another package can join
the same evaluation and storage pipeline.

# Prediction

For each date $t_k$ and grid cell $(\lambda_i, \varphi_j)$ the covariate row is
assembled, the model is evaluated, and the result is stored as
$\hat y_{ijk}$. A static domain yields a matrix, a dated domain a cube, both
packaged as a Tethys dataset with `:lon`, `:lat` (and `:time`) dimensions. A
dynamic covariate without a date range is an error: there is no implicit
first slice.

# Evaluation

For binomial predictions $p_i$ and responses $y_i \in \{0, 1\}$:

- AUC: the Mann-Whitney probability that a positive outranks a negative,
  computed from averaged ranks so ties count one half.
- Brier score: $\frac{1}{n}\sum (p_i - y_i)^2$ [@Brier1950].
- Log loss: $-\frac{1}{n}\sum [y_i \log p_i + (1 - y_i)\log(1 - p_i)]$.
- True skill statistic: sensitivity + specificity - 1 [@Fielding1997].

For counts the reported metrics are RMSE, MAE, and bias.

Cross-validation assigns folds randomly or, when coordinates are given,
spatially through `Tethys.spatial_block_cv` so neighbouring observations are
not split across training and test [@Roberts2017]. Each fold is fitted
independently and scored; the mean skips non-finite metrics.

Partial dependence of predictor $f$ at value $v$ is

$$
\mathrm{PD}_f(v) = \frac{1}{n}\sum_{i=1}^{n}
\hat y(\mathbf{x}_i \text{ with } x_{if} = v),
$$

plotted through `TethysPlots.plot_partial_effect`.

# Repository and reproducibility

The habitat repository is `lakehouse/TethysHabitat`, configured in
`default_storage.toml`, and organized into raw, processed, and derived tiers.
It is the catalog-backed store of TethysBathy: each product carries a key,
source, bounds, tier, priority, lineage, and SHA-256 digest, and loading
recomputes the digest before trusting the payload. Each stored suitability
product records the model kind and family, the predictors, capture count,
training metrics, cross-validation summary, coefficient table, and creation
time as JSON attributes. The configuration, catalog entry, and attributes
together answer what was asked for, what was produced, and from what.

# Visualization

TethysPlots provides two habitat primitives:

- `plot_habitat_suitability(lon, lat, suitability)` and its `TethysDataset`
  method: a suitability heatmap with optional capture markers sized by count,
  coastline overlay, and time slicing.
- `plot_partial_effect(x, y)`: a partial-dependence curve with an optional
  uncertainty ribbon.

TethysHabitat adds methods for stored products, repository keys, and fitted
models, without a parallel plotting API.

# Validation

The offline suite covers capture validation and CSV ingestion; domain axes and
dates; terrain, substrate, static and dynamic sampling; design and prediction
matrices; binomial, Poisson, and negative-binomial GLMs; the forest and k-NN;
a short NUTS run through TethysBayes; all discrimination metrics; spatially
blocked cross-validation; static and time-cube prediction; habitat dataset
packaging; the end-to-end assimilation pipeline with product reload and
attribute records; and plot smoke tests.

# Discussion

TethysHabitat is a characterization layer, not an inference engine of its own:
the statistical work is GLM.jl, Turing through TethysBayes, or the caller's
closure, and the sea floor is TethysBathy's. Two limitations are worth
stating. Covariates are only as good as the products behind them -- a depth
layer at global-model resolution carries that resolution into every
coefficient. And presence-only data, which many capture archives are, need an
explicit observation model; the current binomial fits treat records as
presence/absence with known effort, and should not be read as an occupancy
model when absences were not sampled.

# References

::: {#refs}
:::
