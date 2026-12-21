"""
    TethysHabitat.jl

Local truth of habitat characterization for a spatial domain.

TethysHabitat couples animal capture records -- position and date -- to
environmental predictors sampled from the Tethys ecosystem's data products
(bathymetry-derived depth, slope, and curvature from the Tethys bathymetry
layer, substrate hardness and grain size, and time-varying fields such as
temperature), fits a habitat suitability model, and predicts suitability in
space and time into a catalogued lakehouse product.

# Design Principles
- **One repository**: models and predictions are registered in
  `lakehouse/TethysHabitat` with provenance, checksums, and metrics.
- **Declared covariates**: every predictor is named, with units, and an
  unavailable one is an error rather than a silent zero.
- **Model-agnostic**: binomial, Poisson, and negative-binomial GLMs, a
  regression forest, k-nearest neighbours, Bayesian models through
  TethysBayes, and user-supplied closures share one prediction interface.
"""
module TethysHabitat

using Base: @kwdef
using CSV
using DataFrames
using Dates
using Distributions
using GLM
using Interpolations
using JSON
using LinearAlgebra
using Random
using Statistics
using TOML

using Tethys
using Tethys: TethysBathy, TethysClimateData, TethysPlots
using TethysBayes

# ==============================================================================
# Core records
# ==============================================================================

include("core/types.jl")

# ==============================================================================
# Repository
# ==============================================================================

include("storage/lakehouse.jl")
include("storage/repository.jl")

# ==============================================================================
# Covariates
# ==============================================================================

include("covariates/terrain.jl")
include("covariates/substrate.jl")
include("covariates/sampling.jl")

# ==============================================================================
# Models
# ==============================================================================

include("models/base.jl")
include("models/glm.jl")
include("models/ml.jl")
include("models/bayes.jl")
include("models/areal_temporal.jl")
include("models/registry.jl")

# ==============================================================================
# Prediction and evaluation
# ==============================================================================

include("prediction/grid.jl")
include("prediction/evaluate.jl")

# ==============================================================================
# Habitat Suitability Index series
# ==============================================================================

include("hsi.jl")

# ==============================================================================
# Assimilation and plotting
# ==============================================================================

include("assimilation/pipeline.jl")
include("plotting.jl")

# ==============================================================================
# Public API
# ==============================================================================

export
    # Captures
    CaptureRecord, CAPTURE_COLUMNS, capture_table, validate_captures, read_captures,

    # Domain
    HabitatDomain, domain_axes, domain_times,

    # Covariates
    AbstractCovariate, StaticCovariate, DynamicCovariate, CovariateStack,
    covariate_names, has_covariate, add_covariate!,
    SubstrateClass, SUBSTRATE_CLASSES, substrate_characteristics,
    TERRAIN_COVARIATES, terrain_covariates,
    SUBSTRATE_COVARIATES, substrate_covariates,
    sample_covariate, sample_stack, design_matrix, prediction_matrix,

    # Model specifications
    HabitatModelSpec, HABITAT_MODEL_KINDS, HABITAT_FAMILIES, validate_model_spec,

    # Configuration
    HabitatConfig, validate_config,

    # Lakehouse and repository
    habitat_storage_config_path, habitat_storage_config, habitat_store_root,
    habitat_store_path, HabitatRepository, habitat_repository,
    describe_habitat_repository,

    # Model interface and implementations
    AbstractHabitatModel, predict_suitability, model_coefficients, model_summary,
    GLMHabitatModel, fit_glm, fit_statistics,
    KNNHabitatModel, fit_knn,
    RandomForestHabitatModel, fit_forest, TreeNode, RegressionTree,
    BayesHabitatModel, fit_bayes,
    UserHabitatModel, fit_habitat_model,
    ArealTemporalData, build_areal_temporal, ArealTemporalModel,
    fit_areal_temporal, predict_areal_temporal,

    # Prediction
    predict_habitat, habitat_dataset, epoch_seconds,

    # Evaluation
    auc, brier_score, log_loss, true_skill_statistic, confusion,
    evaluate_predictions, cv_folds, cross_validate, partial_dependence,

    # Assimilation
    assimilate_habitat, assimilate_areal_habitat,

    # HSI series
    HSISeries, hsi_series, hsi_mean, hsi_sd, n_units, n_steps, n_draws,
    hsi_dataset, store_hsi!, load_hsi, hsi_repository_product,
    read_hsi_bundle, convert_hsi_bundle!, convert_hsi_rds!,
    interpolate_hsi, monthly_hsi_matrix, habitat_suitability,

    # Plotting (methods on TethysPlots generics)
    plot_habitat_suitability, plot_partial_effect

end # module TethysHabitat
