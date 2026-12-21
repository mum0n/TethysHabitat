ENV["GKSwstype"] = "100"  # headless GR for plot smoke tests

using Test
using Dates
using DataFrames
using Distributions
using CSV
using Random
using Statistics

using Tethys
using Tethys: TethysBathy, TethysPlots
using Plots
using TethysHabitat

const TEST_LON = collect(-64.0:0.1:-62.0)
const TEST_LAT = collect(43.0:0.1:45.0)
const TEST_START = DateTime(2020, 1, 1)

function synthetic_stack()
    elevation = [-(50.0 + 20.0 * i + 10.0 * j)
                 for i in eachindex(TEST_LON), j in eachindex(TEST_LAT)]
    ds = elevation_dataset(elevation, TEST_LON, TEST_LAT)
    stack = terrain_covariates(ds)
    temperature = [10.0 + 0.1 * i - 0.05 * j
                   for i in eachindex(TEST_LON), j in eachindex(TEST_LAT)]
    add_covariate!(stack, StaticCovariate(:temperature, temperature,
                                          TEST_LON, TEST_LAT, "degC"))
    return stack
end

function synthetic_captures(stack::CovariateStack; n = 150, seed = 7)
    rng = MersenneTwister(seed)
    depth = stack.static[:depth]
    rows = NamedTuple[]
    for _ in 1:n
        i = rand(rng, 1:length(TEST_LON))
        j = rand(rng, 1:length(TEST_LAT))
        time = TEST_START + Day(rand(rng, 0:364))
        p = 1 / (1 + exp(-(-1.0 + 0.02 * (depth.values[i, j] - 150.0))))
        count = rand(rng, Binomial(5, p))
        push!(rows, (lon = TEST_LON[i], lat = TEST_LAT[j], time = time,
                     count = count, effort = 1.0 + rand(rng), species = "snowcrab"))
    end
    return DataFrame(rows)
end

@testset "TethysHabitat" begin

    @testset "Capture records" begin
        record = CaptureRecord(-63.0, 44.0, 2020, 6, 15; count = 3, effort = 2.0)
        @test record.time == DateTime(2020, 6, 15)
        @test record.count == 3
        @test_throws ArgumentError CaptureRecord(-63.0, 44.0, TEST_START; count = -1)
        @test_throws ArgumentError CaptureRecord(-63.0, 44.0, TEST_START; effort = 0.0)

        table = capture_table([record])
        @test names(table) == ["lon", "lat", "time", "count", "effort", "species"]

        calendar = DataFrame(lon = [-63.0], lat = [44.0], year = [2020],
                             month = [6], day = [15])
        normalized = validate_captures(calendar)
        @test normalized.time[1] == DateTime(2020, 6, 15)
        @test normalized.count[1] == 1
        @test normalized.effort[1] == 1.0

        textual = DataFrame(lon = [-63.0], lat = [44.0],
                            time = ["2020-06-15T00:00:00"])
        @test validate_captures(textual).time[1] == DateTime(2020, 6, 15)

        @test_throws ArgumentError validate_captures(DataFrame(time = [TEST_START]))
        @test_throws ArgumentError validate_captures(
            DataFrame(lon = [NaN], lat = [44.0], time = [TEST_START]))

        csv_path = joinpath(mktempdir(), "captures.csv")
        CSV.write(csv_path, DataFrame(lon = [-63.0, -62.5], lat = [44.0, 44.5],
                                      year = [2020, 2020], month = [1, 2],
                                      day = [1, 2], count = [0, 4]))
        read_back = read_captures(csv_path)
        @test nrow(read_back) == 2
        @test read_back.time[2] == DateTime(2020, 2, 2)
    end

    @testset "Domain" begin
        domain = HabitatDomain(
            region = (-64.0, -62.0, 43.0, 45.0), resolution_deg = 0.5,
            time_range = (TEST_START, TEST_START + Day(10)), time_step = Day(5))
        lon, lat = domain_axes(domain)
        @test lon == collect(-64.0:0.5:-62.0)
        @test lat == collect(43.0:0.5:45.0)
        @test domain_times(domain) ==
              [TEST_START, TEST_START + Day(5), TEST_START + Day(10)]
        @test isempty(domain_times(HabitatDomain(region = domain.region)))
        @test_throws ArgumentError domain_times(HabitatDomain(
            region = domain.region, time_range = (TEST_START, TEST_START - Day(1))))
    end

    @testset "Covariates" begin
        stack = synthetic_stack()
        @test covariate_names(stack) == [:curvature, :depth, :slope, :temperature]
        @test has_covariate(stack, :depth)
        @test !has_covariate(stack, :salinity)

        depth = stack.static[:depth]
        @test depth.units == "m"
        @test all(depth.values .>= 0)
        @test stack.static[:slope].units == "degrees"
        @test all(stack.static[:slope].values .>= 0)
        @test size(stack.static[:curvature].values) == (length(TEST_LON), length(TEST_LAT))

        @test_throws ArgumentError terrain_covariates(
            elevation_dataset(zeros(3, 3), [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]);
            names = (:colour,))
        rough = terrain_covariates(
            elevation_dataset(zeros(3, 3), [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]);
            names = (:roughness,))
        @test has_covariate(rough, :roughness)

        classes = fill(:sand, 5, 5)
        classes[1, 1] = :bedrock
        substrate = substrate_covariates(classes; lon = collect(1.0:5.0),
                                         lat = collect(1.0:5.0))
        @test substrate.static[:hardness].values[1, 1] == 1.0
        @test substrate.static[:hardness].values[2, 2] == 0.3
        @test substrate.static[:grain_size].units == "mm"
        @test_throws ArgumentError substrate_characteristics(:unobtainium)
        @test_throws ArgumentError substrate_covariates(
            classes; lon = collect(1.0:5.0), lat = collect(1.0:5.0),
            names = (:colour,))

        @test sample_covariate(depth, TEST_LON[3], TEST_LAT[4]) ≈ depth.values[3, 4]

        dynamic = DynamicCovariate(
            :temp_dyn,
            reshape([1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0], 2, 2, 2),
            [0.0, 1.0], [0.0, 1.0],
            [TEST_START, TEST_START + Day(100)], "degC")
        @test sample_covariate(dynamic, 0.0, 0.0, TEST_START) == 1.0
        @test sample_covariate(dynamic, 0.0, 0.0,
                               TEST_START + Day(50); method = :linear) ≈
              (1.0 + 2.0) / 2
        @test_throws ArgumentError sample_covariate(
            dynamic, 0.0, 0.0, TEST_START; method = :cubic)
    end

    @testset "Design matrices" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        design = design_matrix(captures, stack; covariates = [:depth, :temperature],
                               family = :binomial)
        @test size(design.X) == (nrow(captures), 3)
        @test design.names == [:depth, :temperature]
        @test all(v -> v == 0.0 || v == 1.0, design.y)
        @test design.X[:, 1] == ones(nrow(captures))

        no_intercept = design_matrix(captures, stack; covariates = [:depth],
                                     intercept = false)
        @test size(no_intercept.X, 2) == 1

        @test_throws ArgumentError design_matrix(captures, stack;
                                                 covariates = [:salinity])

        bad = CovariateStack(Dict(:bad => StaticCovariate(
            :bad, fill(NaN, 2, 2), [0.0, 1.0], [0.0, 1.0])),
            Dict{Symbol, DynamicCovariate}())
        bad_captures = DataFrame(lon = [0.0], lat = [0.0], time = [TEST_START],
                                 count = [1], effort = [1.0], species = [""])
        @test_throws ArgumentError design_matrix(bad_captures, bad;
                                                 covariates = [:bad])

        counts = design_matrix(captures, stack; covariates = [:depth],
                               family = :poisson, offset = true)
        @test length(counts.offset) == nrow(captures)
        @test counts.offset ≈ log.(captures.effort)

        prediction = prediction_matrix(stack, TEST_LON, TEST_LAT, TEST_START,
                                       [:depth])
        @test size(prediction.X) == (length(TEST_LON) * length(TEST_LAT), 2)
        @test prediction.shape == (length(TEST_LON), length(TEST_LAT))
        @test prediction.X[1, 2] == stack.static[:depth].values[1, 1]
    end

    @testset "GLM models" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        design = design_matrix(captures, stack; covariates = [:depth],
                               family = :binomial)
        model = fit_glm(design.X, design.y; family = :binomial,
                        names = design.names)
        @test model isa GLMHabitatModel
        predictions = predict_suitability(model, design.X)
        @test all(0 .<= predictions .<= 1)
        @test model_coefficients(model).name == [:intercept, :depth]
        @test model_coefficients(model).estimate[2] > 0
        stats = fit_statistics(model)
        @test stats.n == nrow(captures)
        @test stats.explained_deviance > 0
        @test occursin("binomial", model_summary(model))

        count_design = design_matrix(captures, stack; covariates = [:depth],
                                     family = :poisson, offset = true)
        poisson = fit_glm(count_design.X, count_design.y; family = :poisson,
                          names = count_design.names, offset = count_design.offset)
        @test poisson.family === :poisson
        @test poisson.offset_used
        @test all(>=(0), predict_suitability(poisson, count_design.X,
                                             count_design.offset))
        @test_throws ArgumentError predict_suitability(poisson, count_design.X)

        negbin_rng = MersenneTwister(21)
        nb_mean = exp.(-1.0 .+ 0.004 .* design.X[:, 2])
        nb_counts = [Float64(rand(negbin_rng, NegativeBinomial(
            2.0, 2.0 / (2.0 + μ)))) for μ in nb_mean]
        negbin = fit_glm(design.X, nb_counts; family = :negative_binomial,
                         names = design.names, theta = 2.0)
        @test negbin.family === :negative_binomial
        @test negbin.theta == 2.0

        @test_throws ArgumentError fit_glm(
            design.X, fill(0.5, length(design.y)); family = :binomial)
    end

    @testset "Machine-learning models" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        design = design_matrix(captures, stack; covariates = [:depth, :slope],
                               intercept = false)
        rng = MersenneTwister(11)

        knn = fit_knn(design.X, design.y; k = 5, names = design.names)
        pk = predict_suitability(knn, design.X)
        @test length(pk) == nrow(captures)
        @test all(0 .<= pk .<= 1)
        @test_throws ArgumentError fit_knn(design.X, design.y; k = 0)

        forest = fit_forest(design.X, design.y; n_trees = 20, max_depth = 4,
                            min_leaf = 5, names = design.names, rng = rng)
        pf = predict_suitability(forest, design.X)
        @test length(pf) == nrow(captures)
        importances = model_coefficients(forest).importance
        @test length(importances) == 2
        @test sum(importances) ≈ 1.0
        @test occursin("forest", model_summary(forest))

        user = HabitatModelSpec(
            kind = :user,
            user_fit = (X, y) -> zeros(size(X, 2)),
            user_predict = (fitted, X) -> fill(0.25, size(X, 1)))
        user_model = fit_habitat_model(user, design.X, design.y; names = design.names)
        @test predict_suitability(user_model, design.X) == fill(0.25, nrow(captures))

        @test_throws ArgumentError validate_model_spec(HabitatModelSpec(kind = :user))
        @test_throws ArgumentError validate_model_spec(HabitatModelSpec(kind = :magic))
    end

    @testset "Bayesian model" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack; n = 90)
        design = design_matrix(captures, stack; covariates = [:depth])
        model = fit_bayes(
            design.X, design.y; names = design.names, draws = 60, chains = 1,
            warmup = 60, rng = MersenneTwister(3))
        @test model isa BayesHabitatModel
        @test model.n_samples == 60
        predictions = predict_suitability(model, design.X)
        @test all(0 .<= predictions .<= 1)
        coefficients = model_coefficients(model)
        @test coefficients.name == [:intercept, :depth]
        @test length(coefficients.mean) == 2
        @test occursin("Bayesian", model_summary(model))
    end

    @testset "Evaluation metrics" begin
        @test auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
        @test auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
        @test auc([0, 1], [0.5, 0.5]) == 0.5
        @test isnan(auc([1, 1], [0.2, 0.8]))
        @test brier_score([0, 1], [0.0, 1.0]) == 0.0
        @test log_loss([0, 1], [0.0, 1.0]) < 1e-6
        @test true_skill_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
        @test confusion([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]).tp == 2
        metrics = evaluate_predictions([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        @test metrics.auc == 1.0
        @test metrics.n == 4

        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        design = design_matrix(captures, stack; covariates = [:depth])
        cv = cross_validate(HabitatModelSpec(kind = :glm), design.X, design.y;
                            folds = 3,
                            coords = hcat(captures.lon, captures.lat),
                            names = design.names)
        @test length(cv.fold_metrics) >= 2
        @test haskey(cv.mean, :auc)
    end

    @testset "Spatio-temporal prediction" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        design = design_matrix(captures, stack; covariates = [:depth])
        model = fit_glm(design.X, design.y; names = design.names)

        static = predict_habitat(model, stack, HabitatDomain(
            region = (-64.0, -62.0, 43.0, 45.0), resolution_deg = 0.2))
        @test size(static.suitability) == (11, 11)
        @test isempty(static.times)

        cube = predict_habitat(model, stack, HabitatDomain(
            region = (-64.0, -62.0, 43.0, 45.0), resolution_deg = 0.2,
            time_range = (TEST_START, TEST_START + Day(60)), time_step = Day(30)))
        @test size(cube.suitability) == (11, 11, 3)
        @test length(cube.times) == 3

        dataset = habitat_dataset(cube)
        @test haskey(dataset.variables, "suitability")
        @test haskey(dataset.dims, :time)
        @test dataset.attrs["time_iso"] == join(string.(cube.times), ",")

        dynamic_stack = synthetic_stack()
        add_covariate!(dynamic_stack, DynamicCovariate(
            :temp_dyn, reshape(collect(1.0:50.0), 5, 5, 2),
            collect(range(-64.0, -62.0, length = 5)),
            collect(range(43.0, 45.0, length = 5)),
            [TEST_START, TEST_START + Day(30)],
            "degC"))
        dynamic_design = design_matrix(captures, dynamic_stack;
                                       covariates = [:temp_dyn])
        dynamic_model = fit_glm(dynamic_design.X, dynamic_design.y;
                                names = dynamic_design.names)
        @test_throws ArgumentError predict_habitat(
            dynamic_model, dynamic_stack,
            HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0), resolution_deg = 0.5);
            covariates = [:temp_dyn])
        with_time = predict_habitat(
            dynamic_model, dynamic_stack,
            HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0), resolution_deg = 0.5,
                          time_range = (TEST_START, TEST_START + Day(30)),
                          time_step = Day(30));
            covariates = [:temp_dyn])
        @test size(with_time.suitability) == (5, 5, 2)
    end

    @testset "Repository and assimilation pipeline" begin
        @test endswith(normpath(habitat_store_root()),
                       joinpath("lakehouse", "TethysHabitat"))
        @test habitat_store_path("raw") == joinpath(habitat_store_root(), "raw")

        repo = habitat_repository(root = mktempdir())
        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        config = HabitatConfig(
            domain = HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0),
                                   resolution_deg = 0.25),
            covariates = [:depth, :temperature],
            model = HabitatModelSpec(kind = :glm, family = :binomial),
            key = :test_habitat, cv_folds = 3,
        )
        result = assimilate_habitat(repo; captures = captures,
                                    covariates = stack, config = config,
                                    verbose = false)
        @test has_product(repo, :test_habitat)
        @test result.model isa GLMHabitatModel
        @test result.metrics.auc >= 0.5
        @test !isempty(result.prediction.suitability)

        loaded = load_product(repo, :test_habitat)
        @test haskey(loaded.data.variables, "suitability")
        @test haskey(loaded.data.attrs, "metrics")
        @test haskey(loaded.data.attrs, "coefficients")
        @test loaded.meta.tier === :derived

        # Captures from a CSV path take the same route.
        capture_path = joinpath(repo.root, "captures.csv")
        CSV.write(capture_path, captures)
        config2 = HabitatConfig(
            domain = HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0),
                                   resolution_deg = 0.5),
            covariates = [:depth],
            key = :test_habitat_csv, cv_folds = 0,
        )
        assimilate_habitat(repo; captures_path = capture_path,
                           covariates = stack, config = config2, verbose = false)
        @test has_product(repo, :test_habitat_csv)
    end

    @testset "Areal-temporal model" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack; n = 120)
        data = build_areal_temporal(
            captures, stack; covariates = [:depth], area_method = :hexagonal,
            target_units = 8, time_bin = Month(2))
        @test data.S >= 2
        @test data.T >= 2
        @test size(data.Z, 2) == 2
        @test nrow(data.cells) == length(data.s_idx)
        @test all(data.s_idx .<= data.S)
        @test all(data.t_idx .<= data.T)
        @test size(data.spatial_cov) == (data.S, data.S)
        @test size(data.temporal_cov) == (data.T, data.T)
        @test length(data.centroids) == data.S
        @test length(data.times) == data.T

        model = fit_areal_temporal(
            data; family = :poisson, draws = 40, chains = 1, warmup = 40,
            rng = MersenneTwister(4))
        @test model isa ArealTemporalModel
        @test size(model.β_draws, 2) == 2
        prediction = predict_areal_temporal(model)
        @test nrow(prediction) == data.S * data.T
        @test all(isfinite, prediction.mean)
        @test all(prediction.lower .<= prediction.mean .<= prediction.upper)

        repo = habitat_repository(root = mktempdir())
        config = HabitatConfig(
            domain = HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0),
                                   resolution_deg = 0.2),
            covariates = [:depth],
            model = HabitatModelSpec(kind = :areal_bayes, family = :poisson),
            key = :test_areal, area_method = :hexagonal, target_units = 6,
            time_bin = Month(3),
        )
        result = assimilate_areal_habitat(
            repo; captures = captures, covariates = stack, config = config,
            draws = 30, chains = 1, warmup = 30, rng = MersenneTwister(5),
            verbose = false)
        @test has_product(repo, :test_areal)
        @test result.product.meta.kind === :areal
        reloaded = load_product(repo, :test_areal)
        @test haskey(reloaded.data.variables, "suitability_mean")
    end

    @testset "HSI series" begin
        rng = MersenneTwister(1)
        values = rand(rng, 6, 4, 3)
        series = hsi_series(values, collect(101:106); years = 2000:2003)
        @test n_units(series) == 6
        @test n_steps(series) == 4
        @test n_draws(series) == 3
        @test hsi_mean(series) ≈ dropdims(mean(values, dims = 3), dims = 3)
        @test hsi_sd(series) ≈ dropdims(std(values, dims = 3), dims = 3)
        @test series.steps[2] == DateTime(2001, 1, 1)

        @test_throws ArgumentError hsi_series(fill(1.5, 3, 2), [1, 2, 3])
        @test hsi_series(fill(1.5, 3, 2), [1, 2, 3];
                         allow_out_of_range = true) isa HSISeries
        @test_throws ArgumentError hsi_series(rand(rng, 3, 2), [1, 2])

        repo = habitat_repository(root = mktempdir())
        @test hsi_repository_product(repo) === nothing
        store_hsi!(repo, series)
        @test has_product(repo, :hsi_series)
        @test hsi_repository_product(repo) !== nothing
        reloaded = load_hsi(repo)
        @test reloaded.values ≈ values
        @test reloaded.unit_ids == collect(101:106)
        @test reloaded.years == collect(2000:2003)

        legacy = Dict("sims" => values, "years" => collect(2000:2003),
                      "auids" => collect(101:106))
        legacy_path = joinpath(repo.root, "legacy_hsi.arrow")
        write_data(legacy_path, legacy; overwrite = true)
        convert_hsi_bundle!(repo, legacy_path; key = :converted_hsi)
        @test has_product(repo, :converted_hsi)
        @test load_hsi(repo; key = :converted_hsi).values ≈ values
    end

    @testset "Suitability kernel" begin
        # Reference implementations of the two legacy parameterizations,
        # copied from TethysBio and TethysPath before they were unified.
        function legacy_bio(T, z)
            t_min, t_half, t_max = -1.5, 5.0, 10.0
            z = abs(z)
            s_t = if T <= t_min - 2.0 || T >= t_max
                0.0
            elseif T < t_min
                0.5 * (1.0 + cos(π * (t_min - T) / 2.0))
            else
                raw = 1.0 / (1.0 + exp(T - t_half))
                T > t_half ?
                    raw * 0.5 * (1.0 + cos(π * (T - t_half) / (t_max - t_half))) :
                    raw
            end
            s_z = if z <= 20.0
                0.0
            else
                g = exp(-0.5 * ((z - 200.0) / 100.0)^2)
                taper = min(40.0, max(1.0, 200.0 - 20.0))
                g * (z < 20.0 + taper ?
                     0.5 * (1.0 - cos(π * (z - 20.0) / taper)) : 1.0)
            end
            return s_t * s_z
        end

        function legacy_path(T, z)
            t_half, t_max = 5.0, 10.0
            z = abs(z)
            s_t = if T >= t_max
                0.0
            else
                raw = 1.0 / (1.0 + exp(T - t_half))
                T > t_half ?
                    raw * 0.5 * (1.0 + cos(π * (T - t_half) / (t_max - t_half))) :
                    raw
            end
            s_z = if z <= 20.0 || z >= 400.0
                0.0
            else
                g = exp(-0.5 * ((z - 150.0) / 50.0)^2)
                w = z < 150.0 ?
                    0.5 * (1.0 - cos(π * (z - 20.0) / (150.0 - 20.0))) :
                    0.5 * (1.0 + cos(π * (z - 150.0) / (400.0 - 150.0)))
                g * w
            end
            return s_t * s_z
        end

        for T in (-3.0, -1.0, 0.0, 4.0, 5.0, 8.0, 10.0),
            z in (5.0, 30.0, 100.0, 200.0, 350.0, 450.0)
            @test habitat_suitability(T, z; temp_pref_min = -1.5) ≈
                  legacy_bio(T, z)
            @test habitat_suitability(T, z; depth_opt = 150.0,
                                      depth_sigma = 50.0, depth_max = 400.0) ≈
                  legacy_path(T, z)
        end
        @test habitat_suitability(4.0, -180.0) ≈ habitat_suitability(4.0, 180.0)
    end

    @testset "Plotting" begin
        stack = synthetic_stack()
        captures = synthetic_captures(stack)
        design = design_matrix(captures, stack; covariates = [:depth])
        model = fit_glm(design.X, design.y; names = design.names)
        prediction = predict_habitat(
            model, stack,
            HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0),
                          resolution_deg = 0.5))
        dataset = habitat_dataset(prediction)
        p = plot_habitat_suitability(dataset; captures = captures)
        @test p isa Plots.Plot

        grid = collect(range(minimum(design.X[:, 2]), maximum(design.X[:, 2]);
                             length = 7))
        pe = plot_partial_effect(model, design.X, 2, grid)
        @test pe isa Plots.Plot
        @test length(partial_dependence(model, design.X, 2, grid).y) == 7
    end

end
