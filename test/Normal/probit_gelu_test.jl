@testitem "expectation(::ClosedFormExpectation, ::Probit, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        a, b = randn(rng) * 2, randn(rng) * 2
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        central_limit_theorem_test(ClosedFormExpectation(), ClosedFormExpectations.Probit(a, b), Normal(μ, σ))
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, ::Probit, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        a, b = randn(rng) * 2, randn(rng) * 2
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        central_limit_theorem_test(ClosedFormExpectation(), ClosedFormExpectations.Probit(a, b), Normal(μ, σ), BayesBase.expectation_score)
    end
end

@testitem "expectation(::ClosedFormExpectation, ::GELU, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        central_limit_theorem_test(ClosedFormExpectation(), ClosedFormExpectations.GELU(), Normal(μ, σ))
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, ::GELU, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        central_limit_theorem_test(ClosedFormExpectation(), ClosedFormExpectations.GELU(), Normal(μ, σ), BayesBase.expectation_score)
    end
end

@testitem "expectation(::ClosedFormExpectation, ::Probit, ::MvNormal)" begin
    include("../MvNormal/mvnormal_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        n = rand(rng, 2:5)
        w, b = randn(rng, n), randn(rng)
        μ, Σ = randn(rng, n), generate_random_posdef_matrix(rng, n)
        central_limit_theorem_test(ClosedFormExpectation(), ClosedFormExpectations.Probit(w, b), MvNormal(μ, Σ))
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, ::Probit, ::MvNormalMeanCovariance)" begin
    include("../MvNormal/mvnormal_utils.jl")
    using LinearAlgebra

    function mv_score(q::MvNormalMeanCovariance, x)
        μ, Σ = mean(q), cov(q)
        Σ⁻¹ = inv(Σ)
        r = Σ⁻¹ * (x - μ)
        return ExponentialFamily.pack_parameters(MvNormalMeanCovariance, (r, 0.5 * (r * r' - Σ⁻¹)))
    end

    rng = StableRNG(42)
    for _ in 1:5
        n = rand(rng, 2:4)
        w, b = randn(rng, n), randn(rng)
        μ, Σ = randn(rng, n), generate_random_posdef_matrix(rng, n) + I
        q = MvNormalMeanCovariance(μ, Σ)
        f = ClosedFormExpectations.Probit(w, b)

        N = 10^6
        samples = eachcol(rand(StableRNG(123), q, N))
        scores = map(x -> mv_score(q, x) * f(x), samples)
        grad = BayesBase.expectation_gradient(ClosedFormExpectation(), f, q)
        for (g, m, s) in zip(grad, mean(scores), std(scores))
            @test sigma_rule(g, m, s, N)
        end
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, ::Probit, ::ExponentialFamilyDistribution{MvNormalMeanCovariance})" begin
    include("../MvNormal/mvnormal_utils.jl")

    ef_score(q, x) = ExponentialFamily.pack_parameters(MvNormalMeanCovariance, sufficientstatistics(q, x)) .- gradlogpartition(q)

    rng = StableRNG(42)
    for _ in 1:5
        n = rand(rng, 2:4)
        w, b = randn(rng, n), randn(rng)
        μ, Σ = randn(rng, n), generate_random_posdef_matrix(rng, n)
        q = convert(ExponentialFamilyDistribution, MvNormalMeanCovariance(μ, Σ))
        f = ClosedFormExpectations.Probit(w, b)

        N = 10^6
        samples = eachcol(rand(StableRNG(123), q, N))
        scores = map(x -> ef_score(q, x) * f(x), samples)
        grad = BayesBase.expectation_gradient(ClosedFormExpectation(), f, q)
        for (g, m, s) in zip(grad, mean(scores), std(scores))
            @test sigma_rule(g, m, s, N)
        end
    end
end
