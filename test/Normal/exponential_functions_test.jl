@testitem "expectation(::ClosedFormExpectation, sin and cos, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng) * 3, 0.1 + rand(rng) * 3
        for f in (sin, cos)
            central_limit_theorem_test(ClosedFormExpectation(), f, Normal(μ, σ))
        end
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, sin and cos, ::Normal)" begin
    include("williams/normal_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        for f in (sin, cos)
            central_limit_theorem_test(ClosedFormExpectation(), f, Normal(μ, σ), score)
        end
    end
end

# The exponential grows too fast for a sample mean to settle under a wide normal, so these are
# tested under narrow ones
@testitem "expectation(::ClosedFormExpectation, exp, sinh and cosh, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng), 0.1 + rand(rng) * 0.5
        for f in (exp, sinh, cosh)
            central_limit_theorem_test(ClosedFormExpectation(), f, Normal(μ, σ))
        end
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, exp, sinh and cosh, ::Normal)" begin
    include("williams/normal_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng), 0.1 + rand(rng) * 0.5
        for f in (exp, sinh, cosh)
            central_limit_theorem_test(ClosedFormExpectation(), f, Normal(μ, σ), score)
        end
    end
end

@testitem "Exponential functions under a Normal: identities and limits" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase

    cfe = ClosedFormExpectation()
    E(f, q) = BayesBase.expectation(cfe, f, q)
    ∇E(f, q) = BayesBase.expectation_gradient(cfe, f, q)

    rng = StableRNG(42)
    for _ in 1:10
        μ, σ = randn(rng) * 3, 0.1 + rand(rng) * 3
        q = Normal(μ, σ)

        # exp(x) = cosh(x) + sinh(x) and exp(-x) = cosh(x) - sinh(x)
        @test E(cosh, q) + E(sinh, q) ≈ E(exp, q)
        @test E(cosh, q) - E(sinh, q) ≈ E(exp, Normal(-μ, σ))
        @test ∇E(cosh, q) + ∇E(sinh, q) ≈ ∇E(exp, q)

        # The characteristic function, E[exp(im x)] = exp(im μ - σ² / 2)
        @test E(cos, q) + im * E(sin, q) ≈ exp(im * μ - σ^2 / 2)

        # A shift by a quarter of a period turns the sine into the cosine
        @test E(sin, Normal(μ + π / 2, σ)) ≈ E(cos, q)

        # The gradient is the derivative of the expectation
        h = 1.0e-6
        for f in (exp, sin, cos, sinh, cosh)
            ∂μ = (E(f, Normal(μ + h, σ)) - E(f, Normal(μ - h, σ))) / (2 * h)
            ∂σ = (E(f, Normal(μ, σ + h)) - E(f, Normal(μ, σ - h))) / (2 * h)
            @test ∇E(f, q) ≈ [∂μ, ∂σ] rtol = 1.0e-6
        end
    end

    # A narrow normal gives the value at its mean
    for f in (exp, sin, cos, sinh, cosh)
        @test E(f, Normal(0.7, 1.0e-8)) ≈ f(0.7)
    end
end

@testitem "Exponential functions under the other forms of a Normal" begin
    using Distributions, ExponentialFamily, ClosedFormExpectations, BayesBase

    cfe = ClosedFormExpectation()
    μ, v = 0.3, 0.64
    normal = Normal(μ, sqrt(v))
    nmv = NormalMeanVariance(μ, v)
    ef = convert(ExponentialFamilyDistribution, nmv)
    for f in (exp, sin, cos, sinh, cosh)
        expected = BayesBase.expectation(cfe, f, normal)
        for q in (nmv, NormalMeanPrecision(μ, inv(v)), NormalWeightedMeanPrecision(μ / v, inv(v)), ef)
            @test BayesBase.expectation(cfe, f, q) ≈ expected
        end

        # With respect to the mean and the variance, and to the natural parameters
        h = 1.0e-6
        ∂μ = (BayesBase.expectation(cfe, f, NormalMeanVariance(μ + h, v)) - BayesBase.expectation(cfe, f, NormalMeanVariance(μ - h, v))) / (2 * h)
        ∂v = (BayesBase.expectation(cfe, f, NormalMeanVariance(μ, v + h)) - BayesBase.expectation(cfe, f, NormalMeanVariance(μ, v - h))) / (2 * h)
        @test BayesBase.expectation_gradient(cfe, f, nmv) ≈ [∂μ, ∂v] rtol = 1.0e-6

        η = collect(getnaturalparameters(ef))
        at(η) = BayesBase.expectation(cfe, f, ExponentialFamilyDistribution(NormalMeanVariance, η))
        ∂η = map(1:2) do i
            step = zeros(2)
            step[i] = h
            return (at(η + step) - at(η - step)) / (2 * h)
        end
        @test BayesBase.expectation_gradient(cfe, f, ef) ≈ ∂η rtol = 1.0e-6
    end
end
