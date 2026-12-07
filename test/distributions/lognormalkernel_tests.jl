@testitem "LogNormalKernel" begin
    import BayesBase
    using Distributions, ExponentialFamily, SpecialFunctions, StableRNGs
    include("../test_utils.jl")

    # Proper precision w > 0 differs from logpdf(LogNormal(ξ / w, 1 / √w), x) by a constant
    ξ, w = 1.5, 2.0
    m, σ = ξ / w, inv(sqrt(w))
    f = LogNormalKernel(ξ, w)
    @test f(0.5) ≈ logpdf(LogNormal(m, σ), 0.5) + (ξ^2 / w - log(w) + log(2π)) / 2
    @test LogNormalKernel(2, -1) isa LogNormalKernel{Float64}
    @test LogNormalKernel(2.0f0, 0) isa LogNormalKernel{Float32}
    @test Distributions.params(LogNormalKernel(1.5, -0.5)) == (1.5, -0.5)

    cfe = ClosedFormExpectation()
    rng = StableRNG(42)

    # Under Gamma (including w <= 0 improper Gaussian pushforwards)
    gamma_score(q, x) = [log(x / scale(q)) - digamma(shape(q)), (x / scale(q) - shape(q)) / scale(q)]
    for w_val in (-0.5, 0.0, 2.0), _ in 1:2
        fk = LogNormalKernel(randn(rng), w_val)
        q = Gamma(0.5 + 3 * rand(rng), 0.5 + 2 * rand(rng))
        central_limit_theorem_test(cfe, fk, q)
        central_limit_theorem_test(cfe, fk, q, gamma_score)
    end

    # Under ExponentialFamilyDistribution{Gamma} and GammaShapeRate
    q_gsr = GammaShapeRate(2.5, 1.5)
    q_ef = convert(ExponentialFamilyDistribution, Gamma(2.5, inv(1.5)))
    fk_imp = LogNormalKernel(0.7, -0.4)
    @test BayesBase.expectation(cfe, fk_imp, q_gsr) ≈ BayesBase.expectation(cfe, fk_imp, Gamma(2.5, inv(1.5)))
    @test BayesBase.expectation(cfe, fk_imp, q_ef) ≈ BayesBase.expectation(cfe, fk_imp, Gamma(2.5, inv(1.5)))
    g_ef = BayesBase.expectation_gradient(cfe, fk_imp, q_ef)
    @test length(g_ef) == 2 && all(isfinite, g_ef)

    # Under Exponential
    exp_score(q, x) = [(x - mean(q)) / mean(q)^2]
    for w_val in (-0.5, 0.0, 2.0)
        fk = LogNormalKernel(0.8, w_val)
        q = Exponential(0.5 + 2 * rand(rng))
        central_limit_theorem_test(cfe, fk, q)
        central_limit_theorem_test(cfe, fk, q, exp_score)
    end

    # Under LogNormal
    for w_val in (-0.5, 0.0, 2.0)
        fk = LogNormalKernel(0.8, w_val)
        q = LogNormal(0.3, 0.7)
        central_limit_theorem_test(cfe, fk, q)
    end

    # Gradient agrees with LogNormal when w > 0 (since they differ by a constant)
    for q in (Gamma(2.5, 1.5), convert(ExponentialFamilyDistribution, Gamma(2.5, 1.5)), Exponential(1.8))
        @test BayesBase.expectation_gradient(cfe, f, q) ≈
            BayesBase.expectation_gradient(cfe, Base.Fix1(logpdf, LogNormal(m, σ)), q) rtol = 1.0e-12
    end

    # Float32 preservation
    q32 = convert(ExponentialFamilyDistribution, Gamma(2.0f0, 1.5f0))
    @test eltype(BayesBase.expectation_gradient(cfe, LogNormalKernel(1.0f0, -0.2f0), q32)) === Float32
end
