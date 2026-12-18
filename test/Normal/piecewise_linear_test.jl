@testitem "PiecewiseLinear and InverseFunctions extension" begin
    using ClosedFormExpectations, InverseFunctions, Test
    using ClosedFormExpectations: is_strictly_monotone, pwl_inverse

    # LeakyReLU
    lrelu = LeakyReLU(0.35, 1.0)
    @test lrelu(-2.0) ≈ -0.7
    @test lrelu(0.0) == 0.0
    @test lrelu(3.0) ≈ 3.0
    @test is_strictly_monotone(lrelu)
    lrelu_inv = inverse(lrelu)
    @test lrelu_inv isa PiecewiseLinear
    for x in (-5.0, -0.5, 0.0, 0.5, 5.0)
        @test lrelu_inv(lrelu(x)) ≈ x atol = 1e-12
        @test lrelu(lrelu_inv(x)) ≈ x atol = 1e-12
    end

    # 3-segment PWL spline matching hlr asymptotes & tangent at 0
    pwl3 = PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0))
    @test pwl3(0.0) == 0.0
    @test pwl3(-0.3) ≈ pwl3(-0.3 - 1e-12) atol = 1e-11
    @test pwl3(0.3) ≈ pwl3(0.3 - 1e-12) atol = 1e-11
    @test pwl3(2.0) ≈ 2.0 - 0.325 * 0.3 atol = 1e-12
    @test pwl3(-2.0) ≈ 0.35 * (-2.0) - 0.325 * 0.3 atol = 1e-12
    pwl3_inv = inverse(pwl3)
    for x in (-3.0, -0.3, -0.1, 0.0, 0.1, 0.3, 3.0)
        @test pwl3_inv(pwl3(x)) ≈ x atol = 1e-12
        @test pwl3(pwl3_inv(x)) ≈ x atol = 1e-12
    end

    # Strictly decreasing PWL
    dec = PiecewiseLinear((-1.0, 0.5), (-0.5, -1.2, -0.3); x0 = 0.0, y0 = 1.0)
    @test is_strictly_monotone(dec)
    dec_inv = inverse(dec)
    for x in (-2.5, -1.0, 0.0, 0.5, 2.5)
        @test dec_inv(dec(x)) ≈ x atol = 1e-12
        @test dec(dec_inv(x)) ≈ x atol = 1e-12
    end

    # Non-monotone PWL has NoInverse and pwl_inverse throws
    nonmono = PiecewiseLinear((0.0,), (-1.0, 1.0))
    @test !is_strictly_monotone(nonmono)
    @test inverse(nonmono) isa InverseFunctions.NoInverse
    @test_throws ArgumentError pwl_inverse(nonmono)

    # Vector and explicit-intercept constructors + input validation
    pwl_vec = PiecewiseLinear([-0.3, 0.3], [0.35, 0.675, 1.0])
    @test pwl_vec == pwl3
    pwl_exp = PiecewiseLinear((0.0,), (0.35, 1.0), (0.0, 0.0))
    @test pwl_exp == lrelu
    @test_throws ArgumentError PiecewiseLinear((0.3, -0.3), (0.35, 0.675, 1.0))
    @test_throws ArgumentError PiecewiseLinear((0.3, 0.3), (0.35, 0.675, 1.0))
    @test_throws ArgumentError PiecewiseLinear((NaN,), (0.35, 1.0))
    @test_throws ArgumentError PiecewiseLinear((0.0,), (0.35, 0.5, 1.0))
    @test_throws ArgumentError PiecewiseLinear((), (1.0,))
end

@testitem "expectation and gradient of PiecewiseLinear under Normal" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase, ExponentialFamily
    using BayesBase: expectation, expectation_gradient
    include("../test_utils.jl")

    funcs = [
        LeakyReLU(0.35, 1.0),
        PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0)),
        PiecewiseLinear((-1.0, -0.2, 0.4, 1.2), (0.2, 0.5, 0.8, 1.1, 1.5)),
    ]

    # Exact match with Abs() for slopes (-1, 1) at knot 0
    abs_pwl = PiecewiseLinear((0.0,), (-1.0, 1.0))
    for (μ, σ) in ((-1.3, 0.7), (0.0, 1.2), (2.1, 0.4))
        q = Normal(μ, σ)
        @test expectation(ClosedFormExpectation(), abs_pwl, q) ≈ expectation(ClosedFormExpectation(), ClosedFormExpectations.Abs(), q) rtol = 1e-12
        @test expectation_gradient(ClosedFormExpectation(), abs_pwl, q) ≈ expectation_gradient(ClosedFormExpectation(), ClosedFormExpectations.Abs(), q) rtol = 1e-12
    end

    rng = StableRNG(42)
    h = 1e-6
    for f in funcs
        for _ in 1:5
            μ, σ = randn(rng) * 2, 0.3 + rand(rng) * 2
            q = Normal(μ, σ)
            central_limit_theorem_test(ClosedFormExpectation(), f, q)
            central_limit_theorem_test(ClosedFormExpectation(), f, q, BayesBase.expectation_score)

            # Finite-difference check on expectation_gradient
            g = expectation_gradient(ClosedFormExpectation(), f, q)
            fd_μ = (expectation(ClosedFormExpectation(), f, Normal(μ + h, σ)) - expectation(ClosedFormExpectation(), f, Normal(μ - h, σ))) / (2h)
            fd_σ = (expectation(ClosedFormExpectation(), f, Normal(μ, σ + h)) - expectation(ClosedFormExpectation(), f, Normal(μ, σ - h))) / (2h)
            @test g[1] ≈ fd_μ rtol = 1e-6 atol = 1e-8
            @test g[2] ≈ fd_σ rtol = 1e-6 atol = 1e-8
        end
    end
end

@testitem "expectation and gradient of PiecewiseQuadraticKernel (pullback and pushforward) under Normal" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase, ExponentialFamily
    using BayesBase: expectation, expectation_gradient
    using ClosedFormExpectations: pwl_pullback_kernel, pwl_pushforward_kernel, pwl_inverse
    include("../test_utils.jl")

    # Exact match with ReLUBackwardMessage for slopes (0, 1)
    relu_pwl = PiecewiseLinear((0.0,), (0.0, 1.0))
    for (m_y, v_y) in ((0.4, 0.7), (-1.2, 2.3)), (μ, σ) in ((-0.5, 0.8), (1.1, 0.4))
        ξ = m_y / v_y
        w = inv(v_y)
        off = -0.5 * log(2π * v_y) - m_y^2 / (2 * v_y)
        k_back = pwl_pullback_kernel(relu_pwl, ξ, w, off)
        q = Normal(μ, σ)
        @test expectation(ClosedFormExpectation(), k_back, q) ≈
            expectation(ClosedFormExpectation(), Base.Fix1(logpdf, ReLUBackwardMessage(m_y, v_y)), q) rtol = 1e-12
    end

    funcs = [
        LeakyReLU(0.35, 1.0),
        PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0)),
        PiecewiseLinear((-0.6, -0.2, 0.2, 0.6), (0.35, 0.5, 0.675, 0.85, 1.0)),
    ]

    rng = StableRNG(123)
    h = 1e-6
    for f in funcs
        g_inv = pwl_inverse(f)
        for (ξ, w) in ((0.7, 1.3), (-0.4, 0.8), (0.2, -0.3), (0.0, 0.0))
            k_back = pwl_pullback_kernel(f, ξ, w)
            k_fwd = pwl_pushforward_kernel(f, ξ, w)

            # Pointwise identity checks
            for x in (-2.0, -0.35, 0.0, 0.25, 1.5)
                @test k_back(x) ≈ ξ * f(x) - (w / 2) * f(x)^2 atol = 1e-12
            end
            for y in (-2.0, -0.5, 0.1, 1.5)
                # derivative of g_inv via finite diff away from knots
                dg = (g_inv(y + 1e-7) - g_inv(y - 1e-7)) / 2e-7
                @test k_fwd(y) ≈ ξ * g_inv(y) - (w / 2) * g_inv(y)^2 + log(abs(dg)) atol = 1e-6
            end

            for _ in 1:3
                μ, σ = randn(rng) * 1.5, 0.3 + rand(rng) * 1.5
                q = Normal(μ, σ)
                for kern in (k_back, k_fwd)
                    if kern === k_back && ξ == 0.0 && w == 0.0
                        @test expectation(ClosedFormExpectation(), kern, q) == 0.0
                        @test expectation_gradient(ClosedFormExpectation(), kern, q) == [0.0, 0.0]
                    else
                        central_limit_theorem_test(ClosedFormExpectation(), kern, q)
                        central_limit_theorem_test(ClosedFormExpectation(), kern, q, BayesBase.expectation_score)
                    end

                    grad = expectation_gradient(ClosedFormExpectation(), kern, q)
                    fd_μ = (expectation(ClosedFormExpectation(), kern, Normal(μ + h, σ)) - expectation(ClosedFormExpectation(), kern, Normal(μ - h, σ))) / (2h)
                    fd_σ = (expectation(ClosedFormExpectation(), kern, Normal(μ, σ + h)) - expectation(ClosedFormExpectation(), kern, Normal(μ, σ - h))) / (2h)
                    @test grad[1] ≈ fd_μ rtol = 1e-6 atol = 1e-8
                    @test grad[2] ≈ fd_σ rtol = 1e-6 atol = 1e-8

                    # Derived EF and NormalMeanVariance gradients
                    q_mv = NormalMeanVariance(μ, σ^2)
                    q_ef = convert(ExponentialFamilyDistribution, q_mv)
                    @test BayesBase.supports_expectation_gradient(ClosedFormExpectation(), kern, q_mv)
                    @test BayesBase.supports_expectation_gradient(ClosedFormExpectation(), kern, q_ef)
                    @test length(expectation_gradient(ClosedFormExpectation(), kern, q_mv)) == 2
                    @test length(expectation_gradient(ClosedFormExpectation(), kern, q_ef)) == 2
                end
            end
        end
    end

    # General PiecewiseQuadraticKernel constructor + validation + Affine composition
    pqk = PiecewiseQuadraticKernel((-0.5, 0.5), (-0.5, -1.0, -0.25), (0.2, 0.4, -0.1), (0.0, 0.3, -0.2))
    @test pqk(-1.0) ≈ -0.5 * 1.0 + 0.2 * (-1.0) + 0.0
    @test pqk(0.0) ≈ 0.3
    @test pqk(1.0) ≈ -0.25 - 0.1 - 0.2
    @test_throws ArgumentError PiecewiseQuadraticKernel((0.5, -0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    @test_throws ArgumentError PiecewiseQuadraticKernel((Inf,), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
    @test_throws ArgumentError PiecewiseQuadraticKernel((0.0,), (0.0,), (0.0,), (0.0,))

    # Composition with Affine under univariate and multivariate Normal
    aff_pwl = LeakyReLU(0.35, 1.0) ∘ ClosedFormExpectations.Affine(1.5, -0.3)
    @test BayesBase.supports_expectation(ClosedFormExpectation(), aff_pwl, Normal(0.2, 0.8))
    @test BayesBase.supports_expectation_gradient(ClosedFormExpectation(), aff_pwl, Normal(0.2, 0.8))
    central_limit_theorem_test(ClosedFormExpectation(), aff_pwl, Normal(0.2, 0.8))

    # Extreme z edge cases (no NaN / Inf)
    k_fwd = pwl_pushforward_kernel(LeakyReLU(0.35, 1.0), 1.0, 2.0)
    for (μ, σ) in ((100.0, 1e-4), (-100.0, 1e-4), (0.0, 1e-8))
        q = Normal(μ, σ)
        @test isfinite(expectation(ClosedFormExpectation(), k_fwd, q))
        @test all(isfinite, expectation_gradient(ClosedFormExpectation(), k_fwd, q))
    end
end
