@testitem "expectation(::ClosedFormExpectation, f ∘ Affine, ::Normal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    import ClosedFormExpectations: Affine, Abs, GELU
    include("../test_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        a, b = randn(rng) * 2, randn(rng) * 2
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        for f in (sin, cos, Abs(), GELU(), Base.Fix1(logpdf, Laplace(0.5, 2.0)))
            central_limit_theorem_test(ClosedFormExpectation(), f ∘ Affine(a, b), Normal(μ, σ))
        end
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, f ∘ Affine, ::Normal)" begin
    import ClosedFormExpectations: Affine, Abs, GELU
    include("williams/normal_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        a, b = randn(rng) * 2, randn(rng) * 2
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        for f in (sin, cos, Abs(), GELU())
            central_limit_theorem_test(ClosedFormExpectation(), f ∘ Affine(a, b), Normal(μ, σ), score)
        end
    end
end

@testitem "expectation(::ClosedFormExpectation, f ∘ Affine, ::MvNormal)" begin
    import ClosedFormExpectations: Affine, Abs, GELU
    include("../MvNormal/mvnormal_utils.jl")

    rng = StableRNG(42)
    for _ in 1:10
        n = rand(rng, 2:5)
        w, b = randn(rng, n), randn(rng)
        μ, Σ = randn(rng, n), generate_random_posdef_matrix(rng, n)
        for f in (sin, cos, Abs(), GELU())
            central_limit_theorem_test(ClosedFormExpectation(), f ∘ Affine(w, b), MvNormal(μ, Σ))
        end
    end
end

@testitem "f ∘ Affine: the moment generating and the characteristic function of a normal" begin
    using Distributions, ExponentialFamily, LinearAlgebra, StableRNGs, ClosedFormExpectations, BayesBase
    import ClosedFormExpectations: Affine
    include("../MvNormal/mvnormal_utils.jl")

    cfe = ClosedFormExpectation()
    E(f, q) = BayesBase.expectation(cfe, f, q)

    rng = StableRNG(42)
    for _ in 1:10
        t, μ, σ = randn(rng), randn(rng), 0.1 + rand(rng) * 2
        q = Normal(μ, σ)
        @test E(exp ∘ Affine(t), q) ≈ exp(t * μ + t^2 * σ^2 / 2)
        @test E(cos ∘ Affine(t), q) + im * E(sin ∘ Affine(t), q) ≈ exp(im * t * μ - t^2 * σ^2 / 2)

        n = rand(rng, 2:5)
        w, m, Σ = randn(rng, n), randn(rng, n), generate_random_posdef_matrix(rng, n)
        for mv in (MvNormal(m, Σ), MvNormalMeanCovariance(m, Σ), MvNormalMeanPrecision(m, inv(Σ)))
            @test E(exp ∘ Affine(w), mv) ≈ exp(dot(w, m) + dot(w, Σ, w) / 2)
            @test E(cos ∘ Affine(w), mv) + im * E(sin ∘ Affine(w), mv) ≈ exp(im * dot(w, m) - dot(w, Σ, w) / 2)
        end
    end
end

@testitem "f ∘ Affine agrees with the closed forms that have an affine argument of their own" begin
    using Distributions, ExponentialFamily, StableRNGs, ClosedFormExpectations, BayesBase
    import ClosedFormExpectations: Affine, Probit
    include("../MvNormal/mvnormal_utils.jl")

    cfe = ClosedFormExpectation()
    rng = StableRNG(42)
    for _ in 1:10
        a, b = randn(rng) * 2, randn(rng) * 2
        μ, σ = randn(rng) * 3, 0.5 + rand(rng) * 3
        nmv = NormalMeanVariance(μ, σ^2)
        for q in (Normal(μ, σ), nmv, convert(ExponentialFamilyDistribution, nmv))
            @test BayesBase.expectation(cfe, Probit() ∘ Affine(a, b), q) ≈ BayesBase.expectation(cfe, Probit(a, b), q)
            @test BayesBase.expectation_gradient(cfe, Probit() ∘ Affine(a, b), q) ≈ BayesBase.expectation_gradient(cfe, Probit(a, b), q)
        end
        @test BayesBase.expectation(cfe, Probit() ∘ Affine(a, b), NormalMeanPrecision(μ, inv(σ^2))) ≈ BayesBase.expectation(cfe, Probit(a, b), nmv)

        n = rand(rng, 2:5)
        w, m, Σ = randn(rng, n), randn(rng, n), generate_random_posdef_matrix(rng, n)
        mv = MvNormalMeanCovariance(m, Σ)
        for q in (mv, convert(ExponentialFamilyDistribution, mv))
            @test BayesBase.expectation(cfe, Probit() ∘ Affine(w, b), q) ≈ BayesBase.expectation(cfe, Probit(w, b), q)
            @test BayesBase.expectation_gradient(cfe, Probit() ∘ Affine(w, b), q) ≈ BayesBase.expectation_gradient(cfe, Probit(w, b), q)
        end
        @test BayesBase.expectation(cfe, Probit() ∘ Affine(w, b), MvNormal(m, Σ)) ≈ BayesBase.expectation(cfe, Probit(w, b), mv)

        # The log-density of a `LinearLogGamma` is that of a `LogGamma` at `wᵀx`
        α, β = 0.5 + rand(rng) * 3, 0.5 + rand(rng) * 3
        @test BayesBase.expectation(cfe, Base.Fix1(logpdf, LogGamma(α, β)) ∘ Affine(w), mv) ≈
            BayesBase.expectation(cfe, Base.Fix1(logpdf, LinearLogGamma(α, β, w)), mv)
    end
end

@testitem "f ∘ Affine: the gradient is the derivative of the expectation" begin
    using Distributions, ExponentialFamily, LinearAlgebra, StableRNGs, ClosedFormExpectations, BayesBase
    import ClosedFormExpectations: Affine, Abs, GELU
    include("../MvNormal/mvnormal_utils.jl")

    cfe = ClosedFormExpectation()
    h = 1.0e-6
    # The derivatives with respect to the entries of `θ`, of the expectation under `q(θ)`
    function derivative(f, q, θ)
        return map(eachindex(θ)) do i
            step = zeros(length(θ))
            step[i] = h
            return (BayesBase.expectation(cfe, f, q(θ + step)) - BayesBase.expectation(cfe, f, q(θ - step))) / (2 * h)
        end
    end

    rng = StableRNG(42)
    for _ in 1:5
        a, b = randn(rng) * 2, randn(rng)
        μ, σ = randn(rng), 0.5 + rand(rng)
        n = rand(rng, 2:4)
        w, m, Σ = randn(rng, n) / 2, randn(rng, n), generate_random_posdef_matrix(rng, n) / n + I
        mv = MvNormalMeanCovariance(m, Σ)
        ef = convert(ExponentialFamilyDistribution, mv)
        efn = convert(ExponentialFamilyDistribution, NormalMeanVariance(μ, σ^2))

        for outer in (exp, sin, cos, sinh, cosh, Abs(), GELU(), Base.Fix1(logpdf, Normal(0.5, 2.0)))
            f = outer ∘ Affine(a, b)
            @test BayesBase.expectation_gradient(cfe, f, Normal(μ, σ)) ≈ derivative(f, θ -> Normal(θ...), [μ, σ]) rtol = 1.0e-5
            @test BayesBase.expectation_gradient(cfe, f, NormalMeanVariance(μ, σ^2)) ≈
                derivative(f, θ -> NormalMeanVariance(θ...), [μ, σ^2]) rtol = 1.0e-5
            @test BayesBase.expectation_gradient(cfe, f, efn) ≈
                derivative(f, η -> ExponentialFamilyDistribution(NormalMeanVariance, η), collect(getnaturalparameters(efn))) rtol = 1.0e-5

            # The packed parameters hold every entry of the matrix, perturbed one at a time here
            g = outer ∘ Affine(w, b)
            unpack(θ) = (θ[1:n], reshape(θ[(n + 1):end], n, n))
            @test BayesBase.expectation_gradient(cfe, g, mv) ≈
                derivative(g, θ -> MvNormalMeanCovariance(unpack(θ)...), vcat(m, vec(Σ))) rtol = 1.0e-5
            # Under the natural parameters, through the mean and the covariance they give. The
            # gradient of the package is symmetric in the entries of the matrix, as the matrix is
            natural(η) = ((η₁, η₂) -> (-(2 * η₂) \ η₁, -inv(2 * η₂)))(unpack(η)...)
            symmetric(θ) = ((v, M) -> vcat(v, vec((M + M') / 2)))(unpack(θ)...)
            @test BayesBase.expectation_gradient(cfe, g, ef) ≈
                symmetric(derivative(g, η -> MvNormalMeanCovariance(natural(η)...), collect(getnaturalparameters(ef)))) rtol = 1.0e-5
        end
    end
end

@testitem "f ∘ Affine: support follows the integrand and the distribution" begin
    using Distributions, ExponentialFamily, ClosedFormExpectations, BayesBase
    import ClosedFormExpectations: Affine, Abs

    cfe = ClosedFormExpectation()
    normal = Normal(0.3, 0.8)
    mvnormal = MvNormalMeanCovariance([0.1, -0.2], [1.0 0.3; 0.3 2.0])
    w = [0.5, -1.0]

    @test Affine(2, 1)(3) == 7
    @test Affine(2)(3) == 6
    @test Affine(w, 0.5)([1.0, 2.0]) == -1.0
    @test (sin ∘ Affine(2.0, 0.5))(0.3) == sin(1.1)

    @test BayesBase.supports_expectation(cfe, sin ∘ Affine(2.0, 0.5), normal)
    @test BayesBase.supports_expectation(cfe, sin ∘ Affine(2.0, 0.5), NormalWeightedMeanPrecision(0.3, 1.5))
    @test BayesBase.supports_expectation(cfe, sin ∘ Affine(w, 0.5), mvnormal)
    @test BayesBase.supports_expectation(cfe, sin ∘ Affine(w, 0.5), convert(ExponentialFamilyDistribution, mvnormal))
    @test BayesBase.is_expectation_exact(cfe, sin ∘ Affine(2.0, 0.5), normal)

    # Only where the outer function has a closed form under a univariate normal
    @test !BayesBase.supports_expectation(cfe, tanh ∘ Affine(2.0, 0.5), normal)
    @test !BayesBase.supports_expectation(cfe, tanh ∘ Affine(w, 0.5), mvnormal)
    @test !BayesBase.supports_expectation_gradient(cfe, Base.Fix1(logpdf, ReLUBackwardMessage(1.0, 2.0)) ∘ Affine(2.0, 0.5), normal)
    @test_throws BayesBase.UnsupportedExpectationError BayesBase.expectation(cfe, tanh ∘ Affine(2.0, 0.5), normal)

    # A scalar goes with a univariate normal, and a vector with a multivariate one
    @test !BayesBase.supports_expectation(cfe, sin ∘ Affine(2.0, 0.5), mvnormal)
    @test !BayesBase.supports_expectation(cfe, sin ∘ Affine(w, 0.5), normal)

    # Only under a normal
    @test !BayesBase.supports_expectation(cfe, sin ∘ Affine(2.0, 0.5), Gamma(2.0, 1.0))
    @test !BayesBase.supports_expectation(cfe, sin ∘ Affine(2.0, 0.5), LogNormal(0.2, 0.6))

    # The gradient, in the parametrizations of the other gradients
    @test BayesBase.supports_expectation_gradient(cfe, sin ∘ Affine(2.0, 0.5), normal)
    @test BayesBase.supports_expectation_gradient(cfe, sin ∘ Affine(2.0, 0.5), NormalMeanVariance(0.3, 0.64))
    @test BayesBase.supports_expectation_gradient(cfe, sin ∘ Affine(w, 0.5), mvnormal)
    @test BayesBase.supports_expectation_gradient(cfe, sin ∘ Affine(w, 0.5), convert(ExponentialFamilyDistribution, mvnormal))
    @test !BayesBase.supports_expectation_gradient(cfe, sin ∘ Affine(w, 0.5), MvNormal([0.1, -0.2], [1.0 0.3; 0.3 2.0]))

    # Affine functions compose
    @test BayesBase.expectation(cfe, sin ∘ Affine(2.0, 0.5) ∘ Affine(0.5, 1.0), normal) ≈
        BayesBase.expectation(cfe, sin ∘ Affine(1.0, 2.5), normal)
    @test BayesBase.expectation(cfe, Abs() ∘ Affine(2.0, 0.5) ∘ Affine(w, 1.0), mvnormal) ≈
        BayesBase.expectation(cfe, Abs() ∘ Affine(2.0 * w, 2.5), mvnormal)
    @test BayesBase.expectation_gradient(cfe, sin ∘ Affine(2.0, 0.5) ∘ Affine(0.5, 1.0), normal) ≈
        BayesBase.expectation_gradient(cfe, sin ∘ Affine(1.0, 2.5), normal)
end
