@testitem "expectation(::ClosedFormExpectation, ::ShiftedReLU, ::LogNormal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for k_sign in (1.0, -1.0)
        for _ in 1:5
            μ, σ = rand(rng) * 2 - 0.5, 0.1 + rand(rng) * 0.4
            k = k_sign * (0.2 + rand(rng) * 2.0)
            central_limit_theorem_test(ClosedFormExpectation(), ShiftedReLU(k), LogNormal(μ, σ))
        end
    end
end

@testitem "expectation(::ClosedFormExpectation, ::ComposedFunction{Square, ShiftedReLU}, ::LogNormal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for k_sign in (1.0, -1.0)
        for _ in 1:5
            μ, σ = rand(rng) * 1.5 - 0.5, 0.1 + rand(rng) * 0.35
            k = k_sign * (0.2 + rand(rng) * 2.0)
            central_limit_theorem_test(ClosedFormExpectation(), Square() ∘ ShiftedReLU(k), LogNormal(μ, σ))
        end
    end
end

@testitem "expectation_gradient(::ClosedFormExpectation, ::ShiftedReLU, ::LogNormal)" begin
    using Distributions, StableRNGs, ClosedFormExpectations, BayesBase
    include("../test_utils.jl")

    rng = StableRNG(42)
    for k_sign in (1.0, -1.0)
        for _ in 1:5
            μ, σ = rand(rng) * 1.5 - 0.5, 0.1 + rand(rng) * 0.35
            k = k_sign * (0.2 + rand(rng) * 2.0)
            central_limit_theorem_test(ClosedFormExpectation(), ShiftedReLU(k), LogNormal(μ, σ), BayesBase.expectation_score)
        end
    end
end
