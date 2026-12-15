import Distributions: Normal, mean, std
import ExponentialFamily: UnivariateNormalDistributionsFamily
using StaticArrays

# The moment generating function of a normal, `E_q[exp(t x)] = exp(t μ + t² σ² / 2)`, holds for a
# complex `t` as well. The functions below are sums of exponentials `exp(t x)`, with `t = ±1` for
# the hyperbolic and `t = ±im` for the trigonometric ones, so their expectations and gradients
# follow from it. They are written in their real form.

@supports_expectation function expectation(::ClosedFormExpectation, ::typeof(exp), q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    return exp(μ + σ^2 / 2)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, ::typeof(exp), q::Normal)
    μ, σ = mean(q), std(q)
    m = exp(μ + σ^2 / 2)
    return @SVector [m, σ * m]
end

@supports_expectation function expectation(::ClosedFormExpectation, ::typeof(sin), q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    return sin(μ) * exp(-σ^2 / 2)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, ::typeof(sin), q::Normal)
    μ, σ = mean(q), std(q)
    s, c = sincos(μ)
    damping = exp(-σ^2 / 2)
    return @SVector [c * damping, -σ * s * damping]
end

@supports_expectation function expectation(::ClosedFormExpectation, ::typeof(cos), q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    return cos(μ) * exp(-σ^2 / 2)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, ::typeof(cos), q::Normal)
    μ, σ = mean(q), std(q)
    s, c = sincos(μ)
    damping = exp(-σ^2 / 2)
    return @SVector [-s * damping, -σ * c * damping]
end

@supports_expectation function expectation(::ClosedFormExpectation, ::typeof(sinh), q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    return sinh(μ) * exp(σ^2 / 2)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, ::typeof(sinh), q::Normal)
    μ, σ = mean(q), std(q)
    growth = exp(σ^2 / 2)
    return @SVector [cosh(μ) * growth, σ * sinh(μ) * growth]
end

@supports_expectation function expectation(::ClosedFormExpectation, ::typeof(cosh), q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    return cosh(μ) * exp(σ^2 / 2)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, ::typeof(cosh), q::Normal)
    μ, σ = mean(q), std(q)
    growth = exp(σ^2 / 2)
    return @SVector [sinh(μ) * growth, σ * cosh(μ) * growth]
end
