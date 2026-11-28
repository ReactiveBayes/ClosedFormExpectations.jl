import Distributions: LogNormal, Normal, cdf, pdf
using StaticArrays

# Black-Scholes call-option payoff expectation under LogNormal(μ, σ):
#   E[max(0, X - k)] = exp(μ + σ²/2) Φ(d₁) - k Φ(d₂)   for k > 0
# where d₁ = (μ + σ² - log k) / σ and d₂ = d₁ - σ.
@supports_expectation function expectation(::ClosedFormExpectation, f::ShiftedReLU, q::LogNormal)
    μ, σ = q.μ, q.σ
    k = f.k
    E_x = exp(μ + σ^2 / 2)
    if k <= zero(k)
        return E_x - k
    end
    d1 = (μ + σ^2 - log(k)) / σ
    d2 = d1 - σ
    return E_x * cdf(Normal(), d1) - k * cdf(Normal(), d2)
end

@supports_expectation function expectation(::ClosedFormExpectation, f::ComposedFunction{Square, <:ShiftedReLU}, q::LogNormal)
    μ, σ = q.μ, q.σ
    k = f.inner.k
    E_x = exp(μ + σ^2 / 2)
    E_x2 = exp(2 * μ + 2 * σ^2)
    if k <= zero(k)
        return E_x2 - 2 * k * E_x + k^2
    end
    d1 = (μ + σ^2 - log(k)) / σ
    d2 = d1 - σ
    d0 = d1 + σ
    return E_x2 * cdf(Normal(), d0) - 2 * k * E_x * cdf(Normal(), d1) + k^2 * cdf(Normal(), d2)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, f::ShiftedReLU, q::LogNormal)
    μ, σ = q.μ, q.σ
    k = f.k
    E_x = exp(μ + σ^2 / 2)
    if k <= zero(k)
        return @SVector [E_x, σ * E_x]
    end
    d1 = (μ + σ^2 - log(k)) / σ
    Φd1 = cdf(Normal(), d1)
    φd1 = pdf(Normal(), d1)
    return @SVector [
        E_x * Φd1,
        E_x * (σ * Φd1 + φd1),
    ]
end
