import Distributions: Laplace, Normal, Rayleigh, params, cdf, pdf, std
import ExponentialFamily: MultivariateNormalDistributionsFamily, MvNormalMeanCovariance, ExponentialFamilyDistribution, pack_parameters
using SpecialFunctions: erf, loggamma

@supports_expectation function expectation(::ClosedFormExpectation, p::LogpdfOf{T1}, q::T2) where {T1 <: MultivariateNormalDistributionsFamily, T2 <: MultivariateNormalDistributionsFamily}
    -kldivergence(q, p.x) - entropy(q)
end

@supports_expectation function expectation(backend::ClosedFormExpectation, p::LogpdfOf{T1}, q::T2) where {T1 <: LinearLogGamma, T2 <: MultivariateNormalDistributionsFamily}
    μ, Σ = mean(q), cov(q)
    lin_mean = dot(p.x.weights, μ)
    lin_var = dot(p.x.weights, Σ, p.x.weights)
    return expectation(backend, Base.Fix1(logpdf, LogGamma(p.x.α, p.x.β)), NormalMeanVariance(lin_mean, lin_var))
end

@supports_expectation function expectation(::ClosedFormExpectation, f::Probit{<:AbstractVector}, q::MultivariateNormalDistributionsFamily)
    μ, Σ = mean(q), cov(q)
    s = sqrt(1 + dot(f.a, Σ, f.a))
    return cdf(Normal(), (dot(f.a, μ) + f.b) / s)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, f::Probit{<:AbstractVector}, q::MvNormalMeanCovariance)
    μ, Σ = mean(q), cov(q)
    s2 = 1 + dot(f.a, Σ, f.a)
    s = sqrt(s2)
    c = (dot(f.a, μ) + f.b) / s
    φc = pdf(Normal(), c)
    g_μ = (φc / s) * f.a
    G_Σ = -(c * φc / (2 * s2)) * (f.a * f.a')
    return pack_parameters(MvNormalMeanCovariance, (g_μ, G_Σ))
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, f::Probit{<:AbstractVector}, q::ExponentialFamilyDistribution{MvNormalMeanCovariance})
    d = convert(Distribution, q)
    μ, Σ = mean(d), cov(d)
    u = Σ * f.a
    s2 = 1 + dot(f.a, u)
    s = sqrt(s2)
    c = (dot(f.a, μ) + f.b) / s
    φc = pdf(Normal(), c)
    α1 = φc / s
    α2 = -c * φc / s2
    g_η1 = α1 * u
    G_η2 = α1 * (u * μ' + μ * u') + α2 * (u * u')
    return pack_parameters(MvNormalMeanCovariance, (g_η1, G_η2))
end
