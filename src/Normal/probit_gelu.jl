import Distributions: Normal, cdf, pdf, mean, std
import ExponentialFamily: UnivariateNormalDistributionsFamily
using StaticArrays

@supports_expectation function expectation(::ClosedFormExpectation, f::Probit{<:Real}, q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    s = sqrt(1 + (f.a * σ)^2)
    return cdf(Normal(), (f.a * μ + f.b) / s)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, f::Probit{<:Real}, q::Normal)
    μ, σ = mean(q), std(q)
    s2 = 1 + (f.a * σ)^2
    s = sqrt(s2)
    c = (f.a * μ + f.b) / s
    φc = pdf(Normal(), c)
    return @SVector [
        f.a * φc / s,
        -(f.a^2 * σ * c / s2) * φc,
    ]
end

@supports_expectation function expectation(::ClosedFormExpectation, ::GELU, q::UnivariateNormalDistributionsFamily)
    μ, σ = mean(q), std(q)
    s = sqrt(1 + σ^2)
    c = μ / s
    return μ * cdf(Normal(), c) + (σ^2 / s) * pdf(Normal(), c)
end

@supports_expectation_gradient function expectation_gradient(::ClosedFormExpectation, ::GELU, q::Normal)
    μ, σ = mean(q), std(q)
    s2 = 1 + σ^2
    s = sqrt(s2)
    s3 = s2 * s
    c = μ / s
    Φc = cdf(Normal(), c)
    φc = pdf(Normal(), c)
    return @SVector [
        Φc + (μ / s3) * φc,
        (σ * φc / s3) * (2 + σ^2 - c^2),
    ]
end
