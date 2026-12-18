import Distributions: Normal, cdf, pdf, mean, std
import ExponentialFamily: UnivariateNormalDistributionsFamily
using StaticArrays

# ---------------------------------------------------------------------------
# PiecewiseLinear — exact expectation and (μ, σ) gradient under a Normal
#
#   f(x) = s_0 x + b_0 + ∑_{k=1}^K Δs_k (x - t_k) 1_{x ≥ t_k}
#
# With z_k = (μ - t_k) / σ:
#   E[(x - t_k) 1_{x ≥ t_k}] = (μ - t_k) Φ(z_k) + σ φ(z_k)
#   ∂_μ E[…] = Φ(z_k),   ∂_σ E[…] = φ(z_k)
# ---------------------------------------------------------------------------

@supports_expectation function expectation(
        ::ClosedFormExpectation,
        f::PiecewiseLinear{K},
        q::UnivariateNormalDistributionsFamily,
    ) where {K}
    μ = float(mean(q))
    σ = float(std(q))
    inv_σ = inv(σ)
    val = f.slopes[1] * μ + f.intercepts[1]
    @inbounds for k in 1:K
        Δs = f.slopes[k + 1] - f.slopes[k]
        d = μ - f.knots[k]
        z = d * inv_σ
        val += Δs * (d * cdf(Normal(), z) + σ * pdf(Normal(), z))
    end
    return val
end

@supports_expectation_gradient function expectation_gradient(
        ::ClosedFormExpectation,
        f::PiecewiseLinear{K},
        q::Normal,
    ) where {K}
    μ = float(mean(q))
    σ = float(std(q))
    inv_σ = inv(σ)
    ∂μ = float(f.slopes[1])
    ∂σ = zero(∂μ)
    @inbounds for k in 1:K
        Δs = f.slopes[k + 1] - f.slopes[k]
        z = (μ - f.knots[k]) * inv_σ
        ∂μ += Δs * cdf(Normal(), z)
        ∂σ += Δs * pdf(Normal(), z)
    end
    return @SVector [∂μ, ∂σ]
end

# ---------------------------------------------------------------------------
# PiecewiseQuadraticKernel — exact expectation and (μ, σ) gradient under a Normal
#
#   ℓ(x) = c_{2,0} x² + c_{1,0} x + c_{0,0}
#          + ∑_{k=1}^K (Δc_{2,k} x² + Δc_{1,k} x + Δc_{0,k}) 1_{x ≥ t_k}
#
# With z_k = (μ - t_k) / σ, Φ_k = Φ(z_k), φ_k = φ(z_k):
#   M_0 = Φ_k
#   M_1 = μ Φ_k + σ φ_k
#   M_2 = (μ² + σ²) Φ_k + (μ + t_k) σ φ_k
#
# And for the derivatives, with Δℓ_k = ℓ(t_k^+) - ℓ(t_k^-) and Δℓ'_k = 2 Δc_{2,k} t_k + Δc_{1,k}:
#   ∂_μ contribution = (2 Δc_{2,k} μ + Δc_{1,k}) Φ_k + (2 Δc_{2,k} σ + Δℓ_k / σ) φ_k
#   ∂_σ contribution = 2 Δc_{2,k} σ Φ_k + (Δℓ'_k - (z_k / σ) Δℓ_k) φ_k
# ---------------------------------------------------------------------------

@supports_expectation function expectation(
        ::ClosedFormExpectation,
        ℓ::PiecewiseQuadraticKernel{K},
        q::UnivariateNormalDistributionsFamily,
    ) where {K}
    μ = float(mean(q))
    σ = float(std(q))
    inv_σ = inv(σ)
    m2 = μ * μ + σ * σ
    val = ℓ.c2_0 * m2 + ℓ.c1_0 * μ + ℓ.c0_0
    @inbounds for k in 1:K
        t = ℓ.knots[k]
        z = (μ - t) * inv_σ
        Φz = cdf(Normal(), z)
        φz = pdf(Normal(), z)
        dc2 = ℓ.Δc2[k]
        dc1 = ℓ.Δc1[k]
        dc0 = ℓ.Δc0[k]
        M1 = μ * Φz + σ * φz
        M2 = m2 * Φz + (μ + t) * σ * φz
        val += dc2 * M2 + dc1 * M1 + dc0 * Φz
    end
    return val
end

@supports_expectation_gradient function expectation_gradient(
        ::ClosedFormExpectation,
        ℓ::PiecewiseQuadraticKernel{K},
        q::Normal,
    ) where {K}
    μ = float(mean(q))
    σ = float(std(q))
    inv_σ = inv(σ)
    ∂μ = 2 * ℓ.c2_0 * μ + ℓ.c1_0
    ∂σ = 2 * ℓ.c2_0 * σ
    @inbounds for k in 1:K
        t = ℓ.knots[k]
        z = (μ - t) * inv_σ
        Φz = cdf(Normal(), z)
        φz = pdf(Normal(), z)
        dc2 = ℓ.Δc2[k]
        dc1 = ℓ.Δc1[k]
        ∂μ += (2 * dc2 * μ + dc1) * Φz
        ∂σ += 2 * dc2 * σ * Φz
        if !iszero(φz)
            Δval = ℓ.Δval[k]
            Δslope = 2 * dc2 * t + dc1
            ∂μ += (2 * dc2 * σ + Δval * inv_σ) * φz
            ∂σ += (Δslope - z * inv_σ * Δval) * φz
        end
    end
    return @SVector [∂μ, ∂σ]
end
