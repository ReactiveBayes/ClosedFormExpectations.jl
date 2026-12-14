import Distributions: Distribution, MvNormal, Normal, cov, mean, std
import ExponentialFamily: UnivariateNormalDistributionsFamily, MultivariateNormalDistributionsFamily,
    NormalMeanVariance, NormalMeanPrecision, NormalWeightedMeanPrecision, MvNormalMeanCovariance,
    MvNormalMeanPrecision, MvNormalWeightedMeanPrecision, MvNormalMeanScalePrecision,
    ExponentialFamilyDistribution, pack_parameters
using LinearAlgebra: dot
using StaticArrays

# An affine function of a normal variable is normal: `a x + b ~ N(a μ + b, a² σ²)` under a
# univariate normal, and `wᵀx + b ~ N(wᵀμ + b, wᵀΣw)` under a multivariate one. The expectation of
# `f ∘ Affine(a, b)` is therefore the expectation of `f` under that univariate normal, the
# pushforward, and its gradient follows by the chain rule. The pairs are not closed forms of their
# own, so they are not declared with the macros: the generic methods in `protocol.jl` reach them.

# An integrand of an affine function
const AffineOf = ComposedFunction{<:Any, <:Affine}

outer_type(::Type{<:ComposedFunction{F}}) where {F} = F

pushforward(f::Affine{<:Real}, q) = Normal(f.a * mean(q) + f.b, abs(f.a) * std(q))
pushforward(f::Affine{<:AbstractVector}, q) = Normal(dot(f.a, mean(q)) + f.b, sqrt(dot(f.a, cov(q), f.a)))

# The type of the parameters of a normal
normal_eltype(::Type) = Float64
function normal_eltype(
        ::Type{<:Union{
            Normal{T}, NormalMeanVariance{T}, NormalMeanPrecision{T}, NormalWeightedMeanPrecision{T},
            MvNormal{T}, MvNormalMeanCovariance{T}, MvNormalMeanPrecision{T}, MvNormalWeightedMeanPrecision{T},
            MvNormalMeanScalePrecision{T},
        }}
    ) where {T}
    return T
end

# The type of the pushforward of a normal `Q`, or `nothing` where the integrand is not that of an
# affine function of a variable of `Q`: a scalar `a` goes with a univariate normal and a vector
# with a multivariate one
pushforward_type(::Type, ::Type) = nothing
function pushforward_type(
        ::Type{<:ComposedFunction{<:Any, Affine{A, B}}}, ::Type{Q}
    ) where {A <: Real, B, Q <: UnivariateNormalDistributionsFamily}
    return Normal{float(promote_type(A, B, normal_eltype(Q)))}
end
function pushforward_type(
        ::Type{<:ComposedFunction{<:Any, Affine{A, B}}}, ::Type{Q}
    ) where {A <: AbstractVector, B, Q <: MultivariateNormalDistributionsFamily}
    return Normal{float(promote_type(eltype(A), B, normal_eltype(Q)))}
end

# The same for the gradient, which is defined in the parametrizations the other gradients of the
# package are: a `Normal`, from which the generic methods derive the ones under a
# `NormalMeanVariance` and its exponential family form, a `MvNormalMeanCovariance` and its
# exponential family form
gradient_pushforward_type(::Type, ::Type) = nothing
gradient_pushforward_type(::Type{G}, ::Type{Q}) where {G, Q <: Union{Normal, MvNormalMeanCovariance}} = pushforward_type(G, Q)
function gradient_pushforward_type(
        ::Type{G}, ::Type{<:ExponentialFamilyDistribution{MvNormalMeanCovariance, P}}
    ) where {G, P <: AbstractArray}
    return pushforward_type(G, MvNormalMeanCovariance{eltype(P)})
end

# With respect to the mean and the standard deviation
function affine_gradient(backend, f, q::Normal)
    a = f.inner.a
    gradient = expectation_gradient(backend, f.outer, pushforward(f.inner, q))
    return @SVector [a * gradient[1], abs(a) * gradient[2]]
end

# The derivatives of the expectation with respect to the mean `m` and the variance `v` of the
# pushforward `p`, from the gradient with respect to its mean and standard deviation
function pushforward_derivatives(backend, f, p::Normal)
    gradient = expectation_gradient(backend, f.outer, p)
    return gradient[1], gradient[2] / (2 * std(p))
end

# With respect to the mean and the covariance: `m = wᵀμ + b` and `v = wᵀΣw`
function affine_gradient(backend, f, q::MvNormalMeanCovariance)
    w = f.inner.a
    ∂m, ∂v = pushforward_derivatives(backend, f, pushforward(f.inner, q))
    return pack_parameters(MvNormalMeanCovariance, (∂m * w, ∂v * (w * w')))
end

# With respect to the natural parameters `η₁ = Σ⁻¹μ` and `η₂ = -Σ⁻¹ / 2`
function affine_gradient(backend, f, q::ExponentialFamilyDistribution{MvNormalMeanCovariance})
    d = convert(Distribution, q)
    μ, Σ = mean(d), cov(d)
    w = f.inner.a
    u = Σ * w
    p = Normal(dot(w, μ) + f.inner.b, sqrt(dot(w, u)))
    ∂m, ∂v = pushforward_derivatives(backend, f, p)
    return pack_parameters(MvNormalMeanCovariance, (∂m * u, ∂m * (u * μ' + μ * u') + 2 * ∂v * (u * u')))
end
