export PiecewiseLinear, LeakyReLU

"""
    PiecewiseLinear(knots, slopes; x0 = 0.0, y0 = 0.0)
    PiecewiseLinear(knots, slopes, intercepts)

A continuous piecewise-linear function ``f : \\mathbb{R} \\to \\mathbb{R}`` with ``K`` strictly
increasing knots ``t_1 < \\dots < t_K`` and ``K + 1`` affine pieces:

```math
f(x) = s_j x + b_j \\qquad \\text{for } x \\in [t_j, t_{j+1}), \\quad j = 0, \\dots, K,
```

with ``t_0 = -\\infty`` and ``t_{K+1} = +\\infty``. When constructed from `(knots, slopes)`, the
intercepts are uniquely determined by continuity at every knot and the anchor condition
``f(x_0) = y_0`` (default ``f(0) = 0``).

When all slopes share the same nonzero sign, `f` is a bijection ``\\mathbb{R} \\to \\mathbb{R}``
whose inverse `pwl_inverse(f)` (and `InverseFunctions.inverse(f)` when `InverseFunctions` is
loaded) is also a `PiecewiseLinear`.
"""
struct PiecewiseLinear{K, K1, T <: Real} <: Function
    knots::NTuple{K, T}
    slopes::NTuple{K1, T}
    intercepts::NTuple{K1, T}
    function PiecewiseLinear{K, K1, T}(
            knots::NTuple{K, T},
            slopes::NTuple{K1, T},
            intercepts::NTuple{K1, T},
        ) where {K, K1, T <: Real}
        K >= 1 || throw(ArgumentError("`PiecewiseLinear` requires at least one knot"))
        K1 == K + 1 || throw(ArgumentError("expected $(K + 1) slopes/intercepts for $K knots, got $K1"))
        for k in 1:K
            isfinite(knots[k]) || throw(ArgumentError("knots must be finite, got $(knots[k])"))
            if k > 1 && !(knots[k] > knots[k - 1])
                throw(ArgumentError("knots must be strictly increasing, got $(knots)"))
            end
        end
        return new{K, K1, T}(knots, slopes, intercepts)
    end
end

function PiecewiseLinear(
        knots::NTuple{K, Real},
        slopes::NTuple{K1, Real},
        intercepts::NTuple{K1, Real},
    ) where {K, K1}
    T = float(promote_type(map(typeof, knots)..., map(typeof, slopes)..., map(typeof, intercepts)...))
    return PiecewiseLinear{K, K1, T}(
        map(Base.Fix1(convert, T), knots),
        map(Base.Fix1(convert, T), slopes),
        map(Base.Fix1(convert, T), intercepts),
    )
end

function PiecewiseLinear(
        knots::NTuple{K, Real},
        slopes::NTuple{K1, Real};
        x0::Real = 0.0,
        y0::Real = 0.0,
    ) where {K, K1}
    K >= 1 || throw(ArgumentError("`PiecewiseLinear` requires at least one knot"))
    K1 == K + 1 || throw(ArgumentError("expected $(K + 1) slopes for $K knots, got $K1"))
    T = float(promote_type(map(typeof, knots)..., map(typeof, slopes)..., typeof(x0), typeof(y0)))
    ks = map(Base.Fix1(convert, T), knots)
    ss = map(Base.Fix1(convert, T), slopes)
    raw_b = Vector{T}(undef, K1)
    raw_b[1] = zero(T)
    @inbounds for k in 1:K
        raw_b[k + 1] = raw_b[k] + (ss[k] - ss[k + 1]) * ks[k]
    end
    x0_t = convert(T, x0)
    idx = 1
    @inbounds for k in 1:K
        idx += ifelse(x0_t >= ks[k], 1, 0)
    end
    shift = convert(T, y0) - (ss[idx] * x0_t + raw_b[idx])
    bs = ntuple(j -> raw_b[j] + shift, Val(K1))
    return PiecewiseLinear{K, K1, T}(ks, ss, bs)
end

function PiecewiseLinear(knots::AbstractVector{<:Real}, slopes::AbstractVector{<:Real}; kwargs...)
    return PiecewiseLinear(Tuple(knots), Tuple(slopes); kwargs...)
end

"""
    LeakyReLU(a, b = 1.0)

Construct a `PiecewiseLinear` leaky ReLU with slope `a` on ``(-\\infty, 0)`` and slope `b` on
``[0, \\infty)``, anchored at ``f(0) = 0``.
"""
function LeakyReLU(a::Real, b::Real = 1.0)
    T = float(promote_type(typeof(a), typeof(b)))
    return PiecewiseLinear{1, 2, T}((zero(T),), (convert(T, a), convert(T, b)), (zero(T), zero(T)))
end

@inline function (f::PiecewiseLinear{K, K1})(x::Real) where {K, K1}
    idx = 1
    @inbounds for k in 1:K
        idx += ifelse(x >= f.knots[k], 1, 0)
    end
    return @inbounds f.slopes[idx] * x + f.intercepts[idx]
end

"""
    is_strictly_monotone(f::PiecewiseLinear) -> Bool

Return `true` when every segment of `f` has strictly positive slope or every segment has strictly
negative slope, so that `f` is a bijection ``\\mathbb{R} \\to \\mathbb{R}``.
"""
@inline function is_strictly_monotone(f::PiecewiseLinear)
    return all(>(zero(eltype(f.slopes))), f.slopes) || all(<(zero(eltype(f.slopes))), f.slopes)
end

"""
    pwl_inverse(f::PiecewiseLinear) -> PiecewiseLinear

Return the exact inverse `PiecewiseLinear` of a strictly monotone `PiecewiseLinear`.
"""
function pwl_inverse(f::PiecewiseLinear{K, K1, T}) where {K, K1, T}
    inc = all(>(zero(T)), f.slopes)
    dec = !inc && all(<(zero(T)), f.slopes)
    (inc || dec) || throw(ArgumentError("`PiecewiseLinear` with slopes $(f.slopes) is not strictly monotone and has no inverse"))
    if inc
        inv_knots = ntuple(k -> f.slopes[k] * f.knots[k] + f.intercepts[k], Val(K))
        inv_slopes = ntuple(j -> inv(f.slopes[j]), Val(K1))
        inv_intercepts = ntuple(j -> -f.intercepts[j] / f.slopes[j], Val(K1))
        return PiecewiseLinear{K, K1, T}(inv_knots, inv_slopes, inv_intercepts)
    else
        inv_knots = ntuple(k -> (m = K + 1 - k; f.slopes[m] * f.knots[m] + f.intercepts[m]), Val(K))
        inv_slopes = ntuple(j -> inv(f.slopes[K1 + 1 - j]), Val(K1))
        inv_intercepts = ntuple(j -> (m = K1 + 1 - j; -f.intercepts[m] / f.slopes[m]), Val(K1))
        return PiecewiseLinear{K, K1, T}(inv_knots, inv_slopes, inv_intercepts)
    end
end
