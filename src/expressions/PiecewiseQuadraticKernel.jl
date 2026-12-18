export PiecewiseQuadraticKernel

"""
    PiecewiseQuadraticKernel(knots, c2, c1, c0)
    PiecewiseQuadraticKernel(knots, c2_0, c1_0, c0_0, Δc2, Δc1, Δc0, Δval)

An unnormalised piecewise-quadratic log-density integrand with ``K`` strictly increasing knots
``t_1 < \\dots < t_K``:

```math
\\ell(x) = c_{2,0} x^2 + c_{1,0} x + c_{0,0}
         + \\sum_{k=1}^{K} \\bigl(\\Delta c_{2,k} x^2 + \\Delta c_{1,k} x + \\Delta c_{0,k}\\bigr)\\,\\mathbf{1}_{x \\ge t_k}.
```

Both the pullback ``\\ell_{\\mathrm{back}}(x) = \\xi f(x) - \\tfrac{w}{2} f(x)^2`` and the
pushforward ``\\ell_{\\mathrm{fwd}}(y) = \\xi f^{-1}(y) - \\tfrac{w}{2} f^{-1}(y)^2 + \\log|(f^{-1})'(y)|``
of a Gaussian message ``(\\xi, w)`` through a [`PiecewiseLinear`](@ref) function ``f`` take this
form. `Δval[k]` stores the exact discontinuity jump ``\\ell(t_k^+) - \\ell(t_k^-)`` (identically zero
for pullbacks and ``\\log|s_{k-1}/s_k|`` for pushforwards), avoiding catastrophic cancellation in
expectation gradients when ``\\sigma`` is small.
"""
struct PiecewiseQuadraticKernel{K, T <: Real}
    knots::NTuple{K, T}
    c2_0::T
    c1_0::T
    c0_0::T
    Δc2::NTuple{K, T}
    Δc1::NTuple{K, T}
    Δc0::NTuple{K, T}
    Δval::NTuple{K, T}
    function PiecewiseQuadraticKernel{K, T}(
            knots::NTuple{K, T},
            c2_0::T,
            c1_0::T,
            c0_0::T,
            Δc2::NTuple{K, T},
            Δc1::NTuple{K, T},
            Δc0::NTuple{K, T},
            Δval::NTuple{K, T},
        ) where {K, T <: Real}
        K >= 1 || throw(ArgumentError("`PiecewiseQuadraticKernel` requires at least one knot"))
        for k in 1:K
            isfinite(knots[k]) || throw(ArgumentError("knots must be finite, got $(knots[k])"))
            if k > 1 && !(knots[k] > knots[k - 1])
                throw(ArgumentError("knots must be strictly increasing, got $(knots)"))
            end
        end
        return new{K, T}(knots, c2_0, c1_0, c0_0, Δc2, Δc1, Δc0, Δval)
    end
end

function PiecewiseQuadraticKernel(
        knots::NTuple{K, Real},
        c2::NTuple{K1, Real},
        c1::NTuple{K1, Real},
        c0::NTuple{K1, Real};
        Δval = nothing,
    ) where {K, K1}
    K1 == K + 1 || throw(ArgumentError("expected $(K + 1) coefficients for $K knots, got $K1"))
    T = float(promote_type(
        map(typeof, knots)..., map(typeof, c2)..., map(typeof, c1)..., map(typeof, c0)...,
        isnothing(Δval) ? Float64 : promote_type(map(typeof, Δval)...),
    ))
    ks = map(Base.Fix1(convert, T), knots)
    c2t = map(Base.Fix1(convert, T), c2)
    c1t = map(Base.Fix1(convert, T), c1)
    c0t = map(Base.Fix1(convert, T), c0)
    dc2 = ntuple(k -> c2t[k + 1] - c2t[k], Val(K))
    dc1 = ntuple(k -> c1t[k + 1] - c1t[k], Val(K))
    dc0 = ntuple(k -> c0t[k + 1] - c0t[k], Val(K))
    dv = isnothing(Δval) ?
        ntuple(k -> (dc2[k] * ks[k] + dc1[k]) * ks[k] + dc0[k], Val(K)) :
        map(Base.Fix1(convert, T), Δval)
    return PiecewiseQuadraticKernel{K, T}(ks, c2t[1], c1t[1], c0t[1], dc2, dc1, dc0, dv)
end

@inline function (ℓ::PiecewiseQuadraticKernel{K})(x::Real) where {K}
    c2, c1, c0 = ℓ.c2_0, ℓ.c1_0, ℓ.c0_0
    @inbounds for k in 1:K
        if x >= ℓ.knots[k]
            c2 += ℓ.Δc2[k]
            c1 += ℓ.Δc1[k]
            c0 += ℓ.Δc0[k]
        end
    end
    return (c2 * x + c1) * x + c0
end

"""
    pwl_pullback_kernel(f::PiecewiseLinear, ξ, w, c0_offset = 0.0) -> PiecewiseQuadraticKernel

Construct the exact [`PiecewiseQuadraticKernel`](@ref) representing the pulled-back Gaussian
log-density ``\\ell(x) = \\xi f(x) - \\tfrac{w}{2} f(x)^2 + c_0`` through `f`.
"""
function pwl_pullback_kernel(
        f::PiecewiseLinear{K, K1, Tf},
        ξ::Real,
        w::Real,
        c0_offset::Real = zero(Tf),
    ) where {K, K1, Tf}
    T = float(promote_type(Tf, typeof(ξ), typeof(w), typeof(c0_offset)))
    ξt, wt, off = convert(T, ξ), convert(T, w), convert(T, c0_offset)
    half_w = wt / 2
    ks = map(Base.Fix1(convert, T), f.knots)
    c2 = ntuple(j -> (s = convert(T, f.slopes[j]); -half_w * s * s), Val(K1))
    c1 = ntuple(j -> (s = convert(T, f.slopes[j]); b = convert(T, f.intercepts[j]); s * (ξt - wt * b)), Val(K1))
    c0 = ntuple(j -> (b = convert(T, f.intercepts[j]); ξt * b - half_w * b * b + off), Val(K1))
    dc2 = ntuple(k -> c2[k + 1] - c2[k], Val(K))
    dc1 = ntuple(k -> c1[k + 1] - c1[k], Val(K))
    dc0 = ntuple(k -> c0[k + 1] - c0[k], Val(K))
    dv = ntuple(_ -> zero(T), Val(K))
    return PiecewiseQuadraticKernel{K, T}(ks, c2[1], c1[1], c0[1], dc2, dc1, dc0, dv)
end

"""
    pwl_pushforward_kernel(f::PiecewiseLinear, ξ, w, c0_offset = 0.0) -> PiecewiseQuadraticKernel

Construct the exact [`PiecewiseQuadraticKernel`](@ref) representing the pushed-forward Gaussian
log-density ``\\ell(y) = \\xi g(y) - \\tfrac{w}{2} g(y)^2 + \\log|g'(y)| + c_0`` through a strictly
monotone `f`, where ``g = f^{-1}``.
"""
function pwl_pushforward_kernel(
        f::PiecewiseLinear{K, K1, Tf},
        ξ::Real,
        w::Real,
        c0_offset::Real = zero(Tf),
    ) where {K, K1, Tf}
    g = pwl_inverse(f)
    T = float(promote_type(Tf, typeof(ξ), typeof(w), typeof(c0_offset)))
    ξt, wt, off = convert(T, ξ), convert(T, w), convert(T, c0_offset)
    half_w = wt / 2
    ks = map(Base.Fix1(convert, T), g.knots)
    c2 = ntuple(j -> (s = convert(T, g.slopes[j]); -half_w * s * s), Val(K1))
    c1 = ntuple(j -> (s = convert(T, g.slopes[j]); b = convert(T, g.intercepts[j]); s * (ξt - wt * b)), Val(K1))
    c0 = ntuple(j -> (s = convert(T, g.slopes[j]); b = convert(T, g.intercepts[j]); ξt * b - half_w * b * b + log(abs(s)) + off), Val(K1))
    dc2 = ntuple(k -> c2[k + 1] - c2[k], Val(K))
    dc1 = ntuple(k -> c1[k + 1] - c1[k], Val(K))
    dc0 = ntuple(k -> c0[k + 1] - c0[k], Val(K))
    dv = ntuple(k -> log(abs(convert(T, g.slopes[k + 1]) / convert(T, g.slopes[k]))), Val(K))
    return PiecewiseQuadraticKernel{K, T}(ks, c2[1], c1[1], c0[1], dc2, dc1, dc0, dv)
end
