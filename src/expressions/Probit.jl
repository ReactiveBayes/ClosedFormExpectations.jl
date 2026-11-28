export Probit

import Distributions: Normal, cdf
using LinearAlgebra: dot

"""
    Probit(a, b)
    Probit()

Expression type representing the probit function ``\\Phi(a x + b)`` for scalar ``a, b``
(default ``a = 1, b = 0``), or ``\\Phi(\\mathbf{w}^\\top \\mathbf{x} + b)`` for a weight vector
``\\mathbf{w}``.
"""
struct Probit{A, B <: Real} <: Expression
    a::A
    b::B
end

Probit() = Probit(1.0, 0.0)

function Probit(a::Real, b::Real)
    T = float(promote_type(typeof(a), typeof(b)))
    return Probit{T, T}(convert(T, a), convert(T, b))
end

function Probit(w::AbstractVector{<:Real}, b::Real)
    T = float(promote_type(eltype(w), typeof(b)))
    w_conv = convert(AbstractVector{T}, w)
    return Probit{typeof(w_conv), T}(w_conv, convert(T, b))
end

(f::Probit{<:Real})(x::Real) = cdf(Normal(), f.a * x + f.b)
(f::Probit{<:AbstractVector})(x::AbstractVector) = cdf(Normal(), dot(f.a, x) + f.b)
