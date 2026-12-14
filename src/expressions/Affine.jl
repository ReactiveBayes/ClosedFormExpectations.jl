using LinearAlgebra: dot

"""
    Affine(a, b)
    Affine(a)

Expression type representing the affine function ``a x + b`` for scalar ``a, b``, or
``\\mathbf{w}^\\top \\mathbf{x} + b`` for a weight vector ``\\mathbf{w}`` (default ``b = 0``).

It is meant to be composed with another integrand: `f ∘ Affine(a, b)` is ``f(a x + b)``. An affine
function of a normal variable is normal, so the composition has a closed-form expectation under a
normal wherever `f` has one under a univariate normal.
"""
struct Affine{A, B <: Real} <: Expression
    a::A
    b::B
end

Affine(a) = Affine(a, false)

function Affine(a::Real, b::Real)
    T = float(promote_type(typeof(a), typeof(b)))
    return Affine{T, T}(convert(T, a), convert(T, b))
end

function Affine(w::AbstractVector{<:Real}, b::Real)
    T = float(promote_type(eltype(w), typeof(b)))
    w_conv = convert(AbstractVector{T}, w)
    return Affine{typeof(w_conv), T}(w_conv, convert(T, b))
end

(f::Affine{<:Real})(x::Real) = f.a * x + f.b
(f::Affine{<:AbstractVector})(x::AbstractVector) = dot(f.a, x) + f.b
