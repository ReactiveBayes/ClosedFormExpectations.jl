export ShiftedReLU

"""
    ShiftedReLU(k)
    ShiftedReLU()

Expression type representing the shifted ReLU (call-option payoff) function
``\\max(0, x - k)`` with default shift ``k = 0``.
"""
struct ShiftedReLU{T <: Real} <: Expression
    k::T
    ShiftedReLU{T}(k::T) where {T <: Real} = new{T}(k)
end

ShiftedReLU() = ShiftedReLU(0.0)

function ShiftedReLU(k::Real)
    T = float(typeof(k))
    return ShiftedReLU{T}(convert(T, k))
end

(f::ShiftedReLU)(x::Real) = max(zero(x), x - f.k)
