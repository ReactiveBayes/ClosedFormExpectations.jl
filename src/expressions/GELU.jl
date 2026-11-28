export GELU

import Distributions: Normal, cdf

"""
    GELU()

Expression type representing the exact Gaussian Error Linear Unit ``x \\Phi(x)``.
"""
struct GELU <: Expression end

(::GELU)(x::Real) = x * cdf(Normal(), x)
