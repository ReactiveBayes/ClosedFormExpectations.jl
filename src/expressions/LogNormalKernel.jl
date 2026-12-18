export LogNormalKernel

"""
    LogNormalKernel(ξ, w)

The unnormalised log-density of a `LogNormal` distribution in Gaussian natural parameters
`(ξ, w)` (weighted mean and precision of `log x`), as an integrand:

```math
f(x) = (\\xi - 1) \\log x - \\frac{w}{2} (\\log x)^2, \\quad \\xi, w \\in \\mathbb{R}, \\; x > 0.
```

For ``w > 0`` it differs from `Base.Fix1(logpdf, LogNormal(ξ / w, 1 / √w))` by the constant
``\\frac{1}{2}(\\xi^2 / w - \\log w + \\log 2\\pi)``. For ``w \\le 0`` the density ``e^{f}`` cannot
be normalised, so there is no `LogNormal` distribution, but `f` is still a log-message: a Gaussian
site ``\\exp(\\xi z - \\frac{w}{2} z^2)`` (proper or improper) pushed forward through ``x = e^z``
has log-density `LogNormalKernel(ξ, w)`. Under a `Gamma` or `Exponential` belief its expectation
and gradient have closed forms for any real ``\\xi`` and ``w``.
"""
struct LogNormalKernel{T <: Real}
    ξ::T
    w::T
    LogNormalKernel{T}(ξ::T, w::T) where {T <: Real} = new{T}(ξ, w)
end

function LogNormalKernel(ξ::Real, w::Real)
    T = float(promote_type(typeof(ξ), typeof(w)))
    return LogNormalKernel{T}(convert(T, ξ), convert(T, w))
end

Distributions.params(f::LogNormalKernel) = (f.ξ, f.w)

function (f::LogNormalKernel)(x)
    lx = log(x)
    return (f.ξ - one(f.ξ)) * lx - (f.w / 2) * lx^2
end
