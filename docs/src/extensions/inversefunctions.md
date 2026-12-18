# [InverseFunctions Extension](@id ext-inversefunctions)

The `ClosedFormExpectationsInverseFunctionsExt` extension is loaded when
[InverseFunctions.jl](https://github.com/JuliaMath/InverseFunctions.jl) is loaded. It defines
`InverseFunctions.inverse` for [`PiecewiseLinear`](@ref):

- When every segment of `f::PiecewiseLinear` has strictly positive slope or every segment has
  strictly negative slope (`ClosedFormExpectations.is_strictly_monotone(f)`), `inverse(f)` returns
  the exact inverse `PiecewiseLinear` (`ClosedFormExpectations.pwl_inverse(f)`).
- Otherwise, `inverse(f)` returns `InverseFunctions.NoInverse(f)`.

```julia
using ClosedFormExpectations, InverseFunctions

pwl3 = PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0))
inv_pwl3 = inverse(pwl3)
inv_pwl3(pwl3(0.42)) ≈ 0.42   # true
```
