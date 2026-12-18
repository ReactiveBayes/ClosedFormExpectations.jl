# [Expression Types](@id lib-expressions)

The package defines an `Expression` abstract type and several concrete expression types that can be used as the integrand `f` in `BayesBase.expectation(ClosedFormExpectation(), f, q)`. These types support function composition via the `∘` operator.

## [ExpLogSquare](@id lib-explogs)

```@docs
ExpLogSquare
```

Represents the function:

```math
\text{ExpLogSquare}(\mu, \sigma)(x) = \exp\left(-\frac{(\log x - \mu)^2}{2\sigma^2}\right)
```

Typically used in composed form with `log`:

```julia
# Computes E_q[-(log x - μ)² / (2σ²)]
BayesBase.expectation(ClosedFormExpectation(), log ∘ ExpLogSquare(μ, σ), q)
```

## [Square](@id lib-square)

```@docs
Square
```

Represents ``x^2``. Typically used composed with `log` to compute expectations of ``(\log x)^2``:

```julia
# Computes E_q[(log x)²]
BayesBase.expectation(ClosedFormExpectation(), Square() ∘ log, q)
```

## [Power](@id lib-power)

```@docs
Power
```

Represents ``x^N`` for compile-time constant ``N``. Used composed with `log`:

```julia
# Computes E_q[(log x)³]
BayesBase.expectation(ClosedFormExpectation(), Power(Val(3)) ∘ log, q)
```

## [Abs](@id lib-abs)

```@docs
Abs
```

Represents the absolute value function ``|x|``:

```julia
# Computes E_q[|x|] where q is Normal
BayesBase.expectation(ClosedFormExpectation(), Abs(), Normal(0, 1))
```

## [Probit](@id lib-probit)

```@docs
ClosedFormExpectations.Probit
```

Represents the probit function ``\Phi(a x + b)`` (or ``\Phi(\mathbf{w}^\top \mathbf{x} + b)`` for a weight vector ``\mathbf{w}``):

```julia
# Computes E_q[Φ(1.5x - 0.3)] where q is Normal
BayesBase.expectation(ClosedFormExpectation(), ClosedFormExpectations.Probit(1.5, -0.3), Normal(0, 1))

# Computes E_q[Φ(wᵀx + b)] where q is MvNormal
BayesBase.expectation(ClosedFormExpectation(), ClosedFormExpectations.Probit([0.5, -1.0], 0.2), MvNormal(zeros(2), [1.0 0.0; 0.0 1.0]))
```

## [GELU](@id lib-gelu)

```@docs
ClosedFormExpectations.GELU
```

Represents the exact Gaussian Error Linear Unit ``x \Phi(x)``:

```julia
# Computes E_q[x Φ(x)] where q is Normal
BayesBase.expectation(ClosedFormExpectation(), ClosedFormExpectations.GELU(), Normal(0, 1))
```

## [Affine](@id lib-affine)

```@docs
ClosedFormExpectations.Affine
```

Represents the affine function ``a x + b`` (or ``\mathbf{w}^\top \mathbf{x} + b`` for a weight vector ``\mathbf{w}``). It is composed with another integrand, and the composition has a closed form under a normal wherever that integrand has one under a univariate normal:

```julia
import ClosedFormExpectations: Affine

# Computes E_q[sin(2x + 0.5)] where q is Normal
BayesBase.expectation(ClosedFormExpectation(), sin ∘ Affine(2.0, 0.5), Normal(0, 1))

# The moment generating function E_q[exp(t x)], here at t = -0.7
BayesBase.expectation(ClosedFormExpectation(), exp ∘ Affine(-0.7), Normal(0, 1))

# Computes E_q[|wᵀx + b|] where q is MvNormal
BayesBase.expectation(ClosedFormExpectation(), Abs() ∘ Affine([0.5, -1.0], 0.2), MvNormal(zeros(2), [1.0 0.0; 0.0 1.0]))

# Its gradient with respect to the mean and the covariance
BayesBase.expectation_gradient(ClosedFormExpectation(), Abs() ∘ Affine([0.5, -1.0], 0.2), MvNormalMeanCovariance(zeros(2), [1.0 0.0; 0.0 1.0]))
```

## [PiecewiseLinear](@id lib-piecewiselinear)

```@docs
PiecewiseLinear
LeakyReLU
ClosedFormExpectations.is_strictly_monotone
ClosedFormExpectations.pwl_inverse
```

`PiecewiseLinear` subtypes `Function`, so it can be used directly as a deterministic activation node (for example `h := act(z)` in RxInfer). When all slopes have the same nonzero sign, it is a bijection ``\mathbb{R} \to \mathbb{R}`` with an exact `PiecewiseLinear` inverse; loading [InverseFunctions.jl](https://github.com/JuliaMath/InverseFunctions.jl) registers `InverseFunctions.inverse` via the [InverseFunctions extension](@ref ext-inversefunctions).

```julia
using ClosedFormExpectations, BayesBase, Distributions

# Leaky ReLU with slopes (0.35, 1.0)
lrelu = LeakyReLU(0.35, 1.0)
BayesBase.expectation(ClosedFormExpectation(), lrelu, Normal(0.3, 0.8))
BayesBase.expectation_gradient(ClosedFormExpectation(), lrelu, Normal(0.3, 0.8))

# 3-segment piecewise-linear spline with knots at -0.3 and 0.3
pwl3 = PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0))
BayesBase.expectation(ClosedFormExpectation(), pwl3, Normal(0.3, 0.8))
```

## [PiecewiseQuadraticKernel](@id lib-piecewisequadratickernel)

```@docs
PiecewiseQuadraticKernel
ClosedFormExpectations.pwl_pullback_kernel
ClosedFormExpectations.pwl_pushforward_kernel
```

Represents an unnormalised piecewise-quadratic log-density ``c_{2,j} x^2 + c_{1,j} x + c_{0,j}`` over intervals separated by knots ``t_1 < \dots < t_K``, with optional discontinuity jumps at the knots. Both the pullback ``\xi f(x) - \tfrac{w}{2} f(x)^2`` and the pushforward ``\xi f^{-1}(y) - \tfrac{w}{2} f^{-1}(y)^2 + \log|(f^{-1})'(y)|`` of a Gaussian message ``(\xi, w)`` through a [`PiecewiseLinear`](@ref) function take this form:

```julia
using ClosedFormExpectations, BayesBase, Distributions
using ClosedFormExpectations: pwl_pullback_kernel, pwl_pushforward_kernel

pwl3 = PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0))
k_back = pwl_pullback_kernel(pwl3, 0.6, 1.5)
k_fwd  = pwl_pushforward_kernel(pwl3, 0.6, 1.5)

BayesBase.expectation_gradient(ClosedFormExpectation(), k_back, Normal(0.2, 0.9))
BayesBase.expectation_gradient(ClosedFormExpectation(), k_fwd, Normal(0.2, 0.9))
```

## [Product](@id lib-product)

```@docs
Product
```

Represents a product of multiple expressions. When composed with `log`, the logarithm of the product decomposes into a sum:

```math
\mathbb{E}_q[\log(f_1 \cdot f_2 \cdots f_n)] = \sum_i \mathbb{E}_q[\log f_i]
```

## [Standalone Functions](@id lib-standalone-functions)

### `xlog2x`

```@docs
xlog2x
```

Computes ``x (\log x)^2`` with proper handling of ``x = 0``.

### `exp`, `sin`, `cos`, `sinh` and `cosh`

The functions of Base are integrands as they are, with closed forms under a [normal](@ref lib-normal):

```julia
# Computes E_q[sin(x)] where q is Normal
BayesBase.expectation(ClosedFormExpectation(), sin, Normal(0.3, 0.8))
```

### `xlogx`

The package also uses `xlogx` from [LogExpFunctions.jl](https://github.com/JuliaStats/LogExpFunctions.jl), which computes ``x \log x``.
