# Changelog

All notable changes to ClosedFormExpectations.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0]

### Added

- `PiecewiseLinear(knots, slopes; x0 = 0.0, y0 = 0.0)` and `LeakyReLU(a, b = 1.0)`, continuous
  piecewise-linear functions on the real line (subtyping `Function` so they can be used directly
  as deterministic nodes). Both have closed-form expectations and gradients under a univariate
  Normal (and, composed with `Affine`, under a multivariate Normal). When all slopes have the same
  nonzero sign, `is_strictly_monotone` is `true` and `pwl_inverse` returns the exact
  `PiecewiseLinear` inverse.
- `PiecewiseQuadraticKernel`, an unnormalised piecewise-quadratic log-density
  `c₂ x² + c₁ x + c₀` on intervals between knots with optional step jumps at the knots, with a
  closed-form expectation and gradient under a univariate Normal (and its `NormalMeanVariance` and
  exponential family forms). The helpers `pwl_pullback_kernel(f, ξ, w)` and
  `pwl_pushforward_kernel(f, ξ, w)` construct the pulled-back Gaussian log-density
  `ξ f(x) - (w / 2) f(x)²` and the pushed-forward Gaussian log-density
  `ξ f⁻¹(y) - (w / 2) f⁻¹(y)² + log|(f⁻¹)'(y)|` for any real natural parameters `ξ` and `w`
  (proper or improper `w ≤ 0`).
- `ClosedFormExpectationsInverseFunctionsExt`, a weak-dependency extension for
  `InverseFunctions.jl` that defines `InverseFunctions.inverse` for `PiecewiseLinear`, returning
  `pwl_inverse(f)` when `f` is strictly monotone and `InverseFunctions.NoInverse(f)` otherwise.

## [1.2.0]

### Added

- Closed-form expectations and gradients of `exp`, `sin`, `cos`, `sinh` and `cosh` under a
  univariate Normal, from its moment generating function.
- `Affine(a, b)`, the function `a x + b`, or `wᵀx + b` for a vector `a`. The composition
  `f ∘ Affine(a, b)` has an expectation under a univariate Normal, and with a vector under a
  multivariate Normal, wherever `f` has one under a univariate Normal, since an affine function of
  a normal variable is normal. Its gradient follows by the chain rule, under a `Normal`, a
  `NormalMeanVariance`, a `MvNormalMeanCovariance` and the exponential family forms of the last
  two. `Affine` is not exported.

## [1.1.0]

### Added

- `LogNormalKernel(ξ, w)`, the unnormalised log-density `(ξ - 1) log x - (w / 2) (log x)²` of a
  `LogNormal` in Gaussian natural parameters for any real `ξ` and `w` (including improper `w ≤ 0`),
  with closed-form expectations and gradients under `Gamma` (and its exponential family form) and
  `Exponential`, and closed-form expectation under `LogNormal`.
- `Probit(a, b)`, the integrand `Φ(a x + b)`, with a closed-form expectation and gradient under a
  univariate Normal, and, for a vector `a`, under a multivariate Normal.
- `GELU()`, the integrand `x Φ(x)`, with a closed-form expectation and gradient under a univariate
  Normal.

## [1.0.1]

### Fixed

- The repository moved to the ReactiveBayes organization. The documentation now deploys to
  <https://reactivebayes.github.io/ClosedFormExpectations.jl>, and the README and the contributing
  page link to the new repository. The 1.0.0 documentation was never built, so this release also
  publishes the stable documentation.

## [1.0.0]

The package now computes through the expectation protocol of BayesBase 1.7, with
`ClosedFormExpectation()` as a backend. The table "Migrating from 0.4" in the API reference lists
the replacements.

### Changed

- **Breaking:** `mean(ClosedFormExpectation(), f, q)` is replaced by
  `BayesBase.expectation(ClosedFormExpectation(), f, q)`, and `mean` is no longer exported.
- **Breaking:** the Williams product `mean(ClosedWilliamsProduct(), f, q)` is replaced by the
  gradient of the expectation, `BayesBase.expectation_gradient(ClosedFormExpectation(), f, q)`, in
  the same parametrization. `ClosedWilliamsProduct` is removed.
- **Breaking:** `ClosedWilliamsProduct(EnzymeBackend())` is replaced by a separate backend,
  `ClosedFormAD(AutoEnzyme())`, with `AutoEnzyme` from ADTypes.jl and Enzyme.jl loaded. The
  `EnzymeBackend`, `EnzymeForward` and `EnzymeReverse` types are removed: the mode is
  `AutoEnzyme(mode = Enzyme.Forward)`. `ClosedFormAD` computes gradients only under univariate
  exponential family forms, and is meant to follow `ClosedFormExpectation()` in a router, so that
  the hand-written formulas are used where they exist.
- **Breaking:** the `Logpdf` wrapper is removed. The integrand of `E_q[log p]` is
  `Base.Fix1(logpdf, p)`, and a distribution is no longer accepted as an integrand.
- **Breaking:** the gradients under an `Exponential` are vectors of length one instead of numbers.
- **Breaking:** the closed forms for a univariate Normal `q` are declared for the univariate normal
  family only. Before, they were also reached under multivariate normals, where they failed.
- Every closed form is defined with BayesBase's `@supports_expectation` or
  `@supports_expectation_gradient`, so `BayesBase.supports_expectation` and
  `BayesBase.supports_expectation_gradient` say exactly which pairs have one. A test checks that
  every closed form declares its support.

### Added

- `ClosedFormExpectation()` is a backend of BayesBase's expectation protocol, labelled exact and
  registered when the package is loaded, so `BayesBase.ExpectationDynamicRouter()` chooses it for
  its pairs. An `ExponentialFamilyDistribution` is converted to its standard form for the
  expectation, as before. A `GammaShapeRate` is now converted to a `Gamma`, so the closed forms
  under a `Gamma` also hold under it; in 0.4 these calls failed.
- The gradients take `Base.Fix1(logpdf, p)` integrands, like the expectations.
- `ClosedFormAD(ad)`, a backend that differentiates a closed-form expectation with automatic
  differentiation. With Enzyme.jl loaded, `ClosedFormAD(AutoEnzyme())` replaces
  `ClosedWilliamsProduct(EnzymeBackend())`.
- `LogGammaKernel(α, β)`, the unnormalised log-density `βx − eˣ/α` of a `LogGamma` for any real
  `β`, with a closed-form expectation and gradient under a univariate Normal. A Gamma message
  pulled back through `exp`, such as the message of a Poisson count of zero, is one, while a
  `LogGamma` with `β ≤ 0` is not a distribution.
- `log ∘ Product(...)` can be evaluated at a point, so numerical backends can compute it where
  there is no closed form.
- ADTypes.jl is a new dependency.
- Routers of the protocol compute a gradient in closed form where the package has one, and with
  a numerical backend otherwise.
- BayesBase 1.7 is required.

### Fixed

- The gradients under the exponential family forms of a `NormalMeanVariance` and a `Gamma`, and
  under a `NormalMeanVariance`, keep the element type of `q`: a `Float32` `q` no longer gives a
  `Float64` gradient.
