# Changelog

SciOxide crates share one version and are released together.
Breaking changes increment the minor version before 1.0; compatible additions and fixes increment the patch version.

## [Unreleased]

- `scioxide-ad` adds `Tape::linearize_once` for recording an `FnOnce` callback and returning its auxiliary result with the linearization.
  The tape reuses `Buffers` for outputs and scratch and checks temporary storage against its byte limit.
- `scioxide-ad` adds `Linearization::vjp_block_into`, `vjp_block_with` and `AdjointWorkspace` for multiple vector–Jacobian products on a shared recording.
  Reverse Jacobians use block sweeps, and external rules can specialize `ExternalRule::pullback_block`.
  `AdjointWorkspace::ROWS` gives the maximum block width and `reserved_bytes()` reports retained workspace storage.
- `scioxide-ad` now compares estimated sweep counts in `JacobianMode::Auto` on tapes without a byte limit.
  A change of direction can affect rounding and which external rules run.
- `scioxide-special` adds fixed-width SIMD kernels for `erf`, `erfc`, `erfcinv`, the normal CDF and its quantile.
  The scalar and SIMD normal quantiles both return positive zero at the median.
- `scioxide-special` adds stable interval and log-interval probabilities, a deterministic bivariate normal CDF and a Gaussian copula CDF.
  All four accept `ProbabilityOptions` in their detailed forms.
- `scioxide-ad` adds error functions, the standard normal density, CDF and quantile on `Real`, and derivatives of interval, bivariate normal and Gaussian copula probabilities.
  The interval rule retains narrow-bin curvature and supports infinite limits.
  The copula computes first and second partials directly in the marginal probabilities.
- `scioxide-random` and `scioxide-stats` use the shared normal interval calculations for the studentized range, Dunnett comparisons and Gaussian KDE integration.
- `scioxide-core` adds real and complex scalar φ-functions through order six, batched real derivatives and a stable real logarithm of a ratio.
- `scioxide-ad` differentiates φ-functions and logarithmic ratios and exposes the total derivative order as `Real::ORDER`.
- Distributions, parabolic cylinder functions and statistics reuse the stable scalar kernels.
- `scioxide-ad` adds iterator-based extrema with equal weights at ties, mergeable compensated sums and horizontal lane summation.
- **Breaking change for 0.2.0** — `Real::try_map_scalar<E>` now accepts caller-defined errors and stops at the first failing lane.
  If a closure only returns `Ok` and the surrounding code leaves the error type unspecified, use `Ok::<_, SciOxideError>([value, first, second])` or call `map_scalar`.
- `scioxide-ad` accepts multivariate second-order rules evaluated per lane or supplied as base values.
- `scioxide-ad` adds fallible lane construction and implicit differentiation from a verified root and slope or a solution and Jacobian.

## [0.1.0]

Initial public release of the 19 SciOxide numerical computing crates.

- Shared scalar types, structured errors, tolerances, execution and workspaces.
- Dense and sparse linear algebra, geometry, special functions and polynomial methods.
- Fourier transforms, signal processing, probability, statistics and automatic differentiation.
- Interpolation, differentiation, root finding, integration, optimization and differential equations.
- Interval arithmetic and verified numerical methods.
- `std` and `no_std + alloc` support with no external normal or build dependencies.
- English and Japanese handbook with interactive Rust examples, published separately from the crate artifacts.

See the [README](https://github.com/kakune/scioxide#crates) for the crate catalog and the [handbook](https://kakune.github.io/scioxide/) for methods and examples.
