//! Automatic differentiation for `f32` and `f64` by number types.
//!
//! Write the function once against [`Real`], then choose the number. The same
//! generic code prices on plain floats, runs on SIMD [`Lanes`], carries tangents in
//! forward mode and records a [`Tape`] in reverse mode:
//!
//! | Number | Use |
//! |---|---|
//! | `f32`, `f64` | plain evaluation, debugging, unit tests |
//! | [`Lanes<S, W>`](Lanes) | `W` independent values per operation (SIMD) |
//! | [`Dual<V>`](Dual) | one directional derivative |
//! | [`MultiDual<V, N>`](MultiDual) | `N` directional derivatives at once |
//! | [`Jet<V, N>`](Jet) | normalized Taylor coefficients `cₖ = (1/k!)·dᵏ/dtᵏ` |
//! | [`Var<'t, V>`](Var) | reverse mode on a [`Tape`] |
//!
//! Every wrapper takes any inner number: `Dual<Lanes<f64, 8>>` is one tangent of
//! eight lanes, `Dual<Dual<f64>>` a second derivative, `Var<Dual<f64>>` forward
//! over reverse for Hessian-vector products.
//!
//! ```
//! use scioxide_ad::{Dual, Jet, Lanes, Real, Tape, Var};
//! use scioxide_core::ExecutionContext;
//!
//! fn model<R: Real>(x: R) -> R {
//!     (x * x).sin() + x.exp() * 0.5
//! }
//! let derivative = |x: f64| 2.0 * x * (x * x).cos() + x.exp() * 0.5;
//! assert_eq!(model(Lanes::<f64, 8>::splat(0.3)).lane(7), Some(model(0.3)));
//! assert!((model(Dual::variable(0.3)).derivative() - derivative(0.3)).abs() < 1e-15);
//! assert!((model(Jet::<f64, 3>::variable(0.3)).coefficients()[1] - derivative(0.3)).abs() < 1e-15);
//! let cx = ExecutionContext::sequential();
//! let mut g = [0.0];
//! Tape::<f64>::default().gradient_into(|x| Ok(model(x[0])), &[0.3], &mut g, cx)?;
//! let mut lanes = [Lanes::<f64, 8>::splat(0.0)];
//! Tape::default().gradient_into(|x| Ok(model(x[0])), &[Lanes::splat(0.3)], &mut lanes, cx)?;
//! let mut second = [Dual::new(0.0, 0.0)];
//! Tape::default().gradient_into(|x: &[Var<'_, Dual<f64>>]| Ok(model(x[0])), &[Dual::variable(0.3)], &mut second, cx)?;
//! assert_eq!((lanes[0].lane(0), second[0].value()), (Some(g[0]), g[0]));
//! # Ok::<(), scioxide_core::SciOxideError>(())
//! ```
//!
//! # Entry points
//!
//! - One-shot transforms: [`grad`], [`value_and_grad`], [`vjp`], [`jacobian`],
//!   [`hvp`], [`hessian`], [`sparse_jacobian`], [`sparse_hessian`] (reverse mode),
//!   [`jvp`] and [`jet`] (forward mode). They use default options and allocate
//!   their results.
//! - Reusable reverse mode: [`Tape::gradient_into`], [`Tape::linearize`] and the
//!   products of a [`Linearization`] (`vjp_into`, `vjp_block_into`,
//!   `vjp_block_with` with an [`AdjointWorkspace`], `jvp_into`, `jacobian_into`,
//!   structural patterns, sparse Jacobians, a [`JacobianOperator`]);
//!   `Tape<Dual<S>>` adds [`Tape::hvp_into`], sparse Hessians and a
//!   [`HessianOperator`].
//! - Batches: [`batch_mean`] and [`batch_mean_and_grad`] average a
//!   [`BatchFunction`] over the rows of a table in one call; [`BatchPlan`] sums or
//!   averages it over many independent items (Monte Carlo paths, per-point
//!   gradients, partially separable sums) with per-item inputs, `W` items per lane
//!   pack, with and without derivatives, sequentially or in parallel with identical
//!   results. Items come from any [`BatchData`] source: a slice, `Vec` or array
//!   table, or a closure through [`BatchDataFn`].
//! - Normal probabilities: [`Real::erf`], [`Real::erfc`], [`Real::erfcinv`],
//!   [`Real::normal_pdf`], [`Real::normal_cdf`], [`Real::normal_quantile`], [`normal_interval`],
//!   [`bivariate_normal_cdf`] and [`normal_copula_cdf`].
//! - Structured operations, valid for every number type: [`dot`], [`gemv_into`],
//!   [`gemm_into`], [`solve_into`], [`cholesky_into`], [`qr_into`],
//!   [`least_squares_into`], [`logsumexp`], [`softmax_into`], [`log_softmax_into`],
//!   [`implicit_solution_into`], [`differentiate_root`], [`differentiate_solution_into`]
//!   and [`checkpointed_loop`].
//! - Reductions: [`min_of`], [`max_of`], [`RealSum`] and [`Lanes::sum_lanes`].
//! - Caller rules through
//!   [`ExternalRule`], [`Real::map_scalar`], [`Real::map_scalars`],
//!   [`Real::from_second_order`] and [`Real::combine`].
//! - Complex values through [`ComplexElementary`].
//!
//! # Rules and conventions
//!
//! Values are IEEE 754 in a fixed operation order: no operation checks its
//! arguments, NaN and infinity propagate, and every wrapper takes its value from its
//! [`Primal`](Real::Primal), so a value never depends on the derivative mode.
//! `Dual`, `MultiDual` and `Var` apply the chain rule with the partials of each
//! function evaluated in `Primal` arithmetic, so nesting differentiates the
//! evaluated form. Where a form depends on the regime (`atan`, `tanh`, `asinh`,
//! `acosh`, `hypot`, `atan2`), both forms are evaluated and chosen with `select` on
//! base comparisons. The fourteen stable transforms (`softplus` … `tan_degrees`)
//! take their value from the `scioxide_core` kernels (NaN on a kernel error) and
//! their first and second derivatives from formulas evaluated in `f64`. The binary
//! [`Real::ln_ratio`], `logaddexp`, `xlogy`, `xlog1py` and `powm1` take their value from kernels too,
//! so a kernel error is NaN where IEEE arithmetic would give a limit:
//! `powm1(0, y < 0)`, `powm1(∞, 0)` and `logaddexp(∞, ∞)` are NaN. `Sum` of a
//! number type starts from `−0`, as `f64`'s does, so an empty `Iterator::sum` is
//! `−0`; the reductions of this crate ([`dot`], [`gemm_into`]) return `+0` for
//! empty input. `Jet`
//! computes coefficients by Taylor recurrences in `V` arithmetic; `atan2` and
//! `combine` retain coefficients through `c₁`, and `exprel`, `sinc`, `sincpi` and
//! [`Real::phi_function`] (positive orders), `map_scalar` and `map_scalars` through
//! `c₂`. Coefficients above those orders are NaN. [`implicit_solution_into`] builds its
//! result with `combine` too. [`differentiate_solution_into`] uses a supplied
//! Jacobian and supports all orders of the residual.
//!
//! **Products.** [`Real::azmul`] is the absolute-zero product: `a·b`, except that
//! an exactly zero operand gives `+0`. Tape sweeps use it for every update, and
//! `Dual` and `MultiDual` use it to apply every partial except those of `×`, scalar
//! factors (`x·c`, `x/c`, `to_degrees`, `to_radians`), `fract`, `exp`, `exp2`,
//! `exp_m1`, `sin`, `cos`, `sin_cos`, `sinh`, `cosh`, `tanh`, `atan` and `asinh`,
//! which use IEEE products. `Jet` uses IEEE products in its Taylor recurrences and
//! `azmul` in the kink rules of `abs`, `min`, `max` and `%`. Consequently
//! `sqrt(max(v, 0))` at `v < 0` has derivative `+0` in `Dual`, `MultiDual` and
//! reverse mode; its first `Jet` coefficient is NaN. In addition,
//! in the rules with IEEE products an infinite partial times an exactly zero tangent
//! is NaN in forward mode and `0` in a sweep. Products are a separate multiply and
//! add in chain-rule accumulation and Taylor recurrences. The scalar `sinc`
//! derivative kernels use explicitly fused products to recover rounding residuals;
//! the fused operation has the same semantics with and without hardware FMA.
//!
//! ## Normal probabilities
//!
//! The five rules in the table use binary64 arithmetic, including for binary32
//! lanes. [`scioxide_special::backend`] supplies fixed-width values. Near
//! zero, `erf` is evaluated directly. Each rule carries derivatives through
//! total order two as [`Real::map_scalar`] does. Write `q = f(x)` and let
//! `φ` be the standard normal density [`Real::normal_pdf`].
//!
//! | Function | `f′` | `f″` |
//! |---|---|---|
//! | [`Real::erf`] | `2 exp(−x²)/√π` | `−2x f′` |
//! | [`Real::erfc`] | `−2 exp(−x²)/√π` | `−2x f′` |
//! | [`Real::erfcinv`] | `−√π exp(q²)/2` | `2q f′²` |
//! | [`Real::normal_cdf`] | `φ(x)` | `−x f′` |
//! | [`Real::normal_quantile`] | `1/φ(q)` | `q f′²` |
//!
//! The density itself uses the elementary exponential with a passive
//! correction for rounding in the square. Its derivatives `−xφ(x)` and
//! `(x²−1)φ(x)` extend to higher orders by nesting or Taylor expansion.
//! The density and the five rules account for rounding in the Gaussian
//! exponent. [`normal_interval`] retains the low parts of the endpoints and
//! switches to hyperbolic functions when the densities nearly coincide.
//!
//! Invalid inputs give NaN in the affected lane. Both derivatives of an
//! inverse are NaN at its infinite endpoints. [`normal_interval`],
//! [`bivariate_normal_cdf`] and [`normal_copula_cdf`] evaluate partials in [`Real::Primal`] and use
//! [`Real::combine`], so nested derivatives propagate and `Jet` coefficients
//! above `c₁` are NaN. The usual product rules apply to undefined partials.
//!
//! ## Kinks
//!
//! Every number type uses the midpoint of the one-sided derivatives at a kink, and
//! kink rules select components instead of multiplying:
//!
//! | Function | Derivative | Kink |
//! |---|---|---|
//! | `abs` | `sign x`, 0 at 0 | `x = 0` |
//! | `min`, `max` | 1 for the returned operand, ½ each at a tie; 0 for a NaN operand | `a = b` |
//! | `min_of`, `max_of` | `1/k` for each of the `k` tied extrema | active extremum with `k > 1` |
//! | `floor`, `ceil`, `round`, `trunc`, `signum` | 0 | integers, half-integers (`round`), non-zero integers (`trunc`), 0 (`signum`) |
//! | `fract`, `%` | 1; `(1, −trunc(a/b))`, `(1, −(q − ½·sign q))` at `a/b = q` | `x` or `a/b` a non-zero integer |
//! | `hypot`, `atan2` | `(0, 0)` at the origin | the origin; for `atan2` also `a = 0`, `b < 0` |
//!
//! `select` and comparisons are not kinks. A tape counts one hit per operation and
//! lane in which an active argument sits on a kink; [`KinkPolicy::Error`] turns a non-zero count
//! into `DomainError` (argument `point`, reason `Undefined`) at the transform
//! boundary. Forward types apply the convention only, and so does the body of a
//! [`checkpointed_loop`], which runs on values while the loop is recorded.
//!
//! **Non-finite values.** Number types follow IEEE 754. Transforms take a
//! [`NonFinitePolicy`]: `Propagate` (the default) writes what was computed; `Error`
//! rejects a non-finite point before the function runs (`NonFinite`, origin
//! `Input`) and a non-finite value or derivative before anything is written (origin
//! `Output`).
//!
//! # Tapes
//!
//! A [`Tape`] holds vectors of `u64` statement words, full and scalar partials,
//! adjoints grouped by word and a call table. Unary and binary statements use one
//! word. For `combine` and extrema only active arguments count toward the arity.
//! Three or more require one word each plus two headers. `dot`, lane `gather`
//! and calls also use extended statements.
//! A transform builds a recorder on its stack with cell views of those vectors, so
//! operators on [`Var`] append statements through shared references; there is no
//! thread-local or global state. An operation whose operands are all passive
//! records nothing; `x ± c` keeps the slot of `x`; `−x`, `x·c` and `x/c` record a
//! unary statement with a constant partial; `x·y` records both operands as partials;
//! elementary functions record their partial, except `floor`, `ceil`, `round`,
//! `trunc` and `signum`, which return passive values and record nothing (their
//! kinks are still counted). `dot`, `combine`, `map_scalars` and extrema of
//! precomputed active values each record one statement. `select` and
//! `gather` return the chosen `Var` on scalar tapes and record nothing; on lane
//! tapes `select` records one statement when the lanes choose different sides and
//! `gather` one statement when an entry is active. `solve_into`,
//! `checkpointed_loop` and [`Var::external`] record one call statement. A reverse
//! sweep is one loop over the words from the end; a tangent sweep runs forward;
//! both call `context.check()` before and after a sweep and every 1,024 words,
//! and transforms and the products of
//! a [`Linearization`] call it on entry and before every sweep.
//!
//! [`Linearization::vjp_block_into`] propagates several cotangents in one
//! reverse sweep, reading each ordinary partial once and preserving the order
//! of additions within each product. [`Linearization::jacobian_into`] seeds
//! output rows in blocks in reverse mode. Calls skip rows with entirely zero
//! output adjoints, including all lanes and derivative components. Each active
//! block shares a transposed solve or checkpoint replay. For concurrent products
//! use [`Linearization::vjp_block_with`] with a workspace per worker.
//!
//! For a deterministic function, [`Tape::linearize`] counts any statements that
//! exceed capacity, grows the tape to the counted size and runs the function
//! again. This is also the strategy of [`Tape::gradient_into`], [`Tape::hvp_into`]
//! and reverse batches. Use [`Tape::linearize_once`] when a second invocation
//! would consume different inputs or repeat expensive work. Its `FnOnce`
//! callback writes outputs through [`Buffers`] and can return metadata alongside
//! the recording. It trades the second evaluation for temporary storage and a
//! linear copy of the excess statements, subject to [`TapeOptions::with_byte_limit`].
//!
//! Both strategies reuse the same columns and sweeps. Once the tape has room for
//! the recording, callback buffers and products, only structured operations
//! such as [`solve_into`], factorizations, implicit solutions and checkpointed
//! loops may need additional storage. Failed transforms leave outputs unchanged.
//! `Tape::default()` is `Tape::new(TapeOptions::new())`: the default policies and
//! no byte limit; [`TapeOptions`] sets the others.
//!
//! # Derivatives in solver callbacks
//!
//! A solver hook that takes `&self` or `Fn` keeps its tape in a `RefCell` and
//! calls [`Tape::gradient_into`], [`Tape::hvp_into`] on a `Tape<Dual<f64>>`, or
//! [`Tape::linearize`] followed by [`Linearization::jacobian_into`]; after the
//! first call the hook allocates nothing. A one-shot such as [`grad`] inside a hook
//! allocates a tape and runs the function twice per call. Forward mode ([`Dual`],
//! [`MultiDual`]) needs no tape. A solver calls the hook only if its derivative
//! options select that source.
//!
//! ```
//! use std::cell::RefCell;
//! use scioxide_ad::{Real, Tape};
//! use scioxide_core::{ExecutionContext, SciOxideError};
//!
//! fn rosenbrock<R: Real>(x: &[R]) -> R { (-x[0] + 1.0).powi(2) + (x[1] - x[0] * x[0]).powi(2) * 100.0 }
//! /// Stands in for a solver that asks a hook for gradients.
//! fn descend(hook: impl Fn(&[f64], &mut [f64]) -> Result<(), SciOxideError>) -> Result<[f64; 2], SciOxideError> {
//!     let (mut x, mut g) = ([0.5, 0.5], [0.0; 2]);
//!     for _ in 0..3 { hook(&x, &mut g)?; x = [x[0] - 1e-3 * g[0], x[1] - 1e-3 * g[1]]; }
//!     Ok(x)
//! }
//! let (tape, cx) = (RefCell::new(Tape::<f64>::default()), ExecutionContext::sequential_native());
//! let x = descend(|x, g| tape.borrow_mut().gradient_into(|x| Ok(rosenbrock(x)), x, g, cx).map(drop))?;
//! assert!(rosenbrock(&x) < rosenbrock(&[0.5, 0.5]));
//! # Ok::<(), SciOxideError>(())
//! ```
//!
//! # Accuracy
//!
//! - Values keep the envelopes of the `scioxide_core` elementary functions. The eight
//!   lane kernels (`exp`, `exp_m1`, `ln`, `ln_1p`, `sin`, `cos`, `tanh`, `powf`) are
//!   within 4 ulps and can differ from the scalar function in the last ulps.
//!   Operations built from those kernels, including [`Real::normal_pdf`], can
//!   inherit that difference. Results are identical for every lane width.
//! - Normal probability values follow the [special function accuracy
//!   table](scioxide_special#accuracy). On the binary64 reference grid,
//!   `φ`, `φ′` and `Φ′` for `|x| ≤ 37` and both [`normal_interval`] partials
//!   for centers 8 and 30 and half-widths from `2⁻⁶⁰` to 10.1 have relative
//!   error at most `8ε` for normal results, with `ε = 2⁻⁵²`. This excludes
//!   inverse derivatives, whose exponent amplifies errors in `q` in the tails.
//!   At centers 0.5, 2 and 8 with half-widths `2⁻⁶⁰` and `1e−16`, all four
//!   interval Hessian entries agree with the references within `32ε` relative.
//! - First partials of the elementary unary functions are within 64 ulps of the
//!   high-precision references (6 ulps for `log10` and `tanh` near their boundaries,
//!   2 ulps for the constant-scaled `log2`, `log10`, `exp2`); first and second
//!   derivatives of the stable transforms within 64 ulps.
//! - First partials of binary functions are within 64 ulps and second partials by
//!   nesting within 256 ulps, on points where the arguments, the value and the
//!   partials are zero or have magnitude in `[√MIN_POSITIVE, √MAX]`; outside that
//!   range plain IEEE evaluation can overflow or underflow.
//! - Taylor coefficients `cₖ` are within `64·ε·(k + 1)·g` plus the smallest
//!   subnormal of the reference, where `g` bounds the growth of the coefficients, on
//!   the same restricted points.
//!
//! # Costs of the design
//!
//! - Lanes vectorize for the target features of the build, which Rust fixes at
//!   compile time: AVX2 needs `-C target-cpu=x86-64-v3` (or `native`), and a default
//!   x86-64 build uses SSE2, about 1.2–1.7× slower on lane-heavy code.
//! - A scalar tape on large element-wise code costs tens of nanoseconds per element;
//!   batch such code over lanes or use forward mode.
//! - A Hessian records the function once per direction (or per color for a sparse
//!   Hessian).
//! - Every number type evaluates in plain IEEE arithmetic without range scaling, so
//!   outside the ranges of the accuracy bounds above intermediate values can
//!   overflow or underflow where a range-safe formulation would not.
//!
//! # Features
//!
//! - `std` (default): enables the `std` features of the SciOxide dependencies. Without
//!   it the crate is `no_std` and needs `alloc`.
//!
//! # References
//!
//! - A. Griewank and A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008.
//! - B. M. Bell, CppAD: absolute-zero multiplication (`azmul`).
//! - M. Giles and P. Glasserman, "Smoking adjoints: fast Monte Carlo Greeks",
//!   *Risk* 19(1), 2006.
#![cfg_attr(
    not(test),
    deny(
        clippy::disallowed_types,
        clippy::disallowed_macros,
        clippy::disallowed_methods
    )
)]
#![deny(missing_docs)]
#![deny(unreachable_pub)]
#![deny(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod arrays;
mod batch;
mod checkpoint;
mod complex;
mod forward;
mod lanes;
mod options;
mod probability;
mod real;
mod reduce;
mod reverse;
mod rules;
mod scalar;
mod second_order;
mod stable;
mod structured;
mod support;

pub use batch::{
    BatchData, BatchDataFn, BatchEstimate, BatchFunction, BatchMode, BatchOptions, BatchOutputs,
    BatchPlan, BatchReduction, BatchRequirements, BatchWorkspace, batch_mean, batch_mean_and_grad,
};
pub use checkpoint::{CheckpointAction, CheckpointSchedule};
pub use complex::ComplexElementary;
pub use forward::{Dual, Jet, MultiDual, jet, jvp};
pub use lanes::{LaneMask, Lanes};
pub use options::{DerivativeMode, JacobianMode, KinkPolicy, NonFinitePolicy};
pub use probability::{bivariate_normal_cdf, normal_copula_cdf, normal_interval};
pub use real::{BaseReal, Mask, Real};
pub use reduce::{RealSum, max_of, min_of};
pub use reverse::{
    AdjointWorkspace, Buffers, ExternalRule, HessianOperator, JacobianOperator, Linearization,
    Tape, TapeOptions, TapeReport, TapeRequirements, TapeValue, Var, grad, hessian, hvp, jacobian,
    sparse_hessian, sparse_jacobian, value_and_grad, vjp,
};
pub use second_order::SecondOrder;
pub use structured::{
    LoopBody, Residual, checkpointed_loop, cholesky_into, differentiate_root,
    differentiate_solution_into, dot, gemm_into, gemv_into, implicit_solution_into,
    least_squares_into, log_softmax_into, logsumexp, qr_into, softmax_into, solve_into,
};
