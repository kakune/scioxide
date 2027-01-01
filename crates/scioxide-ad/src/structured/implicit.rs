//! Derivatives of implicitly defined solutions `F(y, p) = 0`.

use alloc::vec::Vec;

use scioxide_core::{
    InvalidInputReason, NonFiniteOrigin, RealScalar, ResidualTolerance, SciOxideError,
};

use crate::real::sealed::Token;
use crate::{BaseReal, Dual, Mask, Real, solve_into};

/// A residual `F(y, p)` with `n` unknowns `y` and `q` parameters `p`, written once
/// for every number type with scalar masks.
pub trait Residual<S: RealScalar = f64> {
    /// Writes `F(solution, parameters)` (`n` values) to `out`.
    ///
    /// # Errors
    ///
    /// Any error of the residual, returned unchanged.
    fn residual<R: Real<S, Mask = bool>>(
        &self,
        solution: &[R],
        parameters: &[R],
        out: &mut [R],
    ) -> Result<(), SciOxideError>;
}

fn buffer<T: Clone>(len: usize, fill: T) -> Result<Vec<T>, SciOxideError> {
    scioxide_core::backend::try_filled(len, fill, scioxide_core::quantity!("implicit_scratch"))
}

/// Writes the solution `y(p)` of `F(y, p) = 0` with derivatives, given a solution
/// `solution` at the base values of `parameters`.
///
/// The derivatives follow the implicit function theorem `∂y/∂p = −F_y⁻¹·F_p`,
/// applied recursively on the derivative level: the solution one level down is
/// computed by the same function, `F_y` and `F_p` are evaluated on `Dual` with unit
/// tangents, and the result is built with [`Real::combine`]. For nested duals,
/// `MultiDual` and tapes it is exact to the nesting order, so Hessian-vector
/// products through an implicit solution work; a [`Jet`](crate::Jet) gets `c₀` and
/// `c₁`, and NaN above, because `combine` carries one derivative order. The
/// residual is accepted when `‖F(y, p)‖₂` satisfies `tolerance` relative to
/// `‖y‖₂`, both computed without overflow. Cost per level: `n + q` residual
/// evaluations, one `n × n` factorization and `O(n(n + q))` allocated scratch.
///
/// # Errors
///
/// - `DimensionMismatch` if `out` has not `solution.len()` entries.
/// - `InvalidInput` (argument `solution`, `OutOfRange`) if `‖F(y, p)‖₂` misses
///   `tolerance` at the base level, or the residual or the solution is not
///   finite.
/// - `Singular` if `F_y` is singular, at derivative levels only: a call on plain
///   numbers does not form `F_y`.
/// - `SizeOverflow` if a derivative matrix size overflows `usize`.
/// - `ResourceLimit` if a derivative solve on tape variables needs more
///   evaluation scratch than [`crate::Tape::linearize_once`] permits.
/// - `AllocationFailure` if the scratch cannot be allocated; the errors of the
///   residual.
///
/// # Examples
///
/// ```
/// use scioxide_ad::{Real, Residual, grad, implicit_solution_into};
/// use scioxide_core::{SciOxideError, ResidualTolerance};
///
/// /// y² − p = 0, so y = √p.
/// struct Root;
/// impl Residual for Root {
///     fn residual<R: Real<f64, Mask = bool>>(&self, y: &[R], p: &[R], out: &mut [R]) -> Result<(), SciOxideError> {
///         out[0] = y[0] * y[0] - p[0];
///         Ok(())
///     }
/// }
/// let tolerance = ResidualTolerance::new(1e-12, 0.0)?;
/// let g = grad(|p| { let mut y = [p[0]]; implicit_solution_into(&Root, &[2.0], p, tolerance, &mut y)?; Ok(y[0]) }, &[4.0])?;
/// assert!((g.as_slice()[0] - 0.25).abs() < 1e-15);
/// # Ok::<(), SciOxideError>(())
/// ```
pub fn implicit_solution_into<S, R, F>(
    residual: &F,
    solution: &[S],
    parameters: &[R],
    tolerance: ResidualTolerance<S>,
    out: &mut [R],
) -> Result<(), SciOxideError>
where
    S: RealScalar,
    R: Real<S, Mask = bool>,
    F: Residual<S>,
{
    let (n, q) = (solution.len(), parameters.len());
    crate::support::check_len(out.len(), n)?;
    if R::LEVEL == 0 {
        let mut y = buffer(n, R::zero())?;
        for (target, &value) in y.iter_mut().zip(solution) {
            *target = R::constant(value);
        }
        let mut f = buffer(n, R::zero())?;
        residual.residual(&y, parameters, &mut f)?;
        // Euclidean norms by `hypot`, so no square overflows.
        let norm = f
            .iter()
            .fold(S::ZERO, |s, v| s.hypot(v.base().lane(0).unwrap_or(S::NAN)));
        let scale = solution.iter().fold(S::ZERO, |s, &v| s.hypot(v));
        let missed = || {
            SciOxideError::invalid_input(
                scioxide_core::argument!("solution"),
                InvalidInputReason::OutOfRange,
                "the residual misses the tolerance at the given solution",
            )
        };
        if !norm.is_finite() || !scale.is_finite() || !tolerance.is_satisfied(norm, scale)? {
            return Err(missed());
        }
        out.copy_from_slice(&y);
        return Ok(());
    }
    let square =
        scioxide_core::backend::checked_mul(n, n, scioxide_core::quantity!("implicit_scratch"))?;
    let rectangle =
        scioxide_core::backend::checked_mul(n, q, scioxide_core::quantity!("implicit_scratch"))?;
    let columns =
        scioxide_core::backend::checked_add(n, q, scioxide_core::quantity!("implicit_scratch"))?;
    let mut primal = buffer(q, <R::Primal>::zero())?;
    for (target, p) in primal.iter_mut().zip(parameters) {
        *target = p.primal();
    }
    let mut y = buffer(n, <R::Primal>::zero())?;
    implicit_solution_into(residual, solution, &primal, tolerance, &mut y)?;
    // Columns of F_y (n) and F_p (q), by unit tangents on duals.
    let mut fy = buffer(square, <R::Primal>::zero())?;
    let mut fp = buffer(rectangle, <R::Primal>::zero())?;
    let mut f = buffer(n, Dual::lift(<R::Primal>::zero()))?;
    let mut y_dual = buffer(n, Dual::lift(<R::Primal>::zero()))?;
    let mut p_dual = buffer(q, Dual::lift(<R::Primal>::zero()))?;
    for column in 0..columns {
        let unit = |k: usize| {
            if k == column {
                <R::Primal>::one()
            } else {
                <R::Primal>::zero()
            }
        };
        for (k, (target, &v)) in y_dual.iter_mut().zip(&y).enumerate() {
            *target = Dual::new(v, unit(k));
        }
        for (k, (target, &v)) in p_dual.iter_mut().zip(&primal).enumerate() {
            *target = Dual::new(v, unit(n + k));
        }
        residual.residual(&y_dual, &p_dual, &mut f)?;
        for (row, value) in f.iter().enumerate() {
            if column < n {
                fy[row * n + column] = value.derivative();
            } else {
                fp[row * q + column - n] = value.derivative();
            }
        }
    }
    // M = −F_y⁻¹·F_p.
    let mut m = buffer(rectangle, <R::Primal>::zero())?;
    solve_into(&fy, n, &fp, q, &mut m)?;
    let mut partials = buffer(q, <R::Primal>::zero())?;
    for (k, target) in out.iter_mut().enumerate() {
        for (j, partial) in partials.iter_mut().enumerate() {
            *partial = -m[k * q + j];
        }
        *target = R::combine(parameters, y[k], &partials)?;
    }
    Ok(())
}

/// Differentiates a verified scalar root of `F(y,p) = 0` using `derivative = ∂F/∂y`.
///
/// Supply the root and slope at the same base point in each lane. Capture the
/// active parameters `p` in `residual`. This is the one-variable case of
/// [`differentiate_solution_into`], with the same accuracy requirements.
/// It uses one residual evaluation and division per derivative order and
/// no heap storage beyond what the residual and any tape use.
///
/// # Errors
///
/// Returns `NonFinite` for a non-finite input, residual or correction, and
/// `Singular` for a zero slope in any lane when derivatives are needed.
/// Propagates errors from `residual` unchanged.
///
/// # Examples
///
/// ```
/// use scioxide_ad::{Dual, differentiate_root};
/// let p = Dual::variable(4.0_f64);
/// let y = differentiate_root(2.0, 4.0, |y: Dual<f64>| Ok(y * y - p))?;
/// assert_eq!(y, Dual::new(2.0, 0.25));
/// # Ok::<(), scioxide_core::SciOxideError>(())
/// ```
#[inline]
pub fn differentiate_root<S: RealScalar, R: Real<S>>(
    solution: R::Base,
    derivative: R::Base,
    mut residual: impl FnMut(R) -> Result<R, SciOxideError>,
) -> Result<R, SciOxideError> {
    let mut out = [R::zero()];
    differentiate_solution_into(
        &[solution],
        &[derivative],
        |y, r| {
            r[0] = residual(y[0])?;
            Ok(())
        },
        &mut out,
    )?;
    Ok(out[0])
}

/// Differentiates a verified solution of `F(y,p) = 0` using its supplied Jacobian.
///
/// Pass the `n` solution values and the row-major `n × n` Jacobian `A = ∂F/∂y`
/// at the same point in each lane. The caller checks the residual tolerance and
/// nonsingularity. The closure captures the active parameters and writes all
/// `n` residuals. See [`implicit_solution_into`] to form the Jacobian from a model.
///
/// Starting at the passive solution, each correction subtracts
/// `A⁻¹(r − passive(base(r)))` with `r = F(y,p)`. Removing the passive base
/// again after the solve preserves the supplied value even for signed zeros.
/// For a smooth model at an exact root with exact Jacobian, the correction map's
/// derivative in `y` vanishes there. Thus each step recovers one more derivative
/// order in exact arithmetic. Errors in either input and poor conditioning of
/// `A` can degrade the derivatives.
/// Forward components divide directly by each pivot. On a tape, reverse
/// propagation also requires representable reciprocal pivots and adjoints.
///
/// Each evaluation calls the closure `d` times regardless of parameter count.
/// Each dual, multidual or tape adds one to `d`, each jet of length `N` adds
/// `N − 1`. For `d = 0` only the input checks and copy are performed. Otherwise
/// one pivoted LU per lane costs `O(n³)`, followed by `d` substitutions of
/// `O(n²)` number operations. Scratch holds `O(n²)` scalars per lane and `O(n)`
/// active numbers, excluding the closure and tape. For `n = 1`, direct division
/// replaces LU and all scratch fits on the stack. See [`differentiate_root`].
///
/// # Errors
///
/// - `DimensionMismatch` for incompatible lengths, `SizeOverflow` or
///   `AllocationFailure` for unrepresentable sizes or unavailable scratch.
/// - `NonFinite` for non-finite input, residual or correction components.
/// - `Singular` if a pivot is zero or non-finite when derivatives are needed.
/// - Errors of the residual unchanged. On failure `out` is unchanged.
///
/// # Examples
///
/// ```
/// use scioxide_ad::{Dual, Real, differentiate_solution_into};
/// let p = Dual::variable(4.0_f64);
/// let mut y = [Dual::zero()];
/// differentiate_solution_into(&[2.0], &[4.0], |y, r| {
///     r[0] = y[0] * y[0] - p;
///     Ok(())
/// }, &mut y)?;
/// assert_eq!(y[0].derivative(), 0.25);
/// # Ok::<(), scioxide_core::SciOxideError>(())
/// ```
///
/// # References
///
/// A. Griewank and A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008,
/// ch. 13 (Taylor arithmetic).
pub fn differentiate_solution_into<S, R, F>(
    solution: &[R::Base],
    jacobian: &[R::Base],
    residual: F,
    out: &mut [R],
) -> Result<(), SciOxideError>
where
    S: RealScalar,
    R: Real<S>,
    F: FnMut(&[R], &mut [R]) -> Result<(), SciOxideError>,
{
    let n = solution.len();
    crate::support::check_len(out.len(), n)?;
    let square = scioxide_core::backend::checked_mul(n, n, scioxide_core::quantity!("jacobian"))?;
    crate::support::check_len(jacobian.len(), square)?;
    if !solution.iter().chain(jacobian).all(|x| x.is_finite().all()) {
        return Err(SciOxideError::non_finite(
            NonFiniteOrigin::Input,
            "solution and Jacobian must be finite",
        ));
    }
    let initialize = |y: &mut [R]| {
        for (v, &base) in y.iter_mut().zip(solution) {
            *v = R::passive(base);
        }
    };
    if R::ORDER == 0 {
        initialize(out);
        return Ok(());
    }
    if let [slope] = jacobian {
        let zero = R::Base::zero();
        if !(slope.gt(zero) | slope.lt(zero)).all() {
            return Err(SciOxideError::singular(Some(0)));
        }
        let mut y = [R::passive(solution[0])];
        correct(&mut y, &mut [R::zero()], residual, |r| {
            r[0] = r[0].div_passive(Token(()), *slope);
        })?;
        out[0] = y[0];
        return Ok(());
    }
    let factor = super::Factor::new(jacobian, n)?;
    let len =
        scioxide_core::backend::checked_mul(n, 2, scioxide_core::quantity!("implicit_scratch"))?;
    let mut scratch = buffer(len, R::zero())?;
    let (y, r) = scratch.split_at_mut(n);
    initialize(y);
    correct(y, r, residual, |r| factor.solve_passive(r))?;
    out.copy_from_slice(y);
    Ok(())
}

#[inline]
fn correct<S: RealScalar, R: Real<S>>(
    y: &mut [R],
    r: &mut [R],
    mut residual: impl FnMut(&[R], &mut [R]) -> Result<(), SciOxideError>,
    solve: impl Fn(&mut [R]),
) -> Result<(), SciOxideError> {
    let without_base = |v: R| v - R::passive(v.base());
    for _ in 0..R::ORDER {
        residual(y, r)?;
        for v in r.iter_mut() {
            if !v.is_finite().all() {
                return Err(SciOxideError::non_finite(
                    NonFiniteOrigin::Callback,
                    "the residual must have finite components",
                ));
            }
            *v = without_base(*v);
        }
        solve(r);
        for (v, &delta) in y.iter_mut().zip(r.iter()) {
            // A negative pivot can change +0 to −0. Subtract only +0.
            *v -= without_base(delta);
            if !v.is_finite().all() {
                return Err(SciOxideError::non_finite(
                    NonFiniteOrigin::Intermediate,
                    "implicit correction has a non-finite component",
                ));
            }
        }
    }
    Ok(())
}
