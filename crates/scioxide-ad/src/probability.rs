//! Normal probability rules shared across all derivative modes.

use crate::real::sealed::Rule;
use crate::{BaseReal, Mask, Real};
use core::f64::consts::FRAC_2_SQRT_PI;
use scioxide_core::RealScalar;
use scioxide_core::backend::{lanes_exp, two_product, two_sum};
use scioxide_special::backend::{
    lanes_erf, lanes_erfc, lanes_erfcinv, lanes_normal_cdf, lanes_normal_quantile,
};

const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;

#[derive(Clone, Copy)]
pub(crate) enum Normal {
    Erf,
    Erfc,
    Erfcinv,
    Cdf,
    Quantile,
}

impl Normal {
    // Each caller knows the rule. Eliminate the dispatch before inlining
    // the fixed-width kernels, especially for one-lane scalar arithmetic.
    #[inline(always)]
    fn values<const W: usize>(self, x: [f64; W]) -> [f64; W] {
        match self {
            Self::Erf => lanes_erf(x),
            Self::Erfc => lanes_erfc(x),
            Self::Erfcinv => lanes_erfcinv(x),
            Self::Cdf => lanes_normal_cdf(x),
            Self::Quantile => lanes_normal_quantile(x),
        }
    }
}

impl<S: RealScalar> Rule<S> for Normal {
    #[inline(always)]
    fn value<const W: usize>(&mut self, x: [S; W]) -> [S; W] {
        self.values(x.map(S::into_f64)).map(S::from_f64_ieee)
    }

    #[inline]
    fn evaluate<const W: usize>(&mut self, x: [S; W]) -> [[S; W]; 3] {
        let x = x.map(S::into_f64);
        let y = self.values(x);
        let [first, second] = match self {
            Self::Erf => forward(x, 1.0, FRAC_2_SQRT_PI),
            Self::Erfc => forward(x, 1.0, -FRAC_2_SQRT_PI),
            Self::Cdf => forward(x, 0.5, INV_SQRT_TAU),
            Self::Erfcinv => inverse(y, 1.0, -1.0 / FRAC_2_SQRT_PI),
            Self::Quantile => inverse(y, 0.5, 1.0 / INV_SQRT_TAU),
        };
        [y, first, second].map(|row| row.map(S::from_f64_ieee))
    }
}

// exp(scale·x²) with the exact square's low part restored to first order.
// Beyond 39 all forward Gaussians round to zero. Finite inverse values
// stay inside this range, though their derivatives can overflow.
#[inline]
fn quadratic_exp<const W: usize>(x: [f64; W], scale: f64) -> [f64; W] {
    let exp = lanes_exp(x.map(|v| (scale * v) * v));
    core::array::from_fn(|i| {
        let e = exp[i];
        if e == 0.0 || !e.is_finite() {
            return e;
        }
        e + e * (scale * two_product(x[i], x[i]).1)
    })
}

#[inline]
fn forward<const W: usize>(x: [f64; W], scale: f64, factor: f64) -> [[f64; W]; 2] {
    let first = quadratic_exp(x, -scale).map(|e| factor * e);
    let second = core::array::from_fn(|i| {
        if first[i] == 0.0 {
            0.0
        } else {
            (-2.0 * scale) * x[i] * first[i]
        }
    });
    [first, second]
}

#[inline]
fn inverse<const W: usize>(q: [f64; W], scale: f64, factor: f64) -> [[f64; W]; 2] {
    let exp = quadratic_exp(q, scale);
    let first = core::array::from_fn(|i| {
        if q[i].is_finite() {
            factor * exp[i]
        } else {
            f64::NAN
        }
    });
    let second = core::array::from_fn(|i| (2.0 * scale) * q[i] * first[i] * first[i]);
    [first, second]
}

// φ(x + low). The correction for the rounded square and endpoint
// is passive so the exponential retains every supported derivative order.
#[inline]
pub(crate) fn density<S: RealScalar, R: Real<S>>(x: R, low: R::Base) -> R {
    let base = x.base();
    let outside = base.abs().gt(R::Base::constant(S::from_f64_ieee(39.0)));
    // Avoid infinite products in the derivative components of saturated lanes.
    let x = R::select(outside, R::constant(S::from_f64_ieee(40.0)), x);
    let factor = R::Base::from_fn(|i| {
        let x = base.lane(i).unwrap_or(S::NAN);
        if x.abs().into_f64() > 39.0 {
            return S::ONE;
        }
        let residual = two_product(x, x).1;
        S::ONE - (residual * S::HALF + x * low.lane(i).unwrap_or(S::NAN))
    });
    ((-x * S::HALF) * x).exp() * R::passive(factor) * S::from_f64_ieee(INV_SQRT_TAU)
}

// Same array length for arguments and partials by construction.
#[inline]
fn combine<S: RealScalar, R: Real<S>, const N: usize>(
    args: [R; N],
    value: R::Primal,
    partials: [R::Primal; N],
) -> R {
    R::combine(&args, value, &partials).unwrap_or_else(|_| R::constant(S::NAN))
}

// Evaluate each scalar probability once. The primal of a partial is the
// corresponding partial one level down, so nested modes can reuse the
// same quantiles, exponentials and conditional scores at every level.
#[inline]
fn probability<S: RealScalar, R: Real<S>, const N: usize>(
    args: [R; N],
    evaluate: impl Fn([S; N]) -> S,
    differentiate: impl FnOnce([R::Primal; N], R::Mask) -> [R::Primal; N],
) -> R {
    let value = R::Base::from_fn(|i| evaluate(args.map(|x| x.base().lane(i).unwrap_or(S::NAN))));
    if R::LEVEL == 0 {
        return R::passive(value);
    }
    let partials = differentiate(args.map(R::primal), value.is_finite());
    lift_partials(args, value, partials)
}

#[inline]
fn lift_partials<S: RealScalar, R: Real<S>, const N: usize>(
    args: [R; N],
    value: R::Base,
    partials: [R::Primal; N],
) -> R {
    if R::LEVEL == 0 {
        return R::passive(value);
    }
    let primal = lift_partials(args.map(R::primal), value, partials.map(R::Primal::primal));
    combine(args, primal, partials)
}

/// Computes the standard normal mass between `center − half_width` and
/// `center + half_width` and propagates its partial derivatives.
///
/// Finite inputs follow [`scioxide_special::normal_interval`]. For `m = center`,
/// `h = half_width` and density `φ`, the partials are `φ(m+h) − φ(m−h)`
/// and `φ(m+h) + φ(m−h)`. At `h = 0` the latter is the right derivative
/// `2φ(m)`. For small `|mh|` the difference and sum use `sinh(mh)` and
/// `cosh(mh)` to preserve derivatives even when both endpoints round to `m`.
/// An infinite center with finite nonnegative width gives zero, and an
/// infinite positive width with finite center gives one, both with zero
/// derivatives. Negative widths, NaNs and two infinite inputs give NaN
/// in the affected lane. See the [accuracy tests](crate#accuracy).
/// [`Real::combine`] retains nested derivatives and [`Jet`](crate::Jet)
/// coefficients through `c₁`. Work per lane and level is bounded, with
/// no storage beyond the number types and any tape statements.
///
/// # Examples
///
/// ```
/// use scioxide_ad::{Dual, Real, normal_interval};
/// let p = normal_interval(Dual::constant(0.0_f64), Dual::variable(0.0));
/// assert_eq!(p.value(), 0.0);
/// assert!((p.derivative() - 0.797_884_560_802_865_4).abs() < 1e-15);
/// ```
#[must_use]
pub fn normal_interval<S: RealScalar, R: Real<S>>(center: R, half_width: R) -> R {
    probability([center, half_width], interval_value, |[m, h], valid| {
        let finite = valid & m.base().is_finite() & h.base().is_finite();
        if finite.all() {
            return interval_partials(m, h);
        }
        let limit = R::Primal::select(valid, R::Primal::zero(), R::Primal::constant(S::NAN));
        if !finite.any() {
            return [limit; 2];
        }
        let [m, h] = [m, h].map(|x| R::Primal::select(finite, x, R::Primal::zero()));
        interval_partials(m, h).map(|p| R::Primal::select(finite, p, limit))
    })
}

#[inline]
fn interval_value<S: RealScalar>([m, h]: [S; 2]) -> S {
    if m.is_finite() && h.is_finite() {
        scioxide_special::normal_interval(m, h).unwrap_or(S::NAN)
    } else if m.is_infinite() && h.is_finite() && h >= S::ZERO {
        S::ZERO
    } else if m.is_finite() && h == S::INFINITY {
        S::ONE
    } else {
        S::NAN
    }
}

// Compute 2φ(m) exp(−h²/2) with one exponential. The small-product
// mask bounds both squares. Restore their low parts and the rounding
// error of the sum before it can be amplified in the tails.
#[inline]
fn symmetric_scale<S: RealScalar, R: Real<S>>(m: R, h: R) -> R {
    let correction = R::Base::from_fn(|i| {
        let square = |v: R| {
            let x = v.base().lane(i).unwrap_or(S::NAN);
            two_product(x, x)
        };
        let ((mm, dm), (hh, dh)) = (square(m), square(h));
        S::ONE - (dm + dh + two_sum(mm, hh).1) * S::HALF
    });
    let exponent = -(m * m + h * h) * S::HALF;
    exponent.exp() * R::passive(correction) * S::from_f64_ieee(2.0 * INV_SQRT_TAU)
}

#[inline]
fn interval_partials<S: RealScalar, R: Real<S>>(m: R, h: R) -> [R; 2] {
    // Outside this box, |mh| < 1/2 implies that both endpoints are
    // beyond 39. The saturated endpoint rule also avoids huge tangents.
    let bound = R::Base::constant(S::from_f64_ieee(40.0));
    let bounded = m.base().abs().le(bound) & h.base().le(bound);
    let product = R::Base::select(bounded, m.base(), R::Base::zero()) * h.base();
    let small = bounded & product.abs().lt(R::Base::constant(S::HALF));
    let hyperbolic = || {
        let [m, h] = [m, h].map(|x| R::select(small, x, R::zero()));
        let scale = symmetric_scale(m, h);
        // With z = expm1(t), cosh(t) − 1 = z²/(2(1+z)) and sinh(t) = z − (cosh(t) − 1).
        let z = (m * h).exp_m1();
        let d = (z * z) * S::HALF / (z + S::ONE);
        [-scale * (z - d), scale * (d + S::ONE)]
    };
    let endpoints = || {
        let endpoint = |delta: R| {
            let x = m + delta;
            let low = R::Base::from_fn(|i| {
                if !x.base().lane(i).is_some_and(RealScalar::is_finite) {
                    return S::ZERO;
                }
                let [m, d] = [m.base(), delta.base()].map(|v| v.lane(i).unwrap_or(S::NAN));
                two_sum(m, d).1
            });
            density(x, low)
        };
        let (a, b) = (endpoint(-h), endpoint(h));
        [b - a, a + b]
    };
    if small.all() {
        hyperbolic()
    } else if !small.any() {
        endpoints()
    } else {
        let (near, far) = (hyperbolic(), endpoints());
        core::array::from_fn(|i| R::select(small, near[i], far[i]))
    }
}

/// Computes the standard bivariate normal CDF and propagates partials
/// in the thresholds `x` and `y` and the correlation `rho`.
///
/// Finite thresholds follow [`scioxide_special::bivariate_normal_cdf`].
/// A threshold of `−∞` gives zero and `+∞` leaves the other marginal CDF.
/// For `|rho| < 1` the threshold partials are conditional CDFs times
/// marginal densities and the correlation partial is the joint density.
/// With an infinite threshold
/// its own partial and the correlation partial are zero. When composing
/// with [`Real::normal_quantile`], [`Real::azmul`] thus gives zero for the
/// endpoint probability derivative in dual numbers and tape sweeps. This
/// convention differs from the right derivative 1 at probability 0 when
/// `0 < rho < 1` and the other threshold is finite. [`Jet`](crate::Jet)
/// uses IEEE products, so `0 · NaN` gives NaN in that composition.
/// Use [`normal_copula_cdf`] when the inputs are marginal probabilities.
///
/// At `rho = ±1` the threshold partials follow the limiting
/// one-dimensional probability, with NaN at
/// `x = rho·y`. The correlation partial is NaN at both endpoints. Invalid
/// inputs give NaN in the affected lane. See [`Real::combine`] for nested
/// derivatives and the first-order limit on [`Jet`](crate::Jet).
/// Work per lane and level is bounded. Only tape recording can allocate.
///
/// # Examples
///
/// ```
/// use scioxide_ad::{Dual, Real, bivariate_normal_cdf};
/// let p = bivariate_normal_cdf(Dual::zero(), Dual::zero(), Dual::variable(0.0_f64));
/// assert_eq!(p.value(), 0.25);
/// assert!((p.derivative() - 1.0 / core::f64::consts::TAU).abs() < 1e-15);
/// ```
///
/// # References
///
/// - R. L. Plackett, A reduction formula for normal multivariate integrals,
///   *Biometrika* 41, 351–360, 1954.
#[must_use]
pub fn bivariate_normal_cdf<S: RealScalar, R: Real<S>>(x: R, y: R, rho: R) -> R {
    // The checked kernel saturates beyond 39. Substitute only for
    // infinities, preserving NaNs and every finite threshold.
    let threshold = |t: S| {
        if t.is_infinite() {
            S::from_f64_ieee(40.0).copysign(t)
        } else {
            t
        }
    };
    probability(
        [x, y, rho],
        |[x, y, r]| {
            scioxide_special::bivariate_normal_cdf(threshold(x), threshold(y), r).unwrap_or(S::NAN)
        },
        bivariate_partials,
    )
}

// Rearrange near ±1 to retain the low bits when x ≈ ±y.
#[inline]
fn conditional_scores<S: RealScalar, R: Real<S>>(x: R, y: R, r: R) -> (R, R, R) {
    let one = R::one();
    let w = ((one - r) * (one + r)).sqrt();
    let sign = R::select(r.ge(R::zero()), one, -one);
    let near = r.base().abs().gt(R::Base::constant(S::HALF));
    let score = |u: R, v: R| R::select(near, (u - sign * v) + (sign - r) * v, u - r * v) / w;
    (score(y, x), score(x, y), w)
}

fn bivariate_partials<S: RealScalar, R: Real<S>>([x, y, r]: [R; 3], valid: R::Mask) -> [R; 3] {
    let zero = R::zero();
    let nan = R::constant(S::NAN);
    let nonsingular = r.base().abs().lt(R::Base::one()) & valid;
    let inside = nonsingular & x.base().is_finite() & y.base().is_finite();
    let (px, py) = (x.normal_pdf(), y.normal_pdf());
    let regular = if inside.any() {
        // Mask before division so even a mixed pack never evaluates a
        // singular denominator.
        let [x, y, rho] = [x, y, r].map(|v| R::select(inside, v, zero));
        let (s, t, w) = conditional_scores(x, y, rho);
        [
            px * s.normal_cdf(),
            py * t.normal_cdf(),
            px * s.normal_pdf() / w,
        ]
    } else {
        [nan; 3]
    };
    if inside.all() {
        return regular;
    }
    // At +1 only the smaller threshold contributes. At −1 both do
    // exactly when the interval [−y, x] has positive width.
    let boundary = |u: R, v: R, p: R| {
        let bound = R::select(r.gt(zero), u, -u);
        R::select(
            valid & v.gt(bound),
            p,
            R::select(valid & v.lt(bound), zero, nan),
        )
    };
    let edge = [boundary(x, y, px), boundary(y, x, py), nan];
    // With an infinite threshold only a finite marginal can contribute.
    let limit = [
        R::select(y.gt(zero), px, zero),
        R::select(x.gt(zero), py, zero),
        zero,
    ];
    core::array::from_fn(|i| {
        R::select(
            inside,
            regular[i],
            R::select(nonsingular, limit[i], edge[i]),
        )
    })
}

/// Computes the Gaussian copula CDF and propagates partial derivatives
/// in the marginal probabilities `u`, `v` and correlation `rho`.
///
/// Values follow [`scioxide_special::normal_copula_cdf`]. For interior
/// probabilities and `|ρ| < 1`, set `a = Φ⁻¹(u)`, `b = Φ⁻¹(v)`,
/// `w = √((1−ρ)(1+ρ))`, `s = (b−ρa)/w` and `t = (a−ρb)/w`.
/// Here `Φ` and `φ` are the standard normal CDF and density.
/// The partials are `Φ(s)`, `Φ(t)` and `φ(a)φ(s)/w`. Analytic second
/// partials avoid forming a quantile derivative that may overflow in the
/// tails. A derivative outside the scalar range can still overflow.
///
/// For `|ρ| < 1`, an endpoint probability has zero partial by convention.
/// The other partial follows the remaining marginal, so `C(u,1;ρ) = u`
/// has slope one for `0 < u < 1`. The correlation partial vanishes there.
/// At `ρ = ±1` differentiate the limiting minimum or positive part, with
/// NaN at the kink and for the correlation partial. Invalid inputs give
/// NaN in the affected lane. [`Real::combine`] gives [`Jet`](crate::Jet)
/// coefficients through `c₁`. Work per lane and level is bounded.
/// Only tape recording can allocate.
///
/// # Examples
///
/// ```
/// use scioxide_ad::{Dual, Real, normal_copula_cdf};
/// let u = Dual::variable(1e-315_f64);
/// let p = normal_copula_cdf(u, Dual::one(), Dual::constant(0.5));
/// assert_eq!(p, u);
/// ```
///
/// # References
///
/// - R. L. Plackett, A reduction formula for normal multivariate integrals,
///   *Biometrika* 41, 351–360, 1954.
#[must_use]
pub fn normal_copula_cdf<S: RealScalar, R: Real<S>>(u: R, v: R, rho: R) -> R {
    probability(
        [u, v, rho],
        |[u, v, r]| scioxide_special::normal_copula_cdf(u, v, r).unwrap_or(S::NAN),
        copula_partials,
    )
}

fn copula_partials<S: RealScalar, R: Real<S>>([u, v, r]: [R; 3], valid: R::Mask) -> [R; 3] {
    let (zero, one, nan) = (R::zero(), R::one(), R::constant(S::NAN));
    let nonsingular = valid & r.base().abs().lt(R::Base::one());
    let interior = |x: R| x.gt(zero) & x.lt(one);
    let inside = nonsingular & interior(u) & interior(v);
    let regular = if inside.any() {
        // Keep inverse endpoints and zero denominators out of mixed packs.
        let margin = |x| R::select(inside, x, R::constant(S::HALF));
        copula_interior([margin(u), margin(v), R::select(inside, r, zero)])
    } else {
        [nan; 3]
    };
    if inside.all() {
        return regular;
    }
    let limit = [
        R::select(interior(u) & v.ge(one), one, zero),
        R::select(interior(v) & u.ge(one), one, zero),
        zero,
    ];
    // Compare the smaller probability with the exact complement of the
    // larger one near u+v=1. Both partials must see the same kink.
    let step = |a: R, b: R| R::select(valid & a.gt(b), one, R::select(valid & a.lt(b), zero, nan));
    let lo = R::select(u.lt(v), u, v);
    let hi = R::select(u.lt(v), v, u);
    let negative = step(lo, one - hi);
    let edge = [
        R::select(r.gt(zero), step(v, u), negative),
        R::select(r.gt(zero), step(u, v), negative),
        nan,
    ];
    core::array::from_fn(|i| {
        R::select(
            inside,
            regular[i],
            R::select(nonsingular, limit[i], edge[i]),
        )
    })
}

// Split eˣ into two equal factors. For interior margins |Φ⁻¹| < 39
// (< 15 for binary32), so each factor of a density ratio fits even when
// the reciprocal density alone would overflow.
#[inline]
fn scaled_exp<S: RealScalar, R: Real<S>>(scale: R, exponent: R) -> R {
    let root = (exponent * S::HALF).exp();
    (scale * root) * root
}

fn copula_interior<S: RealScalar, R: Real<S>>(args: [R; 3]) -> [R; 3] {
    let [u, v, r] = args.map(R::primal);
    let (a, b) = (u.normal_quantile(), v.normal_quantile());
    let (s, t, w) = conditional_scores(a, b, r);
    let independent = r.base().abs().le(R::Base::zero());
    let joint_scale = R::Primal::constant(S::from_f64_ieee(core::f64::consts::TAU.recip())) / w;
    let joint_exponent = -(a * a + s * s) * S::HALF;
    let gradient = [
        R::Primal::select(independent, v, s.normal_cdf()),
        R::Primal::select(independent, u, t.normal_cdf()),
        scaled_exp(joint_scale, joint_exponent),
    ];
    if R::LEVEL == 0 {
        return gradient.map(R::lift);
    }

    // Cancel marginal densities in the exponent, before differentiating
    // a quantile could introduce an infinite tangent. Share mixed entries.
    let ratio =
        |k: R::Primal, x: R::Primal, y: R::Primal| scaled_exp(k / w, (x - y) * (x + y) * S::HALF);
    let uu = ratio(-r, a, s);
    let vv = ratio(-r, b, t);
    let uv = ratio(R::Primal::one(), b, s);
    let inv_variance = (w * w).recip();
    let cross = |x: R::Primal, y: R::Primal| {
        scaled_exp(
            -y * inv_variance * S::from_f64_ieee(INV_SQRT_TAU),
            -x * x * S::HALF,
        )
    };
    let (ur, vr) = (cross(s, t), cross(t, s));
    let rr = scaled_exp(joint_scale * ((r + s * t) * inv_variance), joint_exponent);
    let hessian = [[uu, uv, ur], [uv, vv, vr], [ur, vr, rr]];
    core::array::from_fn(|i| combine(args, gradient[i], hessian[i]))
}
