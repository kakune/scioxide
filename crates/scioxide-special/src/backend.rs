//! Fixed-width probability kernels for SIMD evaluation.
//!
//! Each function maps a binary64 array to an array of the same width in
//! `O(W)` time without allocation. The [lane contract](scioxide_core::backend#lane-kernels)
//! applies. Each lane uses only IEEE arithmetic and bit operations, with
//! fixed coefficients and no fused multiply-add. Whole blocks can skip
//! unused approximations. Results are independent of the other lanes, the
//! lane position, width and target. They may differ from the checked scalar
//! functions in the last few ulps. Invalid arguments and NaNs give NaN in
//! that lane. See the [accuracy table](crate#accuracy) for tested ranges.

use crate::error_probability::error_fn::{ERFC_CENTRAL, erf_central, erfinv_coefficients as inv};
use crate::support::polynomial::{PolynomialPolicy, polynomial};
use core::f64::consts::{FRAC_1_SQRT_2, LN_2, SQRT_2};
#[cfg(all(not(feature = "std"), not(test)))]
use scioxide_core::RealScalar;
use scioxide_core::backend::{lanes_exp, lanes_ln};

/// Computes `erf(x)` in each lane, preserving signed zero and giving
/// `−1` and `1` at negative and positive infinity.
///
/// Below `|x| = 1/2` an odd rational avoids cancellation at zero.
/// Above it, `erf(|x|) > 1/2` and subtracting [`lanes_erfc`] is stable.
///
/// # Examples
///
/// ```
/// use scioxide_special::backend::lanes_erf;
/// let [a, b] = lanes_erf([-0.5, 0.5]);
/// assert_eq!(a, -b);
/// assert!((b - 0.520_499_877_813_046_5).abs() < 3e-16);
/// ```
///
/// # References
///
/// S. L. Moshier, Cephes Mathematical Library, `ndtr.c`.
#[inline]
#[must_use]
pub fn lanes_erf<const W: usize>(x: [f64; W]) -> [f64; W] {
    let a = x.map(f64::abs);
    if a.iter().all(|&v| v < 0.5) {
        return x.map(erf_central);
    }
    // erfc(6) < 2⁻⁵⁴, half the spacing below one.
    if a.iter().all(|&v| v >= 6.0) {
        return x.map(|v| 1.0_f64.copysign(v));
    }
    let tails = lanes_erfc(a);
    core::array::from_fn(|i| {
        if a[i] < 0.5 {
            erf_central(x[i])
        } else {
            (1.0 - tails[i]).copysign(x[i])
        }
    })
}

/// Computes `erfc(x)` in each lane, with limits `2` at `−∞` and `0` at `+∞`.
///
/// A central polynomial covers `|x| < 1`. The tail multiplies a polynomial
/// approximation of the scaled function by a compensated Gaussian.
///
/// # Examples
///
/// ```
/// use scioxide_special::backend::lanes_erfc;
/// let [a, b] = lanes_erfc([0.0, 1.0]);
/// assert_eq!(a, 1.0);
/// assert!((b - 0.157_299_207_050_285_13).abs() < 2e-16);
/// ```
///
/// # References
///
/// M. M. Shepherd and J. G. Laframboise, [Chebyshev approximation of
/// `(1+2x) exp(x²) erfc x`](https://doi.org/10.2307/2007742), 1981.
#[inline]
#[must_use]
pub fn lanes_erfc<const W: usize>(x: [f64; W]) -> [f64; W] {
    forward::<W, false>(x)
}

/// Computes the standard normal CDF `Φ(x)` in each lane, with limits `0`
/// at `−∞` and `1` at `+∞`.
///
/// Uses the approximation of [`lanes_erfc`] with the exponent `−x²/2`
/// computed from the original input to preserve the lower tail.
///
/// # Examples
///
/// ```
/// use scioxide_special::backend::lanes_normal_cdf;
/// assert_eq!(lanes_normal_cdf([f64::NEG_INFINITY, 0.0, f64::INFINITY]), [0.0, 0.5, 1.0]);
/// ```
#[inline]
#[must_use]
pub fn lanes_normal_cdf<const W: usize>(x: [f64; W]) -> [f64; W] {
    forward::<W, true>(x)
}

// (1+2z) erfcx(z) − 1 at t = (z−4)/(z+4), 1 ≤ z ≤ 28. Independently
// generated with mpmath 1.3.0, 100 digits, chebyfit on [−3/5, 3/4] with
// 24 nodes, in ascending monomial order. The estimated interpolation
// error before rounding is 7.6e-21.
const SCALED_TAIL: [f64; 24] = [
    0.2329951186255525,
    -0.1396211168405625,
    0.015379652102620048,
    0.06809705425469154,
    -0.10103906603632581,
    0.09373283499839756,
    -0.0663303658116183,
    0.03716751553659355,
    -0.016197734066532257,
    0.005031969986775878,
    -0.0007577732130757867,
    -0.00019925674569854827,
    0.0001506212624410508,
    -2.4399026442769904e-5,
    -1.1220552046568073e-5,
    5.709253702104578e-6,
    2.9033799363737166e-7,
    -8.244843805894639e-7,
    7.986374262947579e-8,
    1.0857607795462446e-7,
    -2.2552176346082385e-8,
    -1.2498522768729395e-8,
    3.689723429720494e-9,
    4.3635890191405307e-10,
];

#[inline(always)]
fn forward<const W: usize, const NORMAL: bool>(x: [f64; W]) -> [f64; W] {
    let scale = if NORMAL { 0.5 } else { 1.0 };
    let z = x.map(|v| {
        if NORMAL {
            v.abs() * FRAC_1_SQRT_2
        } else {
            v.abs()
        }
    });
    let mut tail = z.map(|a| polynomial(a - 0.5, &ERFC_CENTRAL, PolynomialPolicy::Grouped));
    if z.iter().any(|&a| a >= 1.0) {
        // Above 28 both the Gaussian and the tail round to zero.
        let a = x.map(|v| v.abs().min(if NORMAL { 39.0 } else { 28.0 }));
        let square = a.map(|v| v * v);
        let exp = lanes_exp(square.map(|s| -scale * s));
        for (i, result) in tail.iter_mut().enumerate() {
            // Dekker square, bounded arguments and separate products on every target.
            let v = a[i];
            let split = 134_217_729.0 * v;
            let hi = split - (split - v);
            let lo = v - hi;
            let residual = ((hi * hi - square[i]) + (2.0 * hi) * lo) + lo * lo;
            let factor = exp[i] - exp[i] * (scale * residual);
            let u = z[i].min(28.0);
            let t = (u - 4.0) / (u + 4.0);
            let p = polynomial(t, &SCALED_TAIL, PolynomialPolicy::Grouped);
            let far = factor * ((1.0 + p) / (1.0 + 2.0 * u));
            *result = if z[i] >= 1.0 { far } else { *result };
        }
    }
    core::array::from_fn(|i| {
        let v = if x[i] == 0.0 { 1.0 } else { tail[i] };
        let reflect = if NORMAL { x[i] > 0.0 } else { x[i] < 0.0 };
        scale * if reflect { 2.0 - v } else { v }
    })
}

/// Computes the inverse complementary error function in each lane.
///
/// Returns `+∞` at `y = 0`, `−∞` at `y = 2` and NaN outside `[0, 2]`.
/// The piecewise rational approximation uses the smaller tail directly,
/// including positive subnormal probabilities.
///
/// # Examples
///
/// ```
/// use scioxide_special::backend::lanes_erfcinv;
/// assert_eq!(lanes_erfcinv([0.0, 1.0, 2.0]), [f64::INFINITY, 0.0, f64::NEG_INFINITY]);
/// ```
///
/// # References
///
/// J. Maddock and M. Borland, Boost.Math, `detail/erf_inv.hpp`.
#[inline]
#[must_use]
pub fn lanes_erfcinv<const W: usize>(y: [f64; W]) -> [f64; W] {
    inverse::<W, false>(y)
}

/// Computes the standard normal quantile `Φ⁻¹(p)` in each lane.
///
/// Returns `−∞` at `p = 0`, `+∞` at `p = 1` and NaN outside `[0, 1]`.
/// The median `p = 1/2` gives positive zero.
/// Doubling the smaller tail exactly supplies the complement to the
/// rational approximation of [`lanes_erfcinv`].
///
/// # Examples
///
/// ```
/// use scioxide_special::backend::lanes_normal_quantile;
/// let [x, y] = lanes_normal_quantile([0.5, 0.975]);
/// assert_eq!(x, 0.0);
/// assert!((y - 1.959_963_984_540_054).abs() < 1e-15);
/// ```
#[inline]
#[must_use]
pub fn lanes_normal_quantile<const W: usize>(p: [f64; W]) -> [f64; W] {
    inverse::<W, true>(p)
}

#[inline(always)]
fn ratio<const N: usize, const M: usize>(x: f64, p: &[f64; N], q: &[f64; M]) -> f64 {
    polynomial(x, p, PolynomialPolicy::Grouped) / polynomial(x, q, PolynomialPolicy::Grouped)
}

// Select a whole rational approximation at a time. The coefficient
// arrays stay constant and a mixed block evaluates each occupied region once.
#[inline(always)]
fn region<const W: usize>(out: &mut [f64; W], mask: [bool; W], eval: impl Fn(usize) -> f64) {
    if mask.into_iter().any(core::convert::identity) {
        for (i, v) in out.iter_mut().enumerate() {
            let candidate = eval(i);
            *v = if mask[i] { candidate } else { *v };
        }
    }
}

#[inline(always)]
fn inverse<const W: usize, const NORMAL: bool>(x: [f64; W]) -> [f64; W] {
    let q = x.map(|v| {
        let y = if NORMAL { v + v } else { v };
        if y <= 1.0 { y } else { 2.0 - y }
    });
    let mut value = [0.0; W];
    region(&mut value, q.map(|v| v >= 0.5), |i| {
        let p = 1.0 - q[i];
        let gain = p * (10.0 + p);
        let correction = ratio(p, &inv::CENTRAL_P, &inv::CENTRAL_Q);
        gain * 0.089_131_474_494_934_08 + gain * correction
    });
    if q.iter().any(|&v| v < 0.5) {
        // Normalize subnormal tails exactly, keeping the platform logarithm
        // off every path through lanes_ln, including discarded lanes.
        let log = lanes_ln(q.map(|v| {
            let v = if v > 0.0 { v } else { 1.0 };
            if v < f64::MIN_POSITIVE {
                v * (1_u64 << 54) as f64
            } else {
                v
            }
        }));
        region(&mut value, q.map(|v| (0.25..0.5).contains(&v)), |i| {
            let r = ratio(q[i] - 0.25, &inv::SHOULDER_P, &inv::SHOULDER_Q);
            (-2.0 * log[i]).sqrt() / (2.249_481_201_171_875 + r)
        });
        if q.iter().any(|&v| v < 0.25) {
            let t: [f64; W] = core::array::from_fn(|i| {
                let adjustment = if q[i] < f64::MIN_POSITIVE {
                    54.0 * LN_2
                } else {
                    0.0
                };
                (adjustment - log[i]).sqrt()
            });
            region(
                &mut value,
                core::array::from_fn(|i| (q[i] < 0.25) & (t[i] < 3.0)),
                |i| {
                    t[i] * 0.807_220_458_984_375
                        + t[i] * ratio(t[i] - 1.125, &inv::TAIL_NEAR_P, &inv::TAIL_NEAR_Q)
                },
            );
            // For independent uniforms, fewer than 0.1% of 8-lane blocks need these tails.
            if t.iter().any(|&v| v >= 3.0) {
                region(&mut value, t.map(|v| (3.0..6.0).contains(&v)), |i| {
                    t[i] * 0.939_955_711_364_746_1
                        + t[i] * ratio(t[i] - 3.0, &inv::TAIL_MIDDLE_P, &inv::TAIL_MIDDLE_Q)
                });
                region(&mut value, t.map(|v| (6.0..18.0).contains(&v)), |i| {
                    t[i] * 0.983_628_273_010_253_9
                        + t[i] * ratio(t[i] - 6.0, &inv::TAIL_FAR_P, &inv::TAIL_FAR_Q)
                });
                region(&mut value, t.map(|v| v >= 18.0), |i| {
                    t[i] * 0.997_145_652_770_996_1
                        + t[i] * ratio(t[i] - 18.0, &inv::TAIL_EXTREME_P, &inv::TAIL_EXTREME_Q)
                });
            }
        }
    }
    core::array::from_fn(|i| {
        let v = if q[i] == 0.0 { f64::INFINITY } else { value[i] };
        let v = if NORMAL { v * SQRT_2 } else { v };
        let negative = if NORMAL { x[i] < 0.5 } else { x[i] > 1.0 };
        let signed = if negative { -v } else { v };
        if q[i] >= 0.0 { signed } else { f64::NAN }
    })
}
