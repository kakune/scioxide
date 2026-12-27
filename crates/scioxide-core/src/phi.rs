//! Entire scalar φ-functions and their first two real derivatives.

use crate::stable::{input, output};
use crate::{
    Complex, InvalidInputReason, NumericScalar, RealScalar, Scaled, ScaledValue, SciOxideError,
};

const MAX_ORDER: usize = 6;

// Inverse factorials for the entire family, including the two derivatives.
// Form the factorial first so coefficients through 1/22! round just once.
const COEFFICIENT: [f64; 72] = {
    let mut c = [1.0; 72];
    let mut factorial = 1.0;
    let mut i = 1;
    while i < c.len() {
        factorial *= i as f64;
        c[i] = 1.0 / factorial;
        i += 1;
    }
    c
};

#[inline]
fn check_order(k: usize) -> Result<(), SciOxideError> {
    if k <= MAX_ORDER {
        Ok(())
    } else {
        Err(SciOxideError::invalid_input(
            crate::argument!("k"),
            InvalidInputReason::OutOfRange,
            "the supported scalar phi orders are 0 through 6",
        ))
    }
}

// A short polynomial in the common small-argument cases. With |z| ≤ 1/8,
// even the second derivative's tail after degree 11 is below 2e-20 relative
// to its constant term. On the larger disks bound the tail by the first
// omitted term times 1/(1 - |z|/(degree + 1)).
#[inline]
fn degree(radius: f64) -> usize {
    if radius <= 0.125 {
        11
    } else if radius <= 1.0 {
        20
    } else if radius <= 4.0 {
        34
    } else {
        47
    }
}

// In binary32 the extra bits of the binary64 working precision allow an
// earlier switch to recurrence. Higher k amplifies subtraction errors longer.
fn crossover<S: RealScalar>(k: usize) -> f64 {
    if S::MANTISSA_DIGITS == 24 {
        0.5 * k as f64
    } else {
        k as f64 + 1.0
    }
}

// For x = -r + z expand exp((1-t)x) = exp(-r) exp(rt) exp((1-t)z)
// in the integral for φₖ. Both series have positive terms for 0 ≤ z ≤ 8.
// After integration the coefficient of zʲ in φₖ′ is the sum over h of
// exp(-r) rʰ/h! · (j+1)(k+h-1)! / ((k-1)!(k+h+j+1)!).
// Sum the Poisson weights in reverse order. The omitted masses after
// h = 71 (r ≤ 16) and j = 47 (z ≤ 8) are below 2e-24 and 8e-22.
type Moments = [[[f64; 2]; 48]; MAX_ORDER];

const fn moments(r: f64, exp_neg_r: f64) -> Moments {
    let mut table = [[[0.0; 2]; 48]; MAX_ORDER];
    let mut weights = [1.0; 72];
    let mut h = 1;
    let mut power = 1.0;
    while h < 72 {
        power *= r;
        weights[h] = power * COEFFICIENT[h];
        h += 1;
    }
    let mut k = 1;
    while k <= MAX_ORDER {
        let mut h = 72;
        while h > 0 {
            h -= 1;
            let n = (k + h) as f64;
            let weight = weights[h];
            let mut a = weight * COEFFICIENT[k - 1] / (n * (n + 1.0));
            let mut j = 0;
            while j < 48 {
                table[k - 1][j][0] += a * (j + 1) as f64;
                a /= n + (j + 2) as f64;
                table[k - 1][j][1] += a * ((j + 1) * (j + 2)) as f64;
                j += 1;
            }
        }
        let mut j = 0;
        while j < 48 {
            table[k - 1][j][0] *= exp_neg_r;
            table[k - 1][j][1] *= exp_neg_r;
            j += 1;
        }
        k += 1;
    }
    table
}

const NEAR: Moments = moments(8.0, 0.000_335_462_627_902_511_85);
const FAR: Moments = moments(16.0, 1.125_351_747_192_591_2e-7);

// Hoist coefficient scaling and the integer conversions out of the lane loop.
const SERIES: [[[f64; 3]; 48]; MAX_ORDER] = {
    let mut table = [[[0.; 3]; 48]; MAX_ORDER];
    let mut k = 1;
    while k <= MAX_ORDER {
        let mut j = 0;
        while j < 48 {
            table[k - 1][j] = [
                COEFFICIENT[k + j],
                (j + 1) as f64 * COEFFICIENT[k + j + 1],
                ((j + 1) * (j + 2)) as f64 * COEFFICIENT[k + j + 2],
            ];
            j += 1;
        }
        k += 1;
    }
    table
};

// Independent Horner chains, with lanes in the inner loop. D counts the
// requested rows, including the value. For k = 1 exprel supplies the value.
#[inline(always)]
fn taylor<const W: usize, const D: usize>(k: usize, x: [f64; W], degree: usize) -> [[f64; W]; 3] {
    let mut v = [0.; W];
    let mut d = [0.; W];
    let mut dd = [0.; W];
    for (j, &[a, b, c]) in SERIES[k - 1][..=degree].iter().enumerate().rev() {
        // Reset the tail of small lanes at degree 11 to preserve exactly
        // the same rounding as a scalar call in a mixed pack.
        for (i, &z) in x.iter().enumerate() {
            let z = if W > 1 && j == 11 && z.abs() <= 0.125 {
                0.0
            } else {
                z
            };
            if k != 1 {
                v[i] = v[i] * z + a;
            }
            if D >= 2 {
                d[i] = d[i] * z + b;
            }
            if D >= 3 {
                dd[i] = dd[i] * z + c;
            }
        }
    }
    if k == 1 {
        v = x.map(|z| crate::exprel(z).unwrap_or(f64::NAN));
    }
    [v, d, dd]
}

#[inline]
fn real<const D: usize, S: RealScalar>(k: usize, x: S) -> Result<[f64; 3], SciOxideError> {
    let x = input(x)?;
    if k == 0 {
        return Ok([RealScalar::exp(x); 3]);
    }
    if x == 0.0 {
        return Ok([COEFFICIENT[k], COEFFICIENT[k + 1], 2.0 * COEFFICIENT[k + 2]]);
    }
    if x > 700.0 {
        // The polynomial subtracted from exp(x) is negligible here. Divide
        // between half exponentials, even when φ₁ itself would overflow.
        let e = RealScalar::exp(x * 0.5);
        let v = if k == 1 {
            crate::exprel(x)?
        } else {
            (0..k).fold(e, |v, _| v / x) * e
        };
        let d = v * (1.0 - k as f64 / x);
        return Ok([v, d, d * (1.0 - (k + 1) as f64 / x) + v / x]);
    }
    let radius = x.abs();
    if radius < crossover::<S>(k) {
        if D == 1 {
            let v = COEFFICIENT[k..=k + degree(radius)]
                .iter()
                .rev()
                .fold(0.0, |v, &c| v * x + c);
            return Ok([v, 0., 0.]);
        }
        return Ok(taylor::<1, D>(k, [x], degree(radius)).map(|[v]| v));
    }
    if D >= 2 && x < 0.0 {
        let mut v = crate::exprel(x)?;
        // Differentiating x φᵢ = φᵢ₋₁ − 1/(i−1)! avoids cancellation as x → −∞.
        let e = RealScalar::exp(x);
        let mut d = (e - v) / x;
        let mut dd = if D == 3 { (e - 2.0 * d) / x } else { 0.0 };
        for &constant in &COEFFICIENT[1..k] {
            v = (v - constant) / x;
            d = (d - v) / x;
            if D == 3 {
                dd = (dd - 2.0 * d) / x;
            }
        }
        return Ok([v, d, dd]);
    }
    // Once x ≥ k+1 the exponential dominates its first k terms.
    // Subtract the polynomial once and divide once to avoid carrying
    // the rounding errors of k successive divisions into the derivatives.
    let v = if k > 1 && x >= (k + 1) as f64 {
        let p = COEFFICIENT[..k].iter().rev().fold(0.0, |p, &c| p * x + c);
        let power = (0..k).fold(1.0, |v, _| v * x);
        (RealScalar::exp(x) - p) / power
    } else {
        COEFFICIENT[1..k]
            .iter()
            .fold(crate::exprel(x)?, |v, &c| (v - c) / x)
    };
    // x φₖ′ = (x−k)φₖ + 1/(k−1)!. On the positive binary64 recurrence
    // branch x ≥ k+1, so both numerators sum nonnegative terms. No second
    // exponential is needed. The binary32 branch has 29 guard bits.
    let shift = x - k as f64;
    let d = (shift * v + COEFFICIENT[k - 1]) / x;
    let dd = ((shift - 1.0) * d + v) / x;
    Ok([v, d, dd])
}

fn complex<S: RealScalar>(k: usize, z: Complex<f64>) -> Result<Complex<f64>, SciOxideError> {
    if k == 0 {
        return Ok(z.exp());
    }
    if z.re > 700.0 {
        // Large imaginary components can make even the subtracted polynomial
        // significant. Keep both components scaled until the final division.
        let (sin, cos) = RealScalar::sin_cos(z.im);
        let mut v = ScaledValue::from_value(Complex::new(cos, sin))?
            .mul_real(Scaled::from_log(1.0, z.re)?)?;
        let divisor = ScaledValue::from_value(z)?;
        for &c in &COEFFICIENT[..k] {
            v = v
                .sub(ScaledValue::from_value(Complex::new(c, 0.0))?)?
                .div(divisor)?;
        }
        return v.round();
    }
    let radius = z.norm();
    if radius < crossover::<S>(k) {
        return Ok(COEFFICIENT[k..=k + degree(radius)]
            .iter()
            .rev()
            .fold(Complex::new(0.0, 0.0), |v, &c| v * z + Complex::new(c, 0.0)));
    }
    Ok(COEFFICIENT[1..k]
        .iter()
        .fold(crate::exprel(z)?, |v, &c| (v - Complex::new(c, 0.0)) / z))
}

/// Computes the entire function `φₖ(z) = Σⱼ≥₀ zʲ/(j+k)!` for `0 ≤ k ≤ 6`.
///
/// `φ₀` is the exponential, `φ₁` is [`crate::exprel`] and `φₖ(0) = 1/k!`.
/// For larger orders a Taylor polynomial near zero and the recurrence
/// `φₖ(z) = (φₖ₋₁(z) − 1/(k−1)!)/z` elsewhere use binary64 arithmetic.
/// For real `k+1 ≤ x ≤ 700`, subtract the first `k` terms of the exponential
/// series from `exp(x)` and divide by `xᵏ` once.
/// The switch radius is `k/2` for binary32 and `k+1` for binary64.
/// Cost is bounded by 48 polynomial terms or six recurrence steps, without allocation.
///
/// # Accuracy
///
/// On the independent reference grid (both widths, switch neighbors, small
/// arguments, negative tails and large positive real arguments), real values
/// were within 3 ulps through order six. Complex
/// errors in modulus were below `4 max(ε M, η)`, where `M` is the larger
/// absolute reference component, `ε` machine epsilon and `η` the least positive
/// subnormal. These are grid measurements. Relative errors can grow near zeros.
///
/// # Errors
///
/// - `InvalidInput` (`k`, `OutOfRange`) for orders above six.
/// - `NonFinite` for a non-finite input component.
/// - `NumericalInstability` for overflow.
///
/// # Examples
///
/// ```
/// use scioxide_core::phi_function;
/// assert_eq!(phi_function(2, 0.0_f64)?, 0.5);
/// assert!((phi_function(2, 1e-10_f64)? - (0.5 + 1e-10 / 6.0)).abs() < 2e-16);
/// # Ok::<(), scioxide_core::SciOxideError>(())
/// ```
///
/// # References
///
/// M. Hochbruck and A. Ostermann, [Exponential integrators](https://doi.org/10.1017/S0962492910000048),
/// *Acta Numerica* 19 (2010), equations (2.10)–(2.11).
#[inline]
pub fn phi_function<T: NumericScalar>(k: usize, z: T) -> Result<T, SciOxideError> {
    check_order(k)?;
    if k == 1 {
        return crate::exprel(z);
    }
    if T::IS_REAL {
        let [v, ..] = real::<1, _>(k, z.real_component())?;
        return Ok(T::from_real(output(v)?));
    }
    let z = Complex::new(input(z.real_component())?, input(z.imaginary_component())?);
    let v = complex::<T::Real>(k, z)?;
    Ok(T::from_components(output(v.re)?, output(v.im)?))
}

/// Computes `[φₖ(x), φₖ′(x), φₖ″(x)]` together for real `x`.
///
/// Uses the series and recurrence of [`crate::phi_function`] differentiated
/// twice, in constant storage. At zero derivative `m` is `m!/(k+m)!`.
/// For `−b ≤ x < −1` expand the integral of `exp((1−t)x) tᵏ⁻¹/(k−1)!`
/// over `0 ≤ t ≤ 1` about −8 or −16 so the derivative terms are positive.
/// The cutoff `b` is 2 for `k = 1`, 8 for `k = 2, 3` and 16 for `k = 4…6`.
/// On the independent reference grid both derivatives were within 4 ulps
/// for `k ≤ 3` and 6 ulps for `k ≤ 6`. These measurements are grid specific.
///
/// # Errors
///
/// Returns the errors of [`crate::phi_function`] for the same arguments.
///
/// ```
/// let p = scioxide_core::backend::real_phi_with_derivatives(1, 0.0_f64)?;
/// assert_eq!(p, [1.0, 0.5, 1.0 / 3.0]);
/// # Ok::<(), scioxide_core::SciOxideError>(())
/// ```
pub fn real_phi_with_derivatives<S: RealScalar>(k: usize, x: S) -> Result<[S; 3], SciOxideError> {
    derivatives::<3, S>(k, x)
}

#[inline]
fn derivatives<const D: usize, S: RealScalar>(k: usize, x: S) -> Result<[S; 3], SciOxideError> {
    check_order(k)?;
    let z = x.into_f64();
    // In the negative recurrence each subtraction can amplify the previous
    // rounding error. The first order has no recurrence steps after exprel.
    let limit = match k {
        1 => 2.0,
        2 | 3 => 8.0,
        _ => 16.0,
    };
    if k > 0 && (-limit..-1.0).contains(&z) {
        let (t, coefficients) = if z < -8.0 {
            (z + 16.0, &FAR[k - 1])
        } else {
            (z + 8.0, &NEAR[k - 1])
        };
        let mut d = 0.0;
        let mut dd = 0.0;
        let t2 = t * t;
        let t4 = t2 * t2;
        for block in coefficients.chunks_exact(4).rev() {
            let eval =
                |i: usize| (block[0][i] + t * block[1][i]) + t2 * (block[2][i] + t * block[3][i]);
            d = eval(0) + t4 * d;
            if D == 3 {
                dd = eval(1) + t4 * dd;
            }
        }
        return Ok([phi_function(k, x)?, output(d)?, output(dd)?]);
    }
    let [v, d, dd] = real::<D, _>(k, x)?;
    Ok([
        output(v)?,
        output(d)?,
        if D == 3 { output(dd)? } else { S::ZERO },
    ])
}

/// Evaluates real φ-functions and up to two derivatives in independent lanes.
///
/// Row `m` is the ordinary derivative of order `m`, starting with the value.
/// The row count `D` must be 1, 2 or 3. Errors of [`crate::phi_function`]
/// give NaN in the affected lane. All lanes share the Horner loop when they
/// use the same small-argument polynomial. Other inputs use the scalar
/// routines with the same rounding. Work and stack space are linear in `W`.
///
/// ```
/// use scioxide_core::backend::real_phi_batch;
/// let [v, d] = real_phi_batch::<_, 2, 2>(2, [0.0_f64, f64::NAN]);
/// assert_eq!((v[0], d[0]), (0.5, 1.0 / 6.0));
/// assert!(v[1].is_nan() && d[1].is_nan());
/// ```
#[inline]
#[must_use]
pub fn real_phi_batch<S: RealScalar, const W: usize, const D: usize>(
    k: usize,
    x: [S; W],
) -> [[S; W]; D] {
    const { assert!(D >= 1 && D <= 3, "a phi batch has one to three rows") };
    if W > 1 && (1..=MAX_ORDER).contains(&k) && (k != 1 || D > 1) {
        let z = x.map(S::into_f64);
        let limit = crossover::<S>(k);
        let small = z.iter().all(|x| x.abs() <= 0.125);
        if small || z.iter().all(|x| x.abs() <= 1.0 && x.abs() < limit) {
            let rows = taylor::<W, D>(k, z, if small { 11 } else { 20 });
            return core::array::from_fn(|i| rows[i].map(S::from_f64_ieee));
        }
    }
    let mut rows = [[S::ZERO; W]; D];
    for (lane, arg) in x.into_iter().enumerate() {
        if D == 1 {
            rows[0][lane] = phi_function(k, arg).unwrap_or(S::NAN);
        } else {
            let local = derivatives::<D, S>(k, arg).unwrap_or([S::NAN; 3]);
            for (row, value) in rows.iter_mut().zip(local) {
                row[lane] = value;
            }
        }
    }
    rows
}
