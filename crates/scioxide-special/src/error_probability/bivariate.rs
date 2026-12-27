//! Bivariate normal probabilities by quadrature in the correlation.

use super::{error_fn::erf, probability::normal_quantile_kernel, real_faddeeva::erfcx};
use crate::result::{Bound, Evaluation};
use crate::support::{PROBABILITY_ERRORS, Work, check_finite, require_finite_param};
use crate::{ProbabilityOptions, SpecialFunctionResult, normal_cdf, normal_interval};
use core::f64::consts::{FRAC_1_SQRT_2, TAU};
use scioxide_core::{RealScalar, SciOxideError, algorithm_component, argument};

// Genz's switch from integrating out of independence to integrating
// back from the nearer endpoint of the correlation interval.
const HIGH_CORRELATION: f64 = 0.925;

crate::dispatch::entry! {
    #[doc = crate::dispatch::entry!(@operation, r###"Computes the standard bivariate normal CDF `P(X ≤ x, Y ≤ y)`.

Both marginals are standard normal and `rho = ρ` is their correlation.
For marginal probabilities instead of thresholds use [`normal_copula_cdf`](crate::normal_copula_cdf).
For `ρ = 0` the result is `Φ(x) Φ(y)`, for `ρ = 1` it is `Φ(min(x, y))` and
for `ρ = −1` it is the standard normal mass of `[−y, x]`, zero if `x ≤ −y`.

Genz's deterministic quadrature uses 6, 12 or 20 Gauss–Legendre points with
switches at `|ρ| = 0.3` and `0.75`. Above `0.925` the integral starts at perfect
correlation and the singular part is integrated analytically. Time and storage
are bounded, without allocation. Binary32 rounds once after binary64 evaluation.
Each node and each univariate probability or scaled tail costs one work unit.
The detailed result has no derivative.

# Examples

```
let p = scioxide_special::bivariate_normal_cdf(0.0_f64, 0.0, 0.5)?;
assert!((p - 1.0 / 3.0).abs() < 1e-15);
# Ok::<(), scioxide_core::SciOxideError>(())
```"###, r###"
The absolute error on the [reference grid](crate#accuracy) is at most `1e−15`
in binary64. The calibrated absolute estimate allows `8ε` plus destination
rounding. Relative accuracy can be poor for very small probabilities."###, r###"
A correlation outside `[−1, 1]` gives `DomainError` with `OutsideDomain`.
Insufficient budget for the complete quadrature gives `ConvergenceFailure`
with `IterationLimit`.

# References

- A. Genz, [Numerical computation of rectangular bivariate and trivariate normal
  and t probabilities](https://doi.org/10.1023/B:STCO.0000035304.20635.31),
  *Statistics and Computing* 14, 251–260, 2004.
- Z. Drezner and G. O. Wesolowsky, On the computation of the bivariate
  normal integral, *J. Statist. Comput. Simul.* 35, 101–107, 1990."###)]
    pub bivariate_normal_cdf [S: RealScalar] (x: S, y: S, rho: S) -> S
    where [];
    options options: ProbabilityOptions;
    detailed bivariate_normal_cdf_with_options -> SpecialFunctionResult<S>;
    evaluate |options, context| { evaluate(x, y, rho, options) }
}

crate::dispatch::entry! {
    #[doc = crate::dispatch::entry!(@operation, r###"Computes the Gaussian copula CDF of two marginal probabilities.

For `u, v ∈ [0, 1]`, correlation `ρ = rho ∈ [−1, 1]`, standard normal CDF
`Φ` and [bivariate normal CDF](crate::bivariate_normal_cdf) `Φ₂`,

```text
C(u, v; ρ) = Φ₂(Φ⁻¹(u), Φ⁻¹(v); ρ).
```

A zero margin gives zero and a unit margin leaves the other probability.
At `ρ = 1` the value is `min(u, v)`, at `ρ = −1` it is `max(0, u + v − 1)`.
These identities use no work units. Independence costs one unit for `uv`.
Otherwise two [quantiles](crate::normal_quantile) and Genz's quadrature
cost one unit per quantile, node and scaled tail. The calculation uses
bounded time and no allocation. Binary32 rounds once after binary64
evaluation. The detailed result has no derivative.

# Examples

```
let p = scioxide_special::normal_copula_cdf(0.5_f64, 0.5, 0.5)?;
assert!((p - 1.0 / 3.0).abs() < 1e-15);
# Ok::<(), scioxide_core::SciOxideError>(())
```"###, r###"
The binary64 absolute error on the [reference grid](crate#accuracy) is at
most `1e−15`. The quadrature estimate allows `8ε` plus destination rounding.
Small probabilities can have large relative errors."###, r###"
An argument outside its interval gives `DomainError` with `OutsideDomain`.
An insufficient budget gives `ConvergenceFailure` with `IterationLimit`.

# References

- A. Genz, [Numerical computation of rectangular bivariate and trivariate normal
  and t probabilities](https://doi.org/10.1023/B:STCO.0000035304.20635.31),
  *Statistics and Computing* 14, 251–260, 2004."###)]
    pub normal_copula_cdf [S: RealScalar] (u: S, v: S, rho: S) -> S
    where [];
    options options: ProbabilityOptions;
    detailed normal_copula_cdf_with_options -> SpecialFunctionResult<S>;
    evaluate |options, context| { copula(u, v, rho, options) }
}

fn check_correlation<S: RealScalar>(rho: S) -> Result<(), SciOxideError> {
    require_finite_param(rho, "correlation must be finite")?;
    if rho.abs() > S::ONE {
        return Err(PROBABILITY_ERRORS.outside(argument!("rho")));
    }
    Ok(())
}

fn copula<S: RealScalar>(
    u: S,
    v: S,
    rho: S,
    options: ProbabilityOptions,
) -> Result<Evaluation<S>, SciOxideError> {
    if let Some(result) = crate::support::delegate_f32::<S, _, _>(
        || copula(u.into_f64(), v.into_f64(), rho.into_f64(), options),
        |wide| wide.narrow(),
    ) {
        return result;
    }
    require_finite_param(u, "first marginal probability must be finite")?;
    require_finite_param(v, "second marginal probability must be finite")?;
    check_correlation(rho)?;
    if !(S::ZERO..=S::ONE).contains(&u) {
        return Err(PROBABILITY_ERRORS.outside(argument!("u")));
    }
    if !(S::ZERO..=S::ONE).contains(&v) {
        return Err(PROBABILITY_ERRORS.outside(argument!("v")));
    }
    let (lo, hi, r) = (u.min(v).into_f64(), u.max(v).into_f64(), rho.into_f64());
    // If the lower Fréchet bound is positive then hi ≥ 1/2, so 1−hi
    // is exact. Adding u and v first could erase the entire excess.
    let lower = (lo - (1.0 - hi)).max(0.0);
    let mut work = Work::new(options.iteration_budget().get());
    let (value, bound) = if lo == 0.0 || hi == 1.0 || r.abs() == 1.0 {
        let exact = if r == -1.0 { lower } else { lo };
        (S::from_f64_ieee(exact), Bound::exact())
    } else if r == 0.0 {
        work.try_step()?;
        let product = u * v;
        (product, Bound::rounded(product))
    } else {
        work.steps(2)?;
        let (x, y) = (normal_quantile_kernel(lo)?, normal_quantile_kernel(hi)?);
        let base = if r.abs() <= HIGH_CORRELATION {
            lo * hi
        } else if r > 0.0 {
            lo
        } else {
            lower
        };
        let value = check_finite(correlated(x, y, r, base, &mut work)?)?;
        (
            S::from_f64_ieee(value.clamp(lower, lo)),
            Bound::calibrated_absolute(S::from_f64_ieee(8.0 * f64::EPSILON)),
        )
    };
    super::probability::finish(
        value,
        bound,
        &work,
        algorithm_component!("normal_copula_cdf"),
    )
}

fn evaluate<S: RealScalar>(
    x: S,
    y: S,
    rho: S,
    options: ProbabilityOptions,
) -> Result<Evaluation<S>, SciOxideError> {
    if let Some(result) = crate::support::delegate_f32::<S, _, _>(
        || evaluate::<f64>(x.into_f64(), y.into_f64(), rho.into_f64(), options),
        |wide| wide.narrow(),
    ) {
        return result;
    }
    require_finite_param(x, "first normal threshold must be finite")?;
    require_finite_param(y, "second normal threshold must be finite")?;
    check_correlation(rho)?;
    let mut work = Work::new(options.iteration_budget().get());
    let (x, y, r) = (x.into_f64(), y.into_f64(), rho.into_f64());
    let value = check_finite(cdf(x, y, r, &mut work)?)?;
    // The subtraction for negative correlation can lose the last bits of a small mass.
    let bound = if r == -1.0 && x <= -y {
        Bound::exact()
    } else {
        Bound::calibrated_absolute(S::from_f64_ieee(8.0 * f64::EPSILON))
    };
    super::probability::finish(
        S::from_f64_ieee(value.clamp(0.0, 1.0)),
        bound,
        &work,
        algorithm_component!("bivariate_normal_cdf"),
    )
}

// Positive nodes of Gauss–Legendre rules on [−1,1]. Independently
// generated with mpmath 1.3.0 gauss_quadrature(n, "legendre"), 100 dps.
const GL6: &[(f64, f64)] = &[
    (0.2386191860831969, 0.46791393457269104),
    (0.6612093864662645, 0.3607615730481386),
    (0.932469514203152, 0.17132449237917036),
];
const GL12: &[(f64, f64)] = &[
    (0.1252334085114689, 0.24914704581340277),
    (0.3678314989981802, 0.2334925365383548),
    (0.5873179542866175, 0.20316742672306592),
    (0.7699026741943047, 0.16007832854334622),
    (0.9041172563704749, 0.10693932599531843),
    (0.9815606342467192, 0.04717533638651183),
];
const GL20: &[(f64, f64)] = &[
    (0.07652652113349734, 0.15275338713072584),
    (0.22778585114164507, 0.14917298647260374),
    (0.37370608871541955, 0.14209610931838204),
    (0.5108670019508271, 0.13168863844917664),
    (0.636053680726515, 0.11819453196151841),
    (0.7463319064601508, 0.10193011981724044),
    (0.8391169718222188, 0.08327674157670475),
    (0.912234428251326, 0.06267204833410907),
    (0.9639719272779138, 0.04060142980038694),
    (0.9931285991850949, 0.017614007139152118),
];

fn integrate(
    rule: &[(f64, f64)],
    end: f64,
    work: &mut Work,
    f: impl Fn(f64) -> f64,
) -> Result<f64, SciOxideError> {
    work.steps(2 * rule.len())?;
    let half = 0.5 * end;
    Ok(half
        * rule
            .iter()
            .map(|&(x, w)| w * (f(half * (1.0 - x)) + f(half * (1.0 + x))))
            .sum::<f64>())
}

// At −1 the thresholds are endpoints in their own right. In particular,
// turning two widely separated endpoints into a midpoint can erase one.
fn perfect(x: f64, y: f64, r: f64, work: &mut Work) -> Result<f64, SciOxideError> {
    if r > 0.0 || x.max(y) > 39.0 {
        work.try_step()?;
        return normal_cdf(x.min(y));
    }
    if x <= -y {
        return Ok(0.0);
    }
    if x >= 0.0 && y >= 0.0 {
        work.steps(2)?;
        return Ok(0.5 * (erf(x * FRAC_1_SQRT_2)? + erf(y * FRAC_1_SQRT_2)?));
    }
    let lo = -x.min(y);
    let hi = x.max(y);
    let half = (hi - lo) * 0.5;
    if half * (1.0 + lo) < 0.5 {
        work.try_step()?;
        return normal_interval(lo + half, half);
    }
    work.steps(2)?;
    Ok(normal_cdf(-lo)? - normal_cdf(-hi)?)
}

fn cdf(x: f64, y: f64, r: f64, work: &mut Work) -> Result<f64, SciOxideError> {
    if r.abs() == 1.0 {
        return perfect(x, y, r, work);
    }
    // Beyond 39 the omitted marginal tail rounds to zero. This also
    // keeps every product of thresholds in the quadrature finite.
    if x.min(y) < -39.0 {
        return Ok(0.0);
    }
    if x.max(y) > 39.0 {
        work.try_step()?;
        return normal_cdf(x.min(y));
    }
    let base = if r.abs() > HIGH_CORRELATION {
        perfect(x, y, r, work)?
    } else {
        work.steps(2)?;
        normal_cdf(x)? * normal_cdf(y)?
    };
    if r == 0.0 {
        return Ok(base);
    }
    correlated(x, y, r, base, work)
}

// Integrate from the known CDF at independence or perfect correlation.
fn correlated(x: f64, y: f64, r: f64, base: f64, work: &mut Work) -> Result<f64, SciOxideError> {
    if r.abs() > HIGH_CORRELATION {
        let width = ((1.0 - r) * (1.0 + r)).sqrt();
        let sign = r.signum();
        return Ok(base - sign * singular_integral(x, sign * y, width, work)? / TAU);
    }
    let rule = if r.abs() < 0.3 {
        GL6
    } else if r.abs() < 0.75 {
        GL12
    } else {
        GL20
    };
    let half_square = 0.5 * (x * x + y * y);
    let product = x * y;
    // Plackett's derivative with respect to correlation, r = sin(θ).
    let angle = integrate(rule, r.asin(), work, |theta| {
        let s = theta.sin();
        ((product * s - half_square) / ((1.0 - s) * (1.0 + s))).exp()
    })?;
    Ok(base + angle / TAU)
}

// Substitute v = √(1−r²). Extract E(v) = exp(−(xy + (x−y)²/v²)/2)
// from the integrand, then integrate the first three even terms of
// the remaining smooth factor analytically. Only the remainder needs nodes.
fn singular_integral(x: f64, y: f64, a: f64, work: &mut Work) -> Result<f64, SciOxideError> {
    let p = x * y;
    let d = (x - y).abs();
    let d2 = d * d;
    let z = d / a;
    let e = (-0.5 * (p + z * z)).exp();
    if e == 0.0 {
        return Ok(0.0);
    }
    let c2 = 0.5 - p / 8.0;
    let c4 = 0.375 - p / 8.0 + p * p / 128.0;

    // I_n = ∫₀ᵃ vⁿ E(v) dv. Integration by parts gives
    // (n+1) I_n = aⁿ⁺¹ E(a) − d² I_(n−2) for n ≥ 2.
    work.try_step()?;
    let i0 = e * (a - d * 1.253_314_137_315_500_3 * erfcx(z * FRAC_1_SQRT_2));
    let a3e = a * a * a * e;
    let i2 = (a3e - d2 * i0) / 3.0;
    let i4 = (a * a * a3e - d2 * i2) / 5.0;
    let rest = integrate(GL20, a, work, |v| {
        let v2 = v * v;
        let r = (1.0 - v2).sqrt();
        let exponent = -0.5 * d2 / v2;
        (exponent - p / (1.0 + r)).exp() / r
            - (exponent - 0.5 * p).exp() * (1.0 + v2 * (c2 + v2 * c4))
    })?;
    Ok(i0 + c2 * i2 + c4 * i4 + rest)
}
