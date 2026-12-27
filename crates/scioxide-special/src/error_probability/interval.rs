//! Standard normal mass with the centre and half-width supplied independently.

use super::{error_fn::erf, probability::normal_half_square, real_faddeeva::erfcx};
use crate::result::{Bound, Evaluation, Projection};
use crate::support::{
    PROBABILITY_ERRORS, check_finite, constants::LOG_SQRT_TWO_PI, require_finite_param, wide::Wide,
};
use crate::{ProbabilityOptions, SpecialFunctionResult, SpecialFunctionTermination};
use core::f64::consts::FRAC_1_SQRT_2;
use scioxide_core::{
    RealScalar, SciOxideError, algorithm_id, argument, backend::two_sum, log1mexp,
};

crate::dispatch::entry! {
    #[doc = crate::dispatch::entry!(@operation, r###"Computes the probability that a standard normal variable lies within `half_width` of `center`.

For `m = center`, `h = half_width ≥ 0` and the standard normal CDF `Φ`, the result is
`Φ(m + h) − Φ(m − h)`. A zero width gives zero. When `h(1 + |m|) < 1/2`, a ten-term
Hermite expansion integrates the density about `m`, even if both endpoints round to
the same number. Wider intervals use [`erf`](crate::erf) near zero or a difference
of tails with compensated exponents. Use [`normal_log_interval`] for small masses.

The calculation uses constant time and storage without allocation. The detailed form
charges one work unit for positive width and publishes no derivative. Binary32 inputs
are widened for evaluation and the result is rounded once.

# Examples

```
let h = 2.0_f64.powi(-60);
let p = scioxide_special::normal_interval(1.0, h)?;
assert!((p / (2.0 * h) - 0.241_970_724_519_143_37).abs() < 1e-15);
# Ok::<(), scioxide_core::SciOxideError>(())
```"###, r###"
Within 8 ulps for normal binary64 results on the [reference grid](crate#accuracy).
The detailed estimate uses the calibrated 64-unit normal probability envelope."###, r###"
A negative half-width gives `DomainError` with `OutsideDomain`.

# References

- NIST DLMF [18.5](https://dlmf.nist.gov/18.5) and [18.9](https://dlmf.nist.gov/18.9),
  Hermite polynomials and recurrences."###)]
    #[inline]
    pub normal_interval [S: RealScalar] (center: S, half_width: S) -> S
    where [];
    options options: ProbabilityOptions;
    detailed normal_interval_with_options -> SpecialFunctionResult<S>;
    value { plain(center, half_width, Form::Mass) }
    report { report(center, half_width, Form::Mass, options)?.publish() }
}

crate::dispatch::entry! {
    #[doc = crate::dispatch::entry!(@operation, r###"Computes the natural logarithm of [`normal_interval`] directly.

The arguments and regimes are those of [`normal_interval`]. Zero width returns
`−∞`. The narrow expansion sums logarithms of its factors. For two positive
endpoints the log ratio of their upper tails retains the exponent difference
`−2·center·half_width`, even when the individual logarithms round to the same value.
[`log1mexp`](scioxide_core::log1mexp) forms the logarithm of the remaining fraction.

Time and storage are constant, without allocation. The detailed form charges one
work unit for positive width and publishes no derivative. Binary32 rounds once
after binary64 evaluation.

# Examples

```
let log_p = scioxide_special::normal_log_interval(30.0_f64, 1e-130)?;
assert!((log_p + 749.561_853_441_870_7).abs() < 1e-12);
# Ok::<(), scioxide_core::SciOxideError>(())
```"###, r###"
The detailed estimate is calibrated in natural-log units on the
[reference grid](crate#accuracy)."###, r###"
A negative half-width gives `DomainError` with `OutsideDomain`. A finite logarithm
outside the scalar range gives `NumericalInstability` with `Overflow` on projection.

# References

- See [`normal_interval`] and [`scioxide_core::log1mexp`]."###)]
    #[inline]
    pub normal_log_interval [S: RealScalar] (center: S, half_width: S) -> S
    where [];
    options options: ProbabilityOptions;
    detailed normal_log_interval_with_options -> SpecialFunctionResult<S>;
    value { plain(center, half_width, Form::LogMass) }
    report { report(center, half_width, Form::LogMass, options)?.publish() }
}

#[derive(Clone, Copy)]
enum Form {
    Mass,
    LogMass,
}

#[inline]
fn plain<S: RealScalar>(m: S, h: S, form: Form) -> Result<S, SciOxideError> {
    let regime = Regime::new(m.into_f64(), h.into_f64())?;
    let value = match (form, regime) {
        (Form::Mass, None) => return Ok(S::ZERO),
        (Form::LogMass, None) => return Ok(S::NEG_INFINITY),
        (Form::Mass, Some(region)) => region.mass()?,
        (Form::LogMass, Some(region)) => region.log_mass()?,
    };
    let narrowed = S::from_f64_ieee(value);
    if narrowed.is_infinite() {
        return Err(crate::result::projection_error(
            crate::ScalarRepresentation::Overflow,
        ));
    }
    check_finite(narrowed)
}

fn report<S: RealScalar>(
    m: S,
    h: S,
    form: Form,
    options: ProbabilityOptions,
) -> Result<Evaluation<S>, SciOxideError> {
    if let Some(result) = crate::support::delegate_f32::<S, _, _>(
        || report(m.into_f64(), h.into_f64(), form, options),
        |wide| wide.narrow(),
    ) {
        return result;
    }
    let id = match form {
        Form::Mass => algorithm_id!("probability", "normal_interval", 1),
        Form::LogMass => algorithm_id!("probability", "normal_log_interval", 1),
    };
    let value = plain(m, h, form)?;
    if h == S::ZERO {
        return Ok(match form {
            Form::Mass => Evaluation::exact(value, None, id, 0),
            Form::LogMass => Evaluation::limit(value, id),
        });
    }
    crate::support::admit_family_work(1, options.iteration_budget())?;
    // Preserve small magnitudes independently of scalar underflow when the
    // logarithm still determines a meaningful scaled significand.
    // Beyond this many standard deviations even 64ε·(m−h)²/2 exceeds 1/2.
    let distance = m.abs().into_f64() - h.into_f64();
    if matches!(form, Form::Mass)
        && value < S::MIN_POSITIVE
        && distance < 1.0 / (8.0 * f64::SQRT_EPSILON)
    {
        let log = plain(m, h, Form::LogMass)?;
        let bound = Bound::envelope(log, 64.0)?;
        if bound.absolute < S::HALF {
            return Ok(Evaluation::logarithmic(
                S::ONE,
                log,
                bound,
                Projection::Direct(value, Bound::envelope(value, 68.0)?),
                id,
                1,
            ));
        }
    }
    let units = if value.abs() < S::MIN_POSITIVE {
        68.0
    } else {
        64.0
    };
    Ok(Evaluation::calibrated(
        value,
        units,
        id,
        1,
        SpecialFunctionTermination::Converged,
    ))
}

// Return the correction to 1 in the average density divided by φ(m).
// uₙ = Heₙ(m) hⁿ/n! satisfies n uₙ = mh uₙ₋₁ − h² uₙ₋₂.
// Only the even orders contribute, with integral weight 1/(n+1).
#[inline]
fn correction(m: f64, h: f64) -> f64 {
    let mh = m * h;
    let hh = h * h;
    let mut even = 1.0;
    let mut odd = mh;
    let mut sum = 0.0;
    for j in 1..10 {
        let n = f64::from(2 * j);
        even = (mh * odd - hh * even) / n;
        odd = (mh * even - hh * odd) / (n + 1.0);
        sum += even / (n + 1.0);
    }
    sum
}

#[inline]
fn endpoint(m: f64, delta: f64) -> Wide {
    let (hi, lo) = two_sum(m, delta);
    Wide { hi, lo }
}

// Q(x) = factor(x) exp(−x²/2). Only the exponent is ill-conditioned.
#[inline]
fn factor(x: f64) -> f64 {
    0.5 * erfcx(x * FRAC_1_SQRT_2)
}

#[inline]
fn tail(x: Wide) -> Result<f64, SciOxideError> {
    if x.hi > 39.0 {
        return Ok(0.0);
    }
    let square = normal_half_square(x.hi)?;
    let base = (-square.hi).exp();
    Ok((base - base * (square.lo + x.hi * x.lo)) * factor(x.hi))
}

// Formula for positive width, after reflecting the center to m ≥ 0.
#[derive(Clone, Copy)]
enum Regime {
    Narrow { m: f64, h: f64 },
    Central { a: Wide, b: Wide },
    Tail { a: Wide, b: Wide, decay: f64 },
}

impl Regime {
    #[inline]
    fn new(m: f64, h: f64) -> Result<Option<Self>, SciOxideError> {
        require_finite_param(m, "normal interval center must be finite")?;
        require_finite_param(h, "normal interval half-width must be finite")?;
        if h < 0.0 {
            return Err(PROBABILITY_ERRORS.outside(argument!("half_width")));
        }
        if h == 0.0 {
            return Ok(None);
        }
        let m = m.abs();
        if h * (1.0 + m) < 0.5 {
            return Ok(Some(Self::Narrow { m, h }));
        }
        let a = endpoint(m, -h);
        let b = endpoint(m, h);
        Ok(Some(if a.hi <= 0.5 {
            Self::Central { a, b }
        } else {
            Self::Tail {
                a,
                b,
                decay: 2.0 * (m * h),
            }
        }))
    }

    #[inline]
    fn mass(self) -> Result<f64, SciOxideError> {
        match self {
            Self::Narrow { m, h } => {
                // The mass underflows before the square can overflow.
                if m - h > 39.0 {
                    return Ok(0.0);
                }
                let square = normal_half_square(m)?;
                let base = (-square.hi).exp();
                let density = (base - base * square.lo) * 0.398_942_280_401_432_7;
                Ok((2.0 * h) * (density * (1.0 + correction(m, h))))
            }
            Self::Central { a, b } => {
                let right = if b.hi > 39.0 {
                    1.0
                } else {
                    erf(b.hi * FRAC_1_SQRT_2)?
                };
                Ok(0.5 * (right + erf(-a.hi * FRAC_1_SQRT_2)?))
            }
            Self::Tail { a, b, .. } => Ok(tail(a)? - tail(b)?),
        }
    }

    #[inline]
    fn log_mass(self) -> Result<f64, SciOxideError> {
        match self {
            Self::Narrow { m, h } => {
                let square = normal_half_square(m)?;
                Ok(
                    ((2.0 * h).ln() - LOG_SQRT_TWO_PI.hi + correction(m, h).ln_1p())
                        - square.value(),
                )
            }
            // A mass rounded to 1 can have a representable negative logarithm.
            Self::Central { a, b } if a.hi <= -0.5 => Ok((-(tail(-a)? + tail(b)?)).ln_1p()),
            Self::Central { .. } => Ok(self.mass()?.ln()),
            Self::Tail { a, b, decay } => {
                let fa = factor(a.hi);
                let square = normal_half_square(a.hi)?;
                let log_a = (fa.ln() - (square.lo + a.hi * a.lo)) - square.hi;
                // Q(b)/Q(a) ≤ exp(−2mh). This also covers b overflowing to +∞.
                if -decay < f64::EPSILON.ln() - core::f64::consts::LN_2 {
                    return Ok(log_a);
                }
                Ok(log_a + log1mexp(-decay + (factor(b.hi) / fa).ln())?)
            }
        }
    }
}
