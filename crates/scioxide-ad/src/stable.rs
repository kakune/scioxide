//! First and second derivatives of the stable transforms.
//!
//! The unary transforms are `map_scalar` rules `[f(x), f′(x), f″(x)]`:
//! the value comes from the `scioxide_core::backend::real_*` kernel, and both
//! derivatives are evaluated in `f64` and rounded once to `S`. A kernel error
//! (a non-finite argument or a point outside the domain) gives NaN.

use scioxide_core::backend::{self, ScalarKernelError};
use scioxide_core::{NumericScalar, RealScalar};

mod sinc;

/// A unary stable transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stable {
    Softplus,
    Sigmoid,
    LogSigmoid,
    Logit,
    Cosm1,
    Sinc,
    Sincpi,
    SinPi,
    CosPi,
    TanPi,
    SinDegrees,
    CosDegrees,
    TanDegrees,
}

/// Returns the value of `function` at `x`, NaN on a kernel error.
#[inline]
pub(crate) fn value<S: RealScalar>(function: Stable, x: S) -> S {
    let value = match function {
        Stable::Softplus => backend::real_softplus(x),
        Stable::Sigmoid => backend::real_sigmoid(x),
        Stable::LogSigmoid => backend::real_log_sigmoid(x),
        Stable::Logit => backend::real_logit(x),
        Stable::Cosm1 => backend::real_cosm1(x),
        Stable::Sinc => backend::real_sinc(x),
        Stable::Sincpi => backend::real_sincpi(x),
        Stable::SinPi => backend::real_sin_pi(x),
        Stable::CosPi => backend::real_cos_pi(x),
        Stable::TanPi => backend::real_tan_pi(x),
        Stable::SinDegrees => backend::real_sin_degrees(x),
        Stable::CosDegrees => backend::real_cos_degrees(x),
        Stable::TanDegrees => backend::real_tan_degrees(x),
    };
    value.unwrap_or(S::NAN)
}

/// Returns `[f(x), f′(x), f″(x)]` for `function`; failed components are NaN.
#[inline]
pub(crate) fn rule<S: RealScalar>(function: Stable, x: S) -> [S; 3] {
    let (first, second) = derivatives(function, x.into_f64()).unwrap_or((f64::NAN, f64::NAN));
    [
        value(function, x),
        S::from_f64_ieee(first),
        S::from_f64_ieee(second),
    ]
}

/// Returns `σ′(x) = e^{−|x|}/(1 + e^{−|x|})²`, which never overflows.
pub(crate) fn logistic_first(x: f64) -> f64 {
    let e = RealScalar::exp(-NumericScalar::abs(x));
    (e / (1.0 + e)) / (1.0 + e)
}

fn derivatives(function: Stable, x: f64) -> Result<(f64, f64), ScalarKernelError> {
    Ok(match function {
        Stable::Softplus => (backend::real_sigmoid(x)?, logistic_first(x)),
        // σ″ = σ′(1 − 2σ) and 1 − 2σ(x) = −tanh(x/2), which avoids cancellation near 0.
        Stable::Sigmoid => {
            let d = logistic_first(x);
            (d, -RealScalar::tanh(x * 0.5) * d)
        }
        // d/dx ln σ(x) = σ(−x); second derivative −σ′(x).
        Stable::LogSigmoid => (backend::real_sigmoid(-x)?, -logistic_first(x)),
        Stable::Logit => {
            // Outside (0, 1) the kernel error makes the derivatives NaN too.
            backend::real_logit(x)?;
            // The small numerator is formed before division to keep the curvature near
            // one half; sequential division avoids premature underflow.
            let a = 1.0 / x;
            let b = 1.0 / (1.0 - x);
            (a + b, (((2.0 * x - 1.0) / x) / (1.0 - x) / x) / (1.0 - x))
        }
        Stable::Cosm1 => (-RealScalar::sin(x), -RealScalar::cos(x)),
        Stable::Sinc | Stable::Sincpi => {
            let normalized = function == Stable::Sincpi;
            let scale = if normalized {
                core::f64::consts::PI
            } else {
                1.0
            };
            let z = x * scale;
            if NumericScalar::abs(z) < 1.0 {
                sinc_series(z, scale)
            } else {
                sinc::derivatives(x, normalized)?
            }
        }
        Stable::SinPi | Stable::CosPi | Stable::TanPi => {
            // Exact reduction in units of π keeps the zeros at integers.
            let (s, c) = backend::real_sin_cos_pi(x)?;
            scaled_trigonometric(function, core::f64::consts::PI, s, c)
        }
        Stable::SinDegrees | Stable::CosDegrees | Stable::TanDegrees => {
            let (s, c) = backend::real_sin_cos_degrees(x)?;
            scaled_trigonometric(function, core::f64::consts::PI / 180.0, s, c)
        }
    })
}

fn scaled_trigonometric(function: Stable, scale: f64, s: f64, c: f64) -> (f64, f64) {
    match function {
        Stable::SinPi | Stable::SinDegrees => (scale * c, -scale * scale * s),
        Stable::CosPi | Stable::CosDegrees => (-scale * s, -scale * scale * c),
        // tan′ = scale/cos² and tan″ = 2·scale·tan·tan′; dividing by c twice avoids
        // squaring first.
        _ => {
            let d = (scale / c) / c;
            (d, 2.0 * scale * (s / c) * d)
        }
    }
}

fn sinc_series(z: f64, scale: f64) -> (f64, f64) {
    // Nine terms through z¹⁷ and z¹⁶ bound both tails below ε/4 for |z| < 1.
    const FIRST: [f64; 9] = [
        -1.0 / 3.0,
        1.0 / 30.0,
        -1.0 / 840.0,
        1.0 / 45360.0,
        -1.0 / 3991680.0,
        1.0 / 518918400.0,
        -1.0 / 93405312000.0,
        1.0 / 22230464256000.0,
        -1.0 / 6758061133824000.0,
    ];
    const SECOND: [f64; 9] = [
        -1.0 / 3.0,
        1.0 / 10.0,
        -1.0 / 168.0,
        1.0 / 6480.0,
        -1.0 / 443520.0,
        1.0 / 47174400.0,
        -1.0 / 7185024000.0,
        1.0 / 1482030950400.0,
        -1.0 / 397533007872000.0,
    ];
    let q = z * z;
    let d = z * FIRST.iter().rev().fold(0.0, |v, c| c + q * v);
    let dd = SECOND.iter().rev().fold(0.0, |v, c| c + q * v);
    (scale * d, scale * scale * dd)
}

/// Carries the requested derivative order down to the base lanes.
pub(crate) struct Phi {
    pub(crate) k: usize,
    pub(crate) order: usize,
}

impl<S: RealScalar> crate::real::sealed::Rule<S> for Phi {
    #[inline]
    fn value<const W: usize>(&mut self, x: [S; W]) -> [S; W] {
        backend::real_phi_batch::<_, W, 1>(self.k, x)[0]
    }

    #[inline]
    fn evaluate<const W: usize>(&mut self, x: [S; W]) -> [[S; W]; 3] {
        if self.order == 0 {
            [self.value(x), [S::NAN; W], [S::NAN; W]]
        } else if self.order == 1 {
            let [v, d] = backend::real_phi_batch(self.k, x);
            [v, d, [S::NAN; W]]
        } else {
            backend::real_phi_batch(self.k, x)
        }
    }
}
