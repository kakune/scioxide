//! Closed-form integrals of the KDE over boxes, against another KDE and against a Gaussian.
use super::kernel::Kernel;
use super::{KdeBandwidth, KdeOptions, RawGaussianKde};
use crate::ObservationData;
use crate::error_helpers::invalid;
use scioxide_core::Scaled;
use scioxide_core::backend::try_filled;
use scioxide_core::backend::try_with_capacity;
use scioxide_core::logsumexp;
use scioxide_core::{ExecutionContext, RealScalar, SciOxideError};

impl<S: RealScalar> RawGaussianKde<S> {
    /// Integrates the density over the box `[lower, upper]`, intersected with the
    /// support, from normal log probabilities. Bounds may be infinite. Requires a
    /// diagonal kernel covariance.
    ///
    /// # Errors
    /// Fails on NaN or reversed bounds, a dimension mismatch, or a kernel with
    /// correlations.
    pub(crate) fn integrate_box(&self, lower: &[S], upper: &[S]) -> Result<S, SciOxideError> {
        let d = self.dimensions;
        if lower.len() != d
            || upper.len() != d
            || lower
                .iter()
                .zip(upper)
                .any(|(a, b)| a.is_nan() || b.is_nan() || a > b)
        {
            return Err(invalid(
                scioxide_core::argument!("lower"),
                scioxide_core::InvalidInputReason::Inconsistent,
                "invalid KDE integration bounds",
            ));
        }
        if !self.kernel.diagonal {
            return Err(invalid(
                scioxide_core::argument!("self"),
                scioxide_core::InvalidInputReason::Inconsistent,
                "analytic box integration requires diagonal kernels",
            ));
        }
        let mut result = f64::NEG_INFINITY;
        for (i, weight) in self.weights.iter().enumerate() {
            let mut term = weight.log_mass;
            for j in 0..d {
                let (mut lo, mut hi) = (lower[j], upper[j]);
                if let Some(support) = &self.support {
                    lo = lo.max(support[j].lower());
                    hi = hi.min(support[j].upper());
                }
                if hi <= lo {
                    return Ok(S::ZERO);
                }
                let mass =
                    normal_interval_mass(lo, hi, self.centers[i * d + j], self.kernel.scales[j])?;
                term += if self.support.is_some() {
                    mass.log_ratio(self.interval_masses[i * d + j])?
                } else {
                    mass.log_value()?
                };
            }
            result = logsumexp(&[result, term])?;
        }
        S::try_from_f64_lossy(result.exp().min(1.))
    }
    /// Computes `∫ f(x) g(x) dx` for two KDEs without support bounds. Factors
    /// the sum of the kernel covariances once, then sums over all pairs of
    /// centers. Allocates.
    ///
    /// # Errors
    /// Fails if either KDE has a support, the dimensions differ, allocation
    /// fails, or the result cannot be represented in `S`.
    pub(crate) fn integrate_kde(&self, other: &Self) -> Result<S, SciOxideError> {
        if self.dimensions != other.dimensions || self.support.is_some() || other.support.is_some()
        {
            return Err(invalid(
                scioxide_core::argument!("other"),
                scioxide_core::InvalidInputReason::Inconsistent,
                "KDE overlap requires matching unbounded dimensions",
            ));
        }
        let d = self.dimensions;
        let mut cov = try_with_capacity(d * d, scioxide_core::quantity!("kde_overlap"))?;
        for (a, b) in self.kernel.covariance.iter().zip(&other.kernel.covariance) {
            cov.push(a.add(*b)?);
        }
        let kernel = Kernel::new(cov, d, scioxide_core::argument!("other"))?;
        let mut scratch = try_filled(d, 0., scioxide_core::quantity!("kde_scratch"))?;
        let mut result = f64::NEG_INFINITY;
        for (i, a) in self.weights.iter().enumerate() {
            for (j, b) in other.weights.iter().enumerate() {
                result = logsumexp(&[
                    result,
                    a.log_mass
                        + b.log_mass
                        + kernel.log_value(
                            |k| {
                                Scaled::<f64>::from_value(scioxide_core::RealScalar::into_f64(
                                    self.centers[i * d + k],
                                ))?
                                .sub(Scaled::<f64>::from_value(
                                    scioxide_core::RealScalar::into_f64(other.centers[j * d + k]),
                                )?)
                            },
                            &mut scratch,
                        )?,
                ])?;
            }
        }
        S::try_from_f64_lossy(result.exp())
    }
    /// Computes `∫ f(x) φ(x; μ, Σ) dx` for a KDE `f` without support bounds and
    /// a Gaussian density `φ` with mean `μ` and covariance `Σ`.
    ///
    /// # Errors
    /// Fails if the KDE has a support, the mean or covariance is invalid or not
    /// positive definite, or allocation fails.
    pub(crate) fn integrate_gaussian(
        &self,
        mean: &[S],
        covariance: &[S],
    ) -> Result<S, SciOxideError> {
        let d = self.dimensions;
        if mean.len() != d {
            return Err(invalid(
                scioxide_core::argument!("mean"),
                scioxide_core::InvalidInputReason::Inconsistent,
                "Gaussian mean dimension mismatch",
            ));
        }
        let shape = [1, d];
        let strides = [d, 1];
        let view = ObservationData::new(
            mean,
            scioxide_core::StridedLayout::new(&shape, &strides)?,
            0,
            Some(1),
        )?;
        let other = Self::prepare(
            view,
            0,
            KdeOptions {
                bandwidth: KdeBandwidth::Covariance(covariance),
                ..KdeOptions::default()
            },
            ExecutionContext::sequential(),
        )?;
        self.integrate_kde(&other)
    }
}
fn standardized<S: RealScalar>(x: S, center: S, scale: Scaled<f64>) -> Result<f64, SciOxideError> {
    if !x.is_finite() {
        return Ok(x.into_f64());
    }
    let value = Scaled::<f64>::from_value(scioxide_core::RealScalar::into_f64(x))?
        .sub(Scaled::<f64>::from_value(
            scioxide_core::RealScalar::into_f64(center),
        )?)?
        .div(scale)?;
    Ok(value
        .round_to::<f64>()
        .unwrap_or(if value.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }))
}
#[derive(Clone, Copy)]
pub(super) struct NormalMass {
    pub(super) width: Scaled<f64>,
    pub(super) log_average: f64,
}
impl NormalMass {
    pub(super) fn log_value(self) -> Result<f64, SciOxideError> {
        Ok(self.width.ln_abs()? + self.log_average)
    }
    fn log_ratio(self, denominator: Self) -> Result<f64, SciOxideError> {
        Ok(
            self.width.div(denominator.width)?.ln_abs()? + self.log_average
                - denominator.log_average,
        )
    }
}
pub(super) fn normal_interval_mass<S: RealScalar>(
    low: S,
    high: S,
    center: S,
    scale: Scaled<f64>,
) -> Result<NormalMass, SciOxideError> {
    if high <= low {
        return Ok(NormalMass {
            width: Scaled::<f64>::ONE,
            log_average: f64::NEG_INFINITY,
        });
    }
    if low.is_finite() && high.is_finite() {
        let width = Scaled::<f64>::from_value(scioxide_core::RealScalar::into_f64(high))?
            .sub(Scaled::<f64>::from_value(
                scioxide_core::RealScalar::into_f64(low),
            )?)?
            .div(scale)?;
        let half = width.mul(Scaled::<f64>::from_value(0.5)?)?;
        let middle = Scaled::<f64>::from_value(scioxide_core::RealScalar::into_f64(low))?
            .sub(Scaled::<f64>::from_value(
                scioxide_core::RealScalar::into_f64(center),
            )?)?
            .div(scale)?
            .add(half)?;
        if let Ok(middle) = middle.round_to::<f64>()
            && (middle * 0.5 * middle).is_finite()
            && half.abs_cmp(Scaled::<f64>::from_value(39.0)?).is_lt()
        {
            let half = half.round_to::<f64>()?;
            // The leading correction to the mean density is (m²−1)h²/6.
            // Below ε/6 keep the scaled width, even if h rounded to zero
            // or lost significant bits in the subnormal range.
            if half * (1.0 + middle.abs()) <= f64::EPSILON.sqrt() {
                return Ok(NormalMass {
                    width,
                    log_average: -0.5 * core::f64::consts::TAU.ln() - (0.5 * middle) * middle,
                });
            }
            return Ok(NormalMass {
                width: Scaled::<f64>::ONE,
                log_average: scioxide_special::normal_log_interval(middle, half)?,
            });
        }
    }
    // An infinite bound or half-width ≥ 39 leaves a negligible farther
    // tail. Use the original nearer bound: recentering [1, 1e20] loses 1.
    // If even the log mass overflows, the box contributes zero.
    let lower = standardized(low, center, scale)?;
    let upper = standardized(high, center, scale)?;
    let near = lower.max(-upper);
    let log_average = if near < -39.0 {
        0.0
    } else if !(near * 0.5 * near).is_finite() {
        f64::NEG_INFINITY
    } else {
        scioxide_special::normal_log_sf(near)?
    };
    Ok(NormalMass {
        width: Scaled::<f64>::ONE,
        log_average,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subnormal_half_widths_keep_the_original_mass_ratio() -> Result<(), SciOxideError> {
        // Widths 3 and 4 in units of the least subnormal have equal
        // rounded half-widths. A width of 1 has a zero rounded half-width.
        let mass = |bits| normal_interval_mass(0., f64::from_bits(bits), 0., Scaled::ONE);
        let full = mass(4)?;
        for n in 1..=4 {
            let fraction = mass(n)?.log_ratio(full)?.exp();
            assert!((fraction - n as f64 / 4.).abs() <= 2. * f64::EPSILON);
        }
        Ok(())
    }

    #[test]
    fn box_log_masses_survive_probability_underflow() -> Result<(), SciOxideError> {
        // mpmath 1.3.0, 100 digits, differences of erfc tails at the exact
        // binary64 endpoints. Allow 8ε for standardization and the log kernel.
        for (lo, hi, expected) in [
            (40.0, 41.0, -804.6084420137538),
            (40.1, 41.3, -808.6159357902926),
            (40.0, 118.0, -804.6084420137538),
            (40.0, f64::INFINITY, -804.6084420137538),
        ] {
            for (a, b) in [(lo, hi), (-hi, -lo)] {
                let log = normal_interval_mass(a, b, 0.0, Scaled::ONE)?.log_value()?;
                assert!((log - expected).abs() <= 8.0 * f64::EPSILON * expected.abs());
            }
        }
        Ok(())
    }
}
