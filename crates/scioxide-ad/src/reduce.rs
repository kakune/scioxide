//! Reductions with componentwise compensation or fixed lane weights.

use core::iter::Sum;
use scioxide_core::{RealScalar, backend::two_sum};

use crate::real::sealed::{Reduce, Token, Value};
use crate::{BaseReal, Dual, Jet, Lanes, MultiDual, Real};

/// A running sum and its first-order rounding correction, in working precision.
///
/// Each scalar, lane, tangent and Taylor coefficient uses [`two_sum`]. On a tape
/// the running sum records ordinary additions. Rounding residuals are passive
/// at that level, retaining the derivatives of the underlying value. This does not
/// compensate the tape's reverse sweep. Use finite terms and representable
/// partial sums as in [`scioxide_core::CompensatedSum`]. No checks are made. An infinite
/// term gives a NaN correction and hence a NaN total.
/// Storage is two numbers, with no heap allocation.
///
/// # Examples
///
/// ```
/// use scioxide_ad::RealSum;
/// let sum = [1e16_f64, 1.0, -1e16].into_iter().sum::<RealSum<_>>();
/// assert_eq!(sum.parts(), [0.0, 1.0]);
/// assert_eq!(sum.normalized().parts(), [1.0, 0.0]);
/// ```
///
/// # References
///
/// D. E. Knuth, *The Art of Computer Programming*, vol. 2, §4.2.2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealSum<R> {
    sum: R,
    correction: R,
}

impl<R> RealSum<R> {
    /// Restores a running sum and its separate correction as returned by [`Self::parts`].
    #[must_use]
    pub const fn from_parts(sum: R, correction: R) -> Self {
        Self { sum, correction }
    }

    /// Returns `[sum, correction]` for separate accumulation.
    ///
    /// Merge both parts of each lane into a [`scioxide_core::PromotingCompensatedSum`]
    /// when rounding each lane first could lose the correction.
    #[must_use]
    pub fn parts(self) -> [R; 2] {
        [self.sum, self.correction]
    }
}

impl<S: RealScalar, R: Value<Elem = S> + Real<S>> RealSum<R> {
    /// Starts an empty compensated sum at positive zero.
    #[must_use]
    pub fn zero() -> Self {
        Self::from_parts(R::zero(), R::zero())
    }

    /// Returns the sum after adding one term and accumulating its rounding error.
    #[inline]
    #[must_use]
    pub fn added(self, value: R) -> Self {
        let (sum, error) = R::two_sum(Token(()), self.sum, value);
        Self::from_parts(sum, self.correction + error)
    }

    /// Returns the sum after adding another running sum and then its correction.
    ///
    /// Both additions are compensated. The order of merging affects rounding.
    #[inline]
    #[must_use]
    pub fn merged(self, other: Self) -> Self {
        self.added(other.sum).added(other.correction)
    }

    /// Multiplies both parts separately by `factor` in working precision.
    ///
    /// Each product is rounded independently. An active factor can make the
    /// correction active on a tape. Use [`Self::normalized`] to fold it back
    /// into the running sum while retaining its derivative.
    #[inline]
    #[must_use]
    pub fn scaled(self, factor: R) -> Self {
        Self::from_parts(self.sum * factor, self.correction * factor)
    }

    /// Combines both parts with [`two_sum`], keeping the new rounding residual.
    ///
    /// On a tape the residual is passive at that level. Normalizing a sum with
    /// a passive correction records no additional statement.
    #[inline]
    #[must_use]
    pub fn normalized(self) -> Self {
        let (sum, error) = R::two_sum(Token(()), self.sum, self.correction);
        Self::from_parts(sum, error)
    }

    /// Updates the running sum in place as in [`Self::added`].
    #[inline]
    pub fn add(&mut self, value: R) {
        *self = self.added(value);
    }

    /// Updates the running sum in place as in [`Self::merged`].
    #[inline]
    pub fn merge(&mut self, other: Self) {
        *self = self.merged(other);
    }

    /// Returns the sum with the correction added once.
    #[must_use]
    pub fn total(self) -> R {
        self.sum + self.correction
    }
}

impl<S: RealScalar, R: Value<Elem = S> + Real<S>> Default for RealSum<R> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<S: RealScalar, R: Value<Elem = S> + Real<S>> Extend<R> for RealSum<R> {
    fn extend<I: IntoIterator<Item = R>>(&mut self, iter: I) {
        *self = iter.into_iter().fold(*self, Self::added);
    }
}

impl<S: RealScalar, R: Value<Elem = S> + Real<S>> FromIterator<R> for RealSum<R> {
    fn from_iter<I: IntoIterator<Item = R>>(iter: I) -> Self {
        iter.into_iter().sum()
    }
}

impl<S: RealScalar, R: Value<Elem = S> + Real<S>> Sum<R> for RealSum<R> {
    fn sum<I: Iterator<Item = R>>(iter: I) -> Self {
        iter.fold(Self::zero(), Self::added)
    }
}

impl<S: RealScalar, R: Value<Elem = S> + Real<S>> Sum for RealSum<R> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), Self::merged)
    }
}

impl<S: RealScalar, const W: usize> Lanes<S, W> {
    /// Sums the lanes in index order with [`RealSum`], returning +0 for no lanes.
    ///
    /// ```
    /// use scioxide_ad::Lanes;
    /// assert_eq!(Lanes::from_array([1e16_f64, 1.0, -1e16]).sum_lanes(), 1.0);
    /// ```
    #[must_use]
    pub fn sum_lanes(self) -> S {
        self.to_array().into_iter().sum::<RealSum<S>>().total()
    }
}

/// Returns the lane-wise minimum, sharing the derivative equally at ties.
///
/// Ignores NaNs unless every argument in the lane is NaN. Empty input gives
/// +∞. Two arguments use [`Real::min`] including its signed-zero convention.
/// Each of the `k` minima receives weight `1/k` on every derivative component.
/// The iterator may be traversed several times. Its clones must yield the
/// same values in the same order. Prefer iterating over precomputed values
/// on a tape so their operations are recorded only once. For three or more
/// such values an active reduction records one linear statement and counts
/// each lane with an active tie once. Passive ties affect the weights but
/// take no argument slots. Linear time for fixed number types.
/// Only cloning or evaluating the iterator can allocate scratch.
///
/// ```
/// use scioxide_ad::{grad, min_of};
/// let g = grad(|x| Ok(min_of(x.iter().copied())), &[1.0, 2.0, 1.0])?;
/// assert_eq!(g.as_slice(), [0.5, 0.0, 0.5]);
/// # Ok::<(), scioxide_core::SciOxideError>(())
/// ```
#[must_use]
pub fn min_of<S: RealScalar, R: Real<S>>(
    values: impl IntoIterator<Item = R, IntoIter: Clone>,
) -> R {
    extreme(values.into_iter(), S::INFINITY, R::min, R::Base::min)
}

/// Returns the lane-wise maximum, sharing the derivative equally at ties.
///
/// Empty input gives −∞. Two arguments use [`Real::max`]. The derivative,
/// NaN, tape and cost conventions are those of [`min_of`].
///
/// ```
/// use scioxide_ad::{grad, max_of};
/// let g = grad(|x| Ok(max_of(x.iter().copied())), &[2.0, 2.0, 2.0])?;
/// assert_eq!(g.as_slice(), [1.0 / 3.0; 3]);
/// # Ok::<(), scioxide_core::SciOxideError>(())
/// ```
#[must_use]
pub fn max_of<S: RealScalar, R: Real<S>>(
    values: impl IntoIterator<Item = R, IntoIter: Clone>,
) -> R {
    extreme(values.into_iter(), S::NEG_INFINITY, R::max, R::Base::max)
}

fn extreme<S: RealScalar, R: Real<S>>(
    values: impl Iterator<Item = R> + Clone,
    empty: S,
    pair: impl FnOnce(R, R) -> R,
    select: impl Fn(R::Base, R::Base) -> R::Base,
) -> R {
    let mut iter = values.clone();
    let Some(a) = iter.next() else {
        return R::constant(empty);
    };
    let Some(b) = iter.next() else { return a };
    let Some(c) = iter.next() else {
        return pair(a, b);
    };
    let initial = select(select(a.base(), b.base()), c.base());
    let value = iter.fold(initial, |v, x| select(v, x.base()));
    if R::LEVEL == 0 {
        return R::passive(value);
    }
    // Count in usize even for f32, whose unit increments stop at 2²⁴.
    let share = R::Base::from_fn(|lane| {
        let target = value.lane(lane);
        let count = values
            .clone()
            .filter(|v| v.base().lane(lane) == target)
            .count();
        if count == 0 {
            S::NAN
        } else {
            S::from_f64_ieee(1.0 / count as f64)
        }
    });
    let weights = values.map(|x| {
        let v = x.base();
        let chosen = v.ge(value) & v.le(value);
        (
            x,
            R::Base::select(chosen | !value.ge(value), share, R::Base::zero()),
        )
    });
    R::extreme(Token(()), weights, value)
}

impl<S: RealScalar> Reduce<S> for S {
    #[inline]
    fn two_sum(_: Token, a: Self, b: Self) -> (Self, Self) {
        two_sum(a, b)
    }
}

impl<S: RealScalar, const W: usize> Reduce<S> for Lanes<S, W> {
    #[inline]
    fn two_sum(_: Token, a: Self, b: Self) -> (Self, Self) {
        let a = a.to_array();
        let b = b.to_array();
        let (sum, error) = pairs(|i| two_sum(a[i], b[i]));
        (Self::from_array(sum), Self::from_array(error))
    }
}

#[inline]
fn pairs<T: Copy, const N: usize>(f: impl Fn(usize) -> (T, T)) -> ([T; N], [T; N]) {
    let pairs: [_; N] = core::array::from_fn(f);
    (pairs.map(|p| p.0), pairs.map(|p| p.1))
}

impl<S: RealScalar, V: Real<S>> Reduce<S> for Dual<V> {
    #[inline]
    fn two_sum(t: Token, a: Self, b: Self) -> (Self, Self) {
        let (v, e) = V::two_sum(t, a.value(), b.value());
        let (d, f) = V::two_sum(t, a.derivative(), b.derivative());
        (Self::new(v, d), Self::new(e, f))
    }
    fn extreme<I: Iterator<Item = (Self, <Self as Real<S>>::Base)> + Clone>(
        t: Token,
        args: I,
        value: <Self as Real<S>>::Base,
    ) -> Self {
        let v = V::extreme(t, args.clone().map(|(x, w)| (x.value(), w)), value);
        let d = args.map(|(x, w)| V::passive(w).azmul(x.derivative())).sum();
        Self::new(v, d)
    }
}

impl<S: RealScalar, V: Real<S>, const N: usize> Reduce<S> for MultiDual<V, N> {
    #[inline]
    fn two_sum(t: Token, a: Self, b: Self) -> (Self, Self) {
        let (v, e) = V::two_sum(t, a.value(), b.value());
        let (d, f) = pairs(|i| V::two_sum(t, a.gradient()[i], b.gradient()[i]));
        (Self::new(v, d), Self::new(e, f))
    }
    fn extreme<I: Iterator<Item = (Self, <Self as Real<S>>::Base)> + Clone>(
        t: Token,
        args: I,
        value: <Self as Real<S>>::Base,
    ) -> Self {
        let v = V::extreme(t, args.clone().map(|(x, w)| (x.value(), w)), value);
        let d = core::array::from_fn(|i| {
            args.clone()
                .map(|(x, w)| V::passive(w).azmul(x.gradient()[i]))
                .sum()
        });
        Self::new(v, d)
    }
}

impl<S: RealScalar, V: Real<S>, const N: usize> Reduce<S> for Jet<V, N> {
    #[inline]
    fn two_sum(t: Token, a: Self, b: Self) -> (Self, Self) {
        let (v, e) = pairs(|i| V::two_sum(t, a.coefficients()[i], b.coefficients()[i]));
        (Self::new(v), Self::new(e))
    }
    fn extreme<I: Iterator<Item = (Self, <Self as Real<S>>::Base)> + Clone>(
        t: Token,
        args: I,
        value: <Self as Real<S>>::Base,
    ) -> Self {
        Self::new(core::array::from_fn(|i| {
            if i == 0 {
                V::extreme(t, args.clone().map(|(x, w)| (x.primal(), w)), value)
            } else {
                args.clone()
                    .map(|(x, w)| V::passive(w).azmul(x.coefficients()[i]))
                    .sum()
            }
        }))
    }
}
