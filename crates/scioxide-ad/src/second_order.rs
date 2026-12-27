//! Applying a scalar gradient and symmetric Hessian to nested number types.

use scioxide_core::RealScalar;

use crate::real::sealed::{Collect, Second, Token};
use crate::{BaseReal, Dual, Jet, Lanes, MultiDual, Real, TapeValue, Var};

/// A scalar function and its first two derivatives at a point in `N` dimensions.
///
/// Supply one per lane to [`Real::map_scalars`] or [`Real::try_map_scalars`],
/// or pass a base-valued expansion to [`Real::from_second_order`].
/// Derivatives are ordinary partials, without factorial scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondOrder<S, const N: usize> {
    /// Function value.
    pub value: S,
    /// Partial derivatives in argument order.
    pub gradient: [S; N],
    /// Symmetric second partials. Only entries `[i][j]` with `j ≤ i` are read.
    pub hessian: [[S; N]; N],
}

impl<B, const N: usize> SecondOrder<B, N> {
    /// Builds a rule from a value and gradient, marking every second partial as NaN.
    ///
    /// Use when [`Real::ORDER`] is at most one. Higher orders apply the usual
    /// [product rules](crate#rules-and-conventions) to the missing partials.
    ///
    /// ```
    /// use scioxide_ad::{Dual, Real, SecondOrder};
    /// let x = Dual::variable(2.0_f64);
    /// let local = SecondOrder::first_order(4.0, [4.0]);
    /// assert_eq!(Real::from_second_order([x], local), Dual::new(4.0, 4.0));
    /// ```
    #[inline]
    #[must_use]
    pub fn first_order<S: RealScalar>(value: B, gradient: [B; N]) -> Self
    where
        B: BaseReal<S>,
    {
        Self {
            value,
            gradient,
            hessian: [[B::constant(S::NAN); N]; N],
        }
    }

    /// Collects scalar rules into base values in increasing lane order.
    ///
    /// The closure receives each lane index once. A scalar has index zero.
    /// Only the lower triangle is collected. The upper triangle is unused.
    /// Work and stack storage are quadratic in `N` and linear in the lane count.
    ///
    /// # Errors
    ///
    /// Returns the first callback error unchanged without visiting later lanes.
    ///
    /// ```
    /// use scioxide_ad::{Lanes, SecondOrder};
    /// let rule = SecondOrder::<Lanes<f64, 2>, 1>::try_from_lanes(|i| {
    ///     let a = [2.0, 3.0].get(i).copied().ok_or(i)?;
    ///     Ok::<_, usize>(SecondOrder { value: a, gradient: [a], hessian: [[0.0]] })
    /// })?;
    /// assert_eq!(rule.gradient[0].to_array(), [2.0, 3.0]);
    /// # Ok::<(), usize>(())
    /// ```
    #[inline]
    pub fn try_from_lanes<S: RealScalar, E>(
        rule: impl FnMut(usize) -> Result<SecondOrder<S, N>, E>,
    ) -> Result<Self, E>
    where
        B: BaseReal<S>,
    {
        B::collect_lanes(Token(()), rule)
    }
}

impl<S: RealScalar> Collect<S> for S {
    #[inline]
    fn collect_lanes<const N: usize, E>(
        _: Token,
        mut rule: impl FnMut(usize) -> Result<SecondOrder<S, N>, E>,
    ) -> Result<SecondOrder<Self, N>, E> {
        rule(0)
    }
}

impl<S: RealScalar, const W: usize> Collect<S> for Lanes<S, W> {
    #[inline]
    fn collect_lanes<const N: usize, E>(
        _: Token,
        mut rule: impl FnMut(usize) -> Result<SecondOrder<S, N>, E>,
    ) -> Result<SecondOrder<Self, N>, E> {
        let mut value = [S::ZERO; W];
        let mut gradient = [[S::ZERO; W]; N];
        let mut hessian = [[[S::ZERO; W]; N]; N];
        for (lane, target) in value.iter_mut().enumerate() {
            let result = rule(lane)?;
            *target = result.value;
            for (g, partial) in gradient.iter_mut().zip(result.gradient) {
                g[lane] = partial;
            }
            for (i, row) in hessian.iter_mut().enumerate() {
                for (j, entry) in row[..=i].iter_mut().enumerate() {
                    entry[lane] = result.hessian[i][j];
                }
            }
        }
        Ok(SecondOrder {
            value: Self::from_array(value),
            gradient: gradient.map(Self::from_array),
            hessian: hessian.map(|row| row.map(Self::from_array)),
        })
    }
}

impl<S: RealScalar> Second<S> for S {
    #[inline]
    fn lift_many<const N: usize>(
        _: Token,
        _: [Self; N],
        local: SecondOrder<<Self as Real<S>>::Base, N>,
        _: usize,
    ) -> SecondOrder<Self, N> {
        local
    }
}

impl<S: RealScalar, const W: usize> Second<S> for Lanes<S, W> {
    #[inline]
    fn lift_many<const N: usize>(
        _: Token,
        _: [Self; N],
        local: SecondOrder<<Self as Real<S>>::Base, N>,
        _: usize,
    ) -> SecondOrder<Self, N> {
        local
    }
}

/// Applies a chain rule whose dimensions agree by construction.
#[inline]
pub(crate) fn combine<S: RealScalar, R: Real<S>, const N: usize>(
    args: [R; N],
    value: R::Primal,
    partials: [R::Primal; N],
) -> R {
    R::combine_matched(Token(()), &args, value, &partials)
}

// Reuse each type's chain rule. A direct tape only needs f. For a tape
// inside a dual, the outer tangent also needs the derivatives of the gradient.
#[inline]
fn lift_first_order<S: RealScalar, R: Real<S>, const N: usize>(
    token: Token,
    args: [R; N],
    local: SecondOrder<R::Base, N>,
    depth: usize,
) -> SecondOrder<R, N> {
    let f = R::Primal::lift_many(token, args.map(R::primal), local, depth + 1);
    let mut result = SecondOrder {
        value: combine(args, f.value, f.gradient),
        gradient: [R::zero(); N],
        hessian: [[R::zero(); N]; N],
    };
    if depth > 0 {
        for (i, g) in result.gradient.iter_mut().enumerate() {
            *g = combine(args, f.gradient[i], f.hessian[i]);
        }
    }
    if depth >= 2 {
        let unknown = [R::Primal::constant(S::NAN); N];
        for (row, entries) in result.hessian.iter_mut().zip(f.hessian) {
            for (h, entry) in row.iter_mut().zip(entries) {
                *h = combine(args, entry, unknown);
            }
        }
    }
    result
}

impl<S: RealScalar, V: Real<S>> Second<S> for Dual<V> {
    #[inline]
    fn lift_many<const N: usize>(
        token: Token,
        args: [Self; N],
        local: SecondOrder<<Self as Real<S>>::Base, N>,
        depth: usize,
    ) -> SecondOrder<Self, N> {
        lift_first_order(token, args, local, depth)
    }
}

impl<S: RealScalar, V: Real<S>, const D: usize> Second<S> for MultiDual<V, D> {
    #[inline]
    fn lift_many<const N: usize>(
        token: Token,
        args: [Self; N],
        local: SecondOrder<<Self as Real<S>>::Base, N>,
        depth: usize,
    ) -> SecondOrder<Self, N> {
        lift_first_order(token, args, local, depth)
    }
}

impl<S: RealScalar, V: TapeValue<Scalar = S>> Second<S> for Var<'_, V> {
    #[inline]
    fn lift_many<const N: usize>(
        token: Token,
        args: [Self; N],
        local: SecondOrder<<Self as Real<S>>::Base, N>,
        depth: usize,
    ) -> SecondOrder<Self, N> {
        lift_first_order(token, args, local, depth)
    }
}

impl<S: RealScalar, V: Real<S>, const D: usize> Second<S> for Jet<V, D> {
    #[inline]
    fn lift_many<const N: usize>(
        token: Token,
        args: [Self; N],
        local: SecondOrder<<Self as Real<S>>::Base, N>,
        depth: usize,
    ) -> SecondOrder<Self, N> {
        let f = V::lift_many(token, args.map(Self::primal), local, depth + D - 1);
        let project = |partials: &[V; N], order: usize| -> V {
            partials
                .iter()
                .zip(&args)
                .map(|(&p, x)| p * x.coefficients()[order])
                .sum()
        };
        let mut y = [V::constant(S::NAN); D];
        y[0] = f.value;
        if D > 1 {
            y[1] = project(&f.gradient, 1);
        }
        if D > 2 {
            // c₂ = g·x₂ + x₁ᵀ H x₁/2.
            let quadratic: V = f
                .hessian
                .iter()
                .zip(&args)
                .map(|(row, x)| project(row, 1) * x.coefficients()[1])
                .sum();
            y[2] = project(&f.gradient, 2) + quadratic * S::HALF;
        }
        let mut result = SecondOrder {
            value: Self::new(y),
            gradient: [Self::zero(); N],
            hessian: [[Self::zero(); N]; N],
        };
        if depth > 0 {
            for (i, g) in result.gradient.iter_mut().enumerate() {
                let mut coefficients = [V::constant(S::NAN); D];
                coefficients[0] = f.gradient[i];
                if D > 1 {
                    coefficients[1] = project(&f.hessian[i], 1);
                }
                *g = Self::new(coefficients);
            }
        }
        if depth >= 2 {
            result.hessian = f.hessian.map(|row| {
                row.map(|v| {
                    let mut coefficients = [V::constant(S::NAN); D];
                    coefficients[0] = v;
                    Self::new(coefficients)
                })
            });
        }
        result
    }
}
