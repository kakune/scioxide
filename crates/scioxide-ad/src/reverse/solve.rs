//! Structured statements recorded by tape variables: inner products and solves.

use scioxide_core::{RealScalar, SciOxideError};

use super::call::Rule;
use super::recorder::{MIXED, Recorder};
use super::{TapeValue, Var};
use crate::real::sealed::{Linear, Token};
use crate::rules::{Chain, Class, Product};
use crate::structured::Factor;
use crate::{BaseReal, Real};

/// The common recorder of the active values, or `Err(())` for two recorders.
pub(crate) fn common<'t, V: TapeValue>(
    values: impl Iterator<Item = Var<'t, V>>,
) -> Result<Option<&'t Recorder<'t, V>>, ()> {
    let mut found: Option<&'t Recorder<'t, V>> = None;
    for value in values {
        if let Some(r) = value.recorder() {
            match found {
                None => found = Some(r),
                Some(q) if core::ptr::eq(q, r) => {}
                Some(q) => {
                    q.fault(MIXED);
                    r.fault(MIXED);
                    return Err(());
                }
            }
        }
    }
    Ok(found)
}

impl<S: RealScalar, V: TapeValue<Scalar = S>> Linear<S> for Var<'_, V> {
    #[inline]
    fn div_passive(self, token: Token, pivot: <Self as Real<S>>::Base) -> Self {
        if V::LANES == 1 {
            return self / pivot.lane(0).unwrap_or(S::NAN);
        }
        let value = self.value().div_passive(token, pivot);
        self.unary(
            value,
            V::passive(pivot.recip()),
            Product::Absolute,
            Class::Linear,
        )
    }

    fn dot<I: Iterator<Item = (Self, Self)> + Clone>(_: Token, pairs: I) -> Self {
        if pairs.clone().next().is_none() {
            return Var::constant(S::ZERO);
        }
        let value = pairs.clone().fold(V::constant(S::NEG_ZERO), |sum, (a, b)| {
            sum + a.value() * b.value()
        });
        let recorder = common(pairs.clone().flat_map(|(a, b)| [a, b]));
        let Ok(recorder) = recorder else {
            return Var::constant(S::NAN);
        };
        let Some(r) = recorder else {
            return Var::lift(value);
        };
        let count = pairs.clone().count();
        let lefts = pairs.clone().map(|(a, b)| (a.slot(), Some(b.value())));
        let rights = pairs.map(|(a, b)| (b.slot(), Some(a.value())));
        let slot = r.extended(None, Class::Bilinear, 2 * count, lefts.chain(rights));
        Var::active(value, slot, r)
    }

    /// A solve on tape variables nested in a forward type (`Dual<Var>`, `Jet<Var>`):
    /// one call statement per component, as [`Linear::solve`].
    fn solve_factored(
        token: Token,
        factor: &Factor<S>,
        matrix: &[Self],
        rhs: &mut [Self],
        transpose: bool,
    ) -> Result<(), SciOxideError> {
        if transpose {
            // Only a tape pullback solves with `Aᵀ`, and its values are never `Var`.
            return Err(SciOxideError::accounting_invariant(
                "a transposed solve never runs on tape variables",
                None,
            ));
        }
        let copy =
            scioxide_core::backend::try_copy_slice(rhs, scioxide_core::quantity!("solve_scratch"))?;
        <Self as Linear<S>>::solve(token, matrix, &copy, rhs, factor.order())
    }

    fn solve(
        token: Token,
        matrix: &[Self],
        rhs: &[Self],
        out: &mut [Self],
        order: usize,
    ) -> Result<(), SciOxideError> {
        let args = matrix.iter().chain(rhs);
        let Ok(recorder) = common(args.clone().copied()) else {
            out.fill(Var::constant(S::NAN));
            return Ok(());
        };
        let inputs = matrix.len() + rhs.len();
        Recorder::with_scratch(
            recorder,
            inputs + rhs.len(),
            scioxide_core::quantity!("solve_scratch"),
            |scratch| {
                let (values, x) = scratch.split_at_mut(inputs);
                for (value, arg) in values.iter_mut().zip(args.clone()) {
                    *value = arg.value();
                }
                let (a, b) = values.split_at(matrix.len());
                x.copy_from_slice(b);
                let factor = Factor::new(a, order)?;
                V::solve_factored(token, &factor, a, x, false)?;
                if let Some(r) = recorder {
                    r.record_call(Rule::Solve(factor), inputs, args.map(|v| v.slot()), scratch);
                }
                Recorder::write_outputs(recorder, &scratch[inputs..], out);
                Ok(())
            },
        )
    }
}
