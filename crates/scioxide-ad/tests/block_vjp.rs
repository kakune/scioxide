//! Block products compared with independent single-row pullbacks.
#![allow(clippy::unwrap_used)]

use scioxide_ad::{ExternalRule, TapeValue};
use scioxide_core::{SciOxideError, SciOxideErrorView};

struct Identity;

impl<V: TapeValue> ExternalRule<V> for Identity {
    fn evaluate(&self, x: &[V], y: &mut [V]) -> Result<(), SciOxideError> {
        y.copy_from_slice(x);
        Ok(())
    }

    fn pullback(&self, _: &[V], _: &[V], w: &[V], g: &mut [V]) -> Result<(), SciOxideError> {
        for (target, &value) in g.iter_mut().zip(w) {
            *target += value;
        }
        Ok(())
    }
}

#[test]
fn default_block_rule_accumulates_and_stops_at_the_first_error() {
    struct Checked;
    impl ExternalRule<f64> for Checked {
        fn evaluate(&self, x: &[f64], y: &mut [f64]) -> Result<(), SciOxideError> {
            Identity.evaluate(x, y)
        }
        fn pullback(
            &self,
            _: &[f64],
            _: &[f64],
            w: &[f64],
            g: &mut [f64],
        ) -> Result<(), SciOxideError> {
            if w[0] < 0.0 {
                return Err(SciOxideError::external("first error"));
            }
            g[0] += w[0];
            Ok(())
        }
    }
    let mut g = [1.0, 2.0, 3.0];
    let err = Checked
        .pullback_block(3, &[0.0], &[0.0], &[2.0, -1.0, 4.0], &mut g)
        .unwrap_err();
    assert_eq!(err, SciOxideError::external("first error"));
    assert_eq!(g, [3.0, 2.0, 3.0]);
    assert!(matches!(
        Checked
            .pullback_block(2, &[0.0], &[0.0], &[], &mut g)
            .unwrap_err()
            .view(),
        SciOxideErrorView::DimensionMismatch {
            expected: [2],
            actual: [0]
        }
    ));
}
