//! Rules the caller supplies with their own derivative products.

use alloc::sync::Arc;

use scioxide_core::{Capability, SciOxideError};

use super::call::Rule;
use super::recorder::Recorder;
use super::solve::common;
use super::{TapeValue, Var};

/// A vector function `y = f(x)` with its own pullback and pushforward, recorded as
/// one call statement by [`Var::external`].
///
/// A rule is a pure function of its inputs: the tape keeps the `Arc` and the input
/// and output values and hands them back to every product, so the rule holds no
/// per-call state. A rule generic in `V` also serves `Tape<Dual<S>>`. Generic code
/// that only needs scalar rules uses [`Real::map_scalar`](crate::Real::map_scalar)
/// and [`Real::combine`](crate::Real::combine) instead, which work in every mode.
pub trait ExternalRule<V: TapeValue>: Send + Sync {
    /// Writes `f(inputs)` to `outputs`.
    ///
    /// # Errors
    ///
    /// Any error of the rule, returned unchanged by [`Var::external`].
    fn evaluate(&self, inputs: &[V], outputs: &mut [V]) -> Result<(), SciOxideError>;

    /// Adds `Jᵀ·output_adjoints` to `input_adjoints`, where `J = ∂f/∂x` at `inputs`.
    ///
    /// # Errors
    ///
    /// Any error of the rule, returned unchanged by the product.
    fn pullback(
        &self,
        inputs: &[V],
        outputs: &[V],
        output_adjoints: &[V],
        input_adjoints: &mut [V],
    ) -> Result<(), SciOxideError>;

    /// Adds one pullback per row to `input_adjoints` at the same inputs and outputs.
    ///
    /// The two adjoint slices contain `count` rows in row-major order, with
    /// `outputs.len()` and `inputs.len()` entries per row respectively. A block
    /// sweep passes only rows with a nonzero output adjoint, in their original
    /// order. An override must have the same effect as applying
    /// [`Self::pullback`] to those rows independently, including accumulation
    /// into any existing input adjoints.
    ///
    /// # Errors
    ///
    /// The default implementation checks the two lengths (`SizeOverflow` or
    /// `DimensionMismatch`) and returns the first rule error in row order.
    /// Earlier rows may already have been updated in the supplied scratch.
    fn pullback_block(
        &self,
        count: usize,
        inputs: &[V],
        outputs: &[V],
        output_adjoints: &[V],
        input_adjoints: &mut [V],
    ) -> Result<(), SciOxideError> {
        super::block::check_shape(
            count,
            inputs.len(),
            outputs.len(),
            output_adjoints.len(),
            input_adjoints.len(),
        )?;
        let (n, m) = (inputs.len(), outputs.len());
        (0..count).try_for_each(|row| {
            self.pullback(
                inputs,
                outputs,
                &output_adjoints[row * m..(row + 1) * m],
                &mut input_adjoints[row * n..(row + 1) * n],
            )
        })
    }

    /// Writes `J·input_tangents` to `output_tangents`.
    ///
    /// # Errors
    ///
    /// The default returns `CapabilityUnavailable`, which tangent products of a
    /// recording with this rule report.
    fn pushforward(
        &self,
        inputs: &[V],
        outputs: &[V],
        input_tangents: &[V],
        output_tangents: &mut [V],
    ) -> Result<(), SciOxideError> {
        let _ = (inputs, outputs, input_tangents, output_tangents);
        Err(SciOxideError::capability_unavailable(
            Capability::Operation("external rule pushforward"),
        ))
    }
}

impl<'t, V: TapeValue> Var<'t, V> {
    /// Applies `rule` to `inputs` and writes the results to `outputs`.
    ///
    /// With passive inputs the call only evaluates, in `inputs + outputs` values of
    /// scratch allocated on every such call, and the outputs are passive. Otherwise
    /// it records one call statement; recording allocates nothing on a tape that has
    /// recorded the same function before.
    ///
    /// # Errors
    ///
    /// - The errors of [`ExternalRule::evaluate`], unchanged.
    /// - `AllocationFailure` if the evaluation scratch of a first recording or of
    ///   a call with passive inputs cannot be allocated.
    /// - `ResourceLimit` or `SizeOverflow` if [`crate::Tape::linearize_once`]
    ///   cannot provide evaluation scratch within its storage limits.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use scioxide_ad::{ExternalRule, Real, Var, grad};
    /// use scioxide_core::SciOxideError;
    ///
    /// /// `y = x₀·x₁`.
    /// struct Product;
    /// impl ExternalRule<f64> for Product {
    ///     fn evaluate(&self, x: &[f64], y: &mut [f64]) -> Result<(), SciOxideError> {
    ///         y[0] = x[0] * x[1];
    ///         Ok(())
    ///     }
    ///     fn pullback(&self, x: &[f64], _: &[f64], w: &[f64], g: &mut [f64]) -> Result<(), SciOxideError> {
    ///         g[0] += w[0] * x[1];
    ///         g[1] += w[0] * x[0];
    ///         Ok(())
    ///     }
    /// }
    /// let rule: Arc<dyn ExternalRule<f64>> = Arc::new(Product);
    /// let g = grad(|x| { let mut y = [Var::constant(0.0)]; Var::external(&rule, x, &mut y)?; Ok(y[0]) }, &[3.0, 4.0])?;
    /// assert_eq!(g.as_slice(), [4.0, 3.0]);
    /// # Ok::<(), SciOxideError>(())
    /// ```
    pub fn external(
        rule: &Arc<dyn ExternalRule<V>>,
        inputs: &[Self],
        outputs: &mut [Self],
    ) -> Result<(), SciOxideError> {
        let Ok(recorder) = common(inputs.iter().copied()) else {
            outputs.fill(Self::passive_value(V::constant(
                <V::Scalar as scioxide_core::RealScalar>::NAN,
            )));
            return Ok(());
        };
        let n = inputs.len();
        Recorder::with_scratch(
            recorder,
            n + outputs.len(),
            scioxide_core::quantity!("external_rule_scratch"),
            |scratch| {
                let (values, results) = scratch.split_at_mut(n);
                for (value, input) in values.iter_mut().zip(inputs) {
                    *value = input.value();
                }
                rule.evaluate(values, results)?;
                if let Some(r) = recorder {
                    let slots = inputs.iter().map(|v| v.slot());
                    r.record_call(Rule::External(Arc::clone(rule)), n, slots, scratch);
                }
                Recorder::write_outputs(recorder, &scratch[n..], outputs);
                Ok(())
            },
        )
    }
}
