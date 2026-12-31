//! Call statements: rules the tape applies as one statement.

use alloc::sync::Arc;

use scioxide_core::{ExecutionContext, SciOxideError};

use super::TapeValue;
use super::block::Budget;
use super::external::ExternalRule;
use super::loops::Replay;
use super::sweep::SweepError;
use crate::real::sealed::Token;
use crate::structured::{Factor, subtract_product};

/// One entry of the call table of a recording.
///
/// The inputs and outputs of the call are saved in the full partial column at
/// `saved`, inputs first.
pub(crate) struct Call<V: TapeValue> {
    pub(crate) rule: Rule<V>,
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    pub(crate) saved: usize,
}

/// The rule of a call statement.
pub(crate) enum Rule<V: TapeValue> {
    External(Arc<dyn ExternalRule<V>>),
    /// `X = A⁻¹·B`: inputs are `A` (`n²`) then `B`, outputs `X`.
    Solve(Factor<V::Scalar>),
    /// A checkpointed loop: inputs are the initial state then the parameters,
    /// outputs the final state.
    Loop {
        body: Arc<dyn super::loops::ErasedLoop<V>>,
        steps: usize,
        schedule: crate::CheckpointSchedule,
    },
}

/// Single products use the scalar rule. Even a one-row tail of a block
/// product uses the block rule and the same caller-owned replay storage.
pub(super) enum Pullback<'a, V: TapeValue> {
    Single,
    Block(&'a mut Replay<V>, Budget),
}

impl<V: TapeValue> Call<V> {
    /// Values the call keeps in the full partial column.
    #[inline]
    pub(crate) const fn saved_len(&self) -> usize {
        self.inputs + self.outputs
    }

    /// Adds a pullback for each active row. The output adjoints are scratch.
    pub(super) fn pullback(
        &self,
        values: &[V],
        count: usize,
        output_adjoints: &mut [V],
        input_adjoints: &mut [V],
        mode: &mut Pullback<'_, V>,
        context: ExecutionContext<'_>,
    ) -> Result<(), SweepError> {
        let (inputs, outputs) = values.split_at(self.inputs);
        match &self.rule {
            Rule::External(rule) if matches!(mode, Pullback::Block(..)) => rule
                .pullback_block(count, inputs, outputs, output_adjoints, input_adjoints)
                .map_err(Into::into),
            Rule::External(rule) => rule
                .pullback(inputs, outputs, output_adjoints, input_adjoints)
                .map_err(Into::into),
            Rule::Solve(factor) => {
                // Place all right-hand sides side by side. The input scratch
                // contains at least as many values as the right-hand sides.
                let n = factor.order();
                let columns = self.outputs / n;
                let stride = count * columns;
                if count > 1 {
                    let packed = &mut input_adjoints[..output_adjoints.len()];
                    for (k, row) in output_adjoints.chunks_exact(self.outputs).enumerate() {
                        for (source, target) in row
                            .chunks_exact(columns)
                            .zip(packed.chunks_exact_mut(stride))
                        {
                            target[k * columns..(k + 1) * columns].copy_from_slice(source);
                        }
                    }
                    output_adjoints.copy_from_slice(packed);
                    packed.fill(V::zero());
                }
                // λ = A⁻ᵀ·x̄, b̄ += λ, Ā −= λ·xᵀ. Preserve the order of
                // summation over the original columns for each product.
                V::solve_factored(Token(()), factor, &inputs[..n * n], output_adjoints, true)
                    .map_err(SweepError::internal)?;
                for (row, adjoints) in input_adjoints.chunks_exact_mut(self.inputs).enumerate() {
                    let (a_bar, b_bar) = adjoints.split_at_mut(n * n);
                    for (i, rhs) in output_adjoints.chunks_exact(stride).enumerate() {
                        let lambda = &rhs[row * columns..(row + 1) * columns];
                        for (b, &l) in b_bar[i * columns..].iter_mut().zip(lambda) {
                            *b += l;
                        }
                        for (a, x) in a_bar[i * n..].iter_mut().zip(outputs.chunks_exact(columns)) {
                            *a = lambda.iter().zip(x).fold(*a, |sum, (&l, &v)| sum - l * v);
                        }
                    }
                }
                Ok(())
            }
            Rule::Loop { body, schedule, .. } => {
                let mut temporary = Replay::new();
                let (state, budget) = match mode {
                    Pullback::Single => (&mut temporary, Budget::default()),
                    Pullback::Block(state, budget) => (&mut **state, *budget),
                };
                state
                    .pullback(
                        body.as_ref(),
                        count,
                        schedule,
                        inputs,
                        output_adjoints,
                        input_adjoints,
                        budget,
                        context,
                    )
                    .map_err(SweepError::internal)
            }
        }
    }

    /// Writes `J·input_tangents` to `output_tangents`.
    pub(crate) fn pushforward(
        &self,
        inputs: &[V],
        outputs: &[V],
        input_tangents: &[V],
        output_tangents: &mut [V],
    ) -> Result<(), SciOxideError> {
        match &self.rule {
            Rule::External(rule) => {
                rule.pushforward(inputs, outputs, input_tangents, output_tangents)
            }
            Rule::Solve(factor) => {
                // ẋ = A⁻¹·(ḃ − Ȧ·x).
                let n = factor.order();
                let (a, _) = inputs.split_at(n * n);
                let (a_dot, b_dot) = input_tangents.split_at(n * n);
                output_tangents.copy_from_slice(b_dot);
                subtract_product(output_tangents, a_dot, outputs, n, false);
                V::solve_factored(Token(()), factor, a, output_tangents, false)
            }
            Rule::Loop { body, steps, .. } => {
                super::loops::pushforward(body, *steps, inputs, input_tangents, output_tangents)
            }
        }
    }

    /// Whether products of the call need state owned by a tape.
    pub(crate) const fn needs_tape(&self) -> bool {
        match self.rule {
            Rule::External(_) | Rule::Solve(_) => false,
            Rule::Loop { .. } => true,
        }
    }
}
