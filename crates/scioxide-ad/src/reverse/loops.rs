//! Checkpointed loops recorded as one call statement.

use alloc::sync::Arc;
use alloc::vec::Vec;

use scioxide_core::{ExecutionContext, RealScalar, SciOxideError};

use super::block::{Budget, Seeds};
use super::call::{Call, Rule};
use super::solve::common;
use super::{Tape, TapeOptions, TapeValue, Var, word};
use crate::real::sealed::{Loop, Token};
use crate::rules::Class;
use crate::{CheckpointAction, CheckpointSchedule, Dual, LoopBody, Real};

/// A loop body with its number type erased, so a call statement can keep it.
pub(crate) trait ErasedLoop<V: TapeValue>: Send + Sync {
    /// Advances `state` by step `index` on values.
    fn advance(&self, index: usize, state: &mut [V], parameters: &[V])
    -> Result<(), SciOxideError>;
    /// Advances `state` by step `index` on duals.
    fn advance_dual(
        &self,
        index: usize,
        state: &mut [Dual<V>],
        parameters: &[Dual<V>],
    ) -> Result<(), SciOxideError>;
    /// Records the step once for all the active rows.
    fn record_step(
        &self,
        tape: &mut Tape<V>,
        index: usize,
        point: &[V],
        n: usize,
    ) -> Result<(), SciOxideError>;
}

impl<S, V, B> ErasedLoop<V> for B
where
    S: RealScalar,
    V: TapeValue<Scalar = S>,
    B: LoopBody<S> + Send + Sync + 'static,
{
    fn advance(
        &self,
        index: usize,
        state: &mut [V],
        parameters: &[V],
    ) -> Result<(), SciOxideError> {
        self.step(index, state, parameters)
    }

    fn advance_dual(
        &self,
        index: usize,
        state: &mut [Dual<V>],
        parameters: &[Dual<V>],
    ) -> Result<(), SciOxideError> {
        self.step(index, state, parameters)
    }

    fn record_step(
        &self,
        tape: &mut Tape<V>,
        index: usize,
        point: &[V],
        n: usize,
    ) -> Result<(), SciOxideError> {
        tape.record(point, &|x, y| {
            let (state, parameters) = x.split_at(n);
            y.extend_from_slice(state);
            self.step(index, y, parameters)
        })
    }
}

fn buffer<T: Clone>(len: usize, fill: T) -> Result<Vec<T>, SciOxideError> {
    scioxide_core::backend::try_filled(len, fill, scioxide_core::quantity!("loop_scratch"))
}

/// Scratch for one nesting level. The vector holds at most one inner
/// tape, giving fallible allocation and indirection for nested loops.
#[derive(Debug)]
pub(super) struct Replay<V: TapeValue> {
    inner: Vec<Tape<V>>,
    values: Vec<V>,
    control: Vec<u64>,
}

impl<V: TapeValue> Replay<V> {
    pub(super) const fn new() -> Self {
        Self {
            inner: Vec::new(),
            values: Vec::new(),
            control: Vec::new(),
        }
    }

    pub(super) fn reserved_bytes(&self) -> usize {
        self.inner.capacity() * size_of::<Tape<V>>()
            + self.values.capacity() * size_of::<V>()
            + self.control.capacity() * size_of::<u64>()
            + self.inner.first().map_or(0, Tape::reserved_bytes)
    }

    /// Bytes for the largest step result beyond the retained stage.
    pub(super) fn extra_stage(&self, inputs: usize, width: usize) -> Option<usize> {
        let retained = self
            .inner
            .first()
            .map_or(0, |t| t.adjoints.stage.capacity());
        inputs
            .checked_mul(width)?
            .saturating_sub(retained)
            .checked_mul(size_of::<V>())
    }

    fn prepare(
        &mut self,
        values: usize,
        controls: usize,
        budget: Budget,
    ) -> Result<(), SciOxideError> {
        use scioxide_core::{backend::checked_mul, quantity};
        let scratch = quantity!("loop_scratch");
        let budget = budget
            .including(size_of::<Tape<V>>())?
            .including(checked_mul(
                values.max(self.values.capacity()),
                size_of::<V>(),
                scratch,
            )?)?
            .including(checked_mul(
                controls.max(self.control.capacity()),
                size_of::<u64>(),
                scratch,
            )?)?;
        if let Some(inner) = self.inner.first() {
            budget.including(inner.reserved_bytes())?;
        } else {
            scioxide_core::backend::try_reserve(&mut self.inner, 1, scratch)?;
            self.inner.push(Tape::default());
        }
        self.inner[0].options = TapeOptions::new().with_byte_limit(budget.remaining());
        super::tape::grow(&mut self.values, values, V::zero(), scratch)?;
        super::tape::grow(&mut self.control, controls, 0, scratch)
    }

    /// Replays primal states once per block, keeping the running state
    /// adjoints in the seed buffer and accumulating parameter adjoints by row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pullback(
        &mut self,
        body: &dyn ErasedLoop<V>,
        count: usize,
        schedule: &CheckpointSchedule,
        inputs: &[V],
        adjoints: &mut [V],
        gradients: &mut [V],
        budget: Budget,
        context: ExecutionContext<'_>,
    ) -> Result<(), SciOxideError> {
        use scioxide_core::{
            backend::{checked_add, checked_mul},
            quantity,
        };
        let n = adjoints.len() / count;
        let (initial, parameters) = inputs.split_at(n);
        let scratch = quantity!("loop_scratch");
        let snapshots_len = checked_mul(
            checked_add(schedule.checkpoint_slots(), 1, scratch)?,
            n,
            scratch,
        )?;
        let len = checked_add(
            snapshots_len,
            checked_add(n, inputs.len(), scratch)?,
            scratch,
        )?;
        self.prepare(len, schedule.control_slots(), budget)?;
        let tape = &mut self.inner[0];
        tape.reserve_variables(checked_add(inputs.len(), n, scratch)?)?;
        let (snapshots, rest) = self.values[..len].split_at_mut(snapshots_len);
        let (current, point) = rest.split_at_mut(n);
        snapshots[..n].copy_from_slice(initial);

        // Explicit schedules restore precomputed boundaries and emit no Save.
        if let Some(boundaries) = schedule.boundaries() {
            current.copy_from_slice(initial);
            let mut reached = 0;
            for (slot, &boundary) in boundaries.iter().enumerate().skip(1) {
                for index in reached..boundary {
                    super::sweep::check_interval(index, context)?;
                    body.advance(index, current, parameters)?;
                }
                reached = boundary;
                snapshots[slot * n..(slot + 1) * n].copy_from_slice(current);
            }
        }
        schedule.visit(schedule.steps(), &mut self.control, |action| {
            match action {
                CheckpointAction::Restore { slot, .. } => {
                    current.copy_from_slice(&snapshots[slot * n..(slot + 1) * n]);
                }
                CheckpointAction::Advance { start, end } => {
                    for index in start..end {
                        super::sweep::check_interval(index, context)?;
                        if index + 1 == end {
                            point[..n].copy_from_slice(current);
                        }
                        body.advance(index, current, parameters)?;
                    }
                }
                CheckpointAction::Save { slot, .. } => {
                    snapshots[slot * n..(slot + 1) * n].copy_from_slice(current);
                }
                CheckpointAction::Reverse { step } => {
                    context.check()?;
                    point[n..].copy_from_slice(parameters);
                    body.record_step(tape, step, point, n)?;
                    // A single product fits in the point storage now that the
                    // step has been recorded. No extra staging is needed.
                    let rows = if count == 1 && tape.recording.counts.calls == 0 {
                        tape.vjp_into(adjoints, point, context)?;
                        point.chunks_exact(inputs.len())
                    } else {
                        tape.products(count, Seeds::Rows(adjoints), context)?;
                        tape.adjoints.stage.chunks_exact(inputs.len())
                    };
                    for ((state, gradient), row) in adjoints
                        .chunks_exact_mut(n)
                        .zip(gradients.chunks_exact_mut(inputs.len()))
                        .zip(rows)
                    {
                        state.copy_from_slice(&row[..n]);
                        for (target, &g) in gradient[n..].iter_mut().zip(&row[n..]) {
                            *target += g;
                        }
                    }
                }
            }
            Ok(())
        })?;
        for (gradient, state) in gradients
            .chunks_exact_mut(inputs.len())
            .zip(adjoints.chunks_exact(n))
        {
            for (target, &a) in gradient.iter_mut().zip(state) {
                *target += a;
            }
        }
        Ok(())
    }
}

/// Writes the tangent of the final state by running the loop on duals.
pub(crate) fn pushforward<V: TapeValue>(
    body: &Arc<dyn ErasedLoop<V>>,
    steps: usize,
    inputs: &[V],
    input_tangents: &[V],
    output_tangents: &mut [V],
) -> Result<(), SciOxideError> {
    let n = output_tangents.len();
    let mut duals = buffer(inputs.len(), Dual::new(V::zero(), V::zero()))?;
    for (target, (&v, &t)) in duals.iter_mut().zip(inputs.iter().zip(input_tangents)) {
        *target = Dual::new(v, t);
    }
    let (state, parameters) = duals.split_at_mut(n);
    for index in 0..steps {
        body.advance_dual(index, state, parameters)?;
    }
    for (target, value) in output_tangents.iter_mut().zip(state.iter()) {
        *target = value.derivative();
    }
    Ok(())
}

impl<S: RealScalar, V: TapeValue<Scalar = S>> Loop<S> for Var<'_, V> {
    fn run_loop<B: LoopBody<S> + Send + Sync + 'static>(
        _: Token,
        body: &Arc<B>,
        steps: usize,
        state: &mut [Self],
        parameters: &[Self],
        schedule: &CheckpointSchedule,
    ) -> Result<(), SciOxideError> {
        let (n, q) = (state.len(), parameters.len());
        let mut values = buffer(n, V::zero())?;
        for (target, variable) in values.iter_mut().zip(state.iter()) {
            *target = variable.value();
        }
        let mut initial = buffer(n, V::zero())?;
        initial.copy_from_slice(&values);
        let mut parameter_values = buffer(q, V::zero())?;
        for (target, parameter) in parameter_values.iter_mut().zip(parameters) {
            *target = parameter.value();
        }
        for index in 0..steps {
            body.step(index, &mut values, &parameter_values)?;
        }
        let Ok(recorder) = common(state.iter().chain(parameters).copied()) else {
            state.fill(Var::constant(S::NAN));
            return Ok(());
        };
        let Some(r) = recorder else {
            for (target, &value) in state.iter_mut().zip(&values) {
                *target = Var::lift(value);
            }
            return Ok(());
        };
        let saved = r.full_position();
        initial
            .iter()
            .chain(&parameter_values)
            .chain(&values)
            .for_each(|&v| r.push_full(v));
        let erased: Arc<dyn ErasedLoop<V>> = Arc::clone(body) as Arc<dyn ErasedLoop<V>>;
        let index = r.push_call(Call {
            rule: Rule::Loop {
                body: erased,
                steps,
                schedule: schedule.try_clone()?,
            },
            inputs: n + q,
            outputs: n,
            saved,
        });
        let arguments = state.iter().chain(parameters).map(|v| (v.slot(), None));
        r.extended(Some(index), Class::Nonlinear, n + q, arguments);
        for (target, &value) in state.iter_mut().zip(&values) {
            let slot = r.push_word(word::CALL_OUTPUT);
            *target = Var::active(value, slot, r);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// `s ← s·(1 + p)` per step.
    struct Growth;

    impl LoopBody for Growth {
        fn step<R: Real>(&self, _: usize, s: &mut [R], p: &[R]) -> Result<(), SciOxideError> {
            s[0] *= p[0] + 1.0;
            s[1] += s[0] * p[0];
            Ok(())
        }
    }

    #[test]
    fn the_inner_tape_holds_one_step() {
        let body: Arc<dyn ErasedLoop<f64>> = Arc::new(Growth);
        let reverse = |steps, slots| {
            let mut replay = Replay::new();
            let schedule = CheckpointSchedule::binomial(steps, slots).unwrap();
            let mut adjoints = [0.0; 3];
            replay
                .pullback(
                    body.as_ref(),
                    1,
                    &schedule,
                    &[1.0, 0.0, 0.1],
                    &mut [1.0, 1.0],
                    &mut adjoints,
                    Budget::default(),
                    ExecutionContext::sequential(),
                )
                .unwrap();
            (replay.inner.pop().unwrap(), adjoints)
        };
        let (one, _) = reverse(1, 0);
        for (steps, slots) in [(40, 1), (40, 2), (40, 5)] {
            let (inner, adjoints) = reverse(steps, slots);
            assert_eq!(inner.requirements(), one.requirements());
            assert_eq!(inner.report().words(), one.report().words());
            // d s₀ / d s₀(0) = 1.1^steps.
            assert!(
                (adjoints[0] - 1.1_f64.powi(steps as i32) - adjoints_of_sum(steps)).abs()
                    < 1e-9 * adjoints[0]
            );
        }
    }

    /// The contribution of s₁ to ∂(s₀ + s₁)/∂s₀(0): Σₖ 0.1·1.1ᵏ⁺¹ for k < steps.
    fn adjoints_of_sum(steps: usize) -> f64 {
        (0..steps).map(|k| 0.1 * 1.1_f64.powi(k as i32 + 1)).sum()
    }
}
