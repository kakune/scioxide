//! Reverse and tangent sweeps over a recording.
//!
//! A sweep is one loop over statement words. Every update is an absolute-zero
//! product ([`Real::azmul`](crate::Real::azmul)), so an infinite partial times a zero
//! adjoint or tangent contributes zero. Both sweeps call `context.check()` every
//! 1,024 words.

use scioxide_core::{ExecutionContext, RealScalar, SciOxideError, SciOxideErrorView};

use super::TapeValue;
use super::call::{Call, Pullback};
use super::recorder::{Columns, Counts};
use super::word::{Kind, Word};
use crate::Mask as _;

/// Words between cancellation checks.
const CHECK_INTERVAL: usize = 1024;

/// Polls during long extended statements and checkpoint replay.
#[inline]
pub(super) fn check_interval(
    index: usize,
    context: ExecutionContext<'_>,
) -> Result<(), SciOxideError> {
    if index.is_multiple_of(CHECK_INTERVAL) {
        context.check()?;
    }
    Ok(())
}

/// A partial read in recording order for a tangent sweep.
#[derive(Clone, Copy)]
enum Partial<V: TapeValue> {
    Full(V),
    Scalar(V::Scalar),
    One,
    MinusOne,
}

impl<V: TapeValue> Partial<V> {
    /// Returns `partial · value` with absolute-zero products.
    #[inline(always)]
    fn apply(self, value: V) -> V {
        match self {
            Self::Full(partial) => partial.azmul(value),
            Self::Scalar(partial) => V::constant(partial).azmul(value),
            Self::One => value,
            Self::MinusOne => -value,
        }
    }
}

/// Cursors into the partial columns.
struct Cursor {
    full: usize,
    scalars: usize,
}

impl Cursor {
    /// Pop once per argument. Dispatch on the partial kind outside the row loop.
    #[inline(always)]
    fn pull<V: TapeValue, C: Columns<V>, const K: usize>(
        &mut self,
        columns: &C,
        kind: Kind,
        target: &mut [V; K],
        adjoint: &[V; K],
    ) {
        let partial = match kind {
            Kind::Full => {
                self.full -= 1;
                columns.full(self.full)
            }
            Kind::Scalar => {
                self.scalars -= 1;
                V::constant(columns.scalar(self.scalars))
            }
            Kind::One => {
                for (value, &seed) in target.iter_mut().zip(adjoint) {
                    *value += seed;
                }
                return;
            }
            Kind::MinusOne => {
                for (value, &seed) in target.iter_mut().zip(adjoint) {
                    *value += -seed;
                }
                return;
            }
        };
        for (value, &seed) in target.iter_mut().zip(adjoint) {
            *value += partial.azmul(seed);
        }
    }

    #[inline(always)]
    fn next<V: TapeValue, C: Columns<V>>(&mut self, columns: &C, kind: Kind) -> Partial<V> {
        match kind {
            Kind::Full => {
                let partial = columns.full(self.full);
                self.full += 1;
                Partial::Full(partial)
            }
            Kind::Scalar => {
                let partial = columns.scalar(self.scalars);
                self.scalars += 1;
                Partial::Scalar(partial)
            }
            Kind::One => Partial::One,
            Kind::MinusOne => Partial::MinusOne,
        }
    }
}

fn short_scratch() -> SciOxideError {
    SciOxideError::accounting_invariant("call scratch shorter than the recording needs", None)
}

/// Only internal storage failures can be retried. External rules may
/// return the same error kinds and must propagate unchanged.
pub(super) enum SweepError {
    Storage(SciOxideError),
    Stop(SciOxideError),
}

impl From<SciOxideError> for SweepError {
    fn from(error: SciOxideError) -> Self {
        Self::Stop(error)
    }
}

impl SweepError {
    pub(super) fn internal(error: SciOxideError) -> Self {
        match error.view() {
            SciOxideErrorView::ResourceLimit { resource, .. }
                if resource == scioxide_core::quantity!("tape_bytes") =>
            {
                Self::Storage(error)
            }
            SciOxideErrorView::AllocationFailure { .. } => Self::Storage(error),
            _ => Self::Stop(error),
        }
    }

    pub(super) fn into_error(self) -> SciOxideError {
        match self {
            Self::Storage(error) | Self::Stop(error) => error,
        }
    }
}

/// Sweeps the statements of words `stop..end.words` in reverse, adding the
/// adjoint of each statement to its arguments and clearing it.
///
/// Input words are skipped and keep their adjoints, so the caller reads and
/// clears them afterwards.
pub(crate) fn reverse<V: TapeValue, C: Columns<V>>(
    columns: &C,
    end: Counts,
    stop: usize,
    work: &mut [V],
    call_work: &mut [V],
    context: ExecutionContext<'_>,
) -> Result<(), SciOxideError> {
    reverse_block(
        columns,
        end,
        stop,
        work.as_chunks_mut::<1>().0,
        call_work,
        Pullback::Single,
        context,
    )
    .map_err(SweepError::into_error)
}

/// The current word follows all its arguments. Borrow it separately so that
/// repeated argument slots can be updated in the same order as in a scalar VJP.
pub(super) fn reverse_block<V: TapeValue, C: Columns<V>, const K: usize>(
    columns: &C,
    end: Counts,
    stop: usize,
    work: &mut [[V; K]],
    call_work: &mut [V],
    mut mode: Pullback<'_, V>,
    context: ExecutionContext<'_>,
) -> Result<(), SweepError> {
    context.check()?;
    let mut cursor = Cursor {
        full: end.full,
        scalars: end.scalars,
    };
    let mut index = end.words;
    let mut since_check = 0;
    while index > stop {
        index -= 1;
        since_check += 1;
        if since_check >= CHECK_INTERVAL {
            since_check = 0;
            context.check()?;
        }
        let word = Word(columns.word(index));
        let arity = word.arity();
        if arity == 0 {
            continue;
        }
        let (arguments, rest) = work.split_at_mut(index);
        let adjoint = &mut rest[0];
        match arity {
            1 => cursor.pull(columns, word.kind0(), &mut arguments[word.slot0()], adjoint),
            2 => {
                cursor.pull(columns, word.kind1(), &mut arguments[word.slot1()], adjoint);
                cursor.pull(columns, word.kind0(), &mut arguments[word.slot0()], adjoint);
            }
            _ => {
                let count = word.count();
                since_check += count;
                let first = index - count;
                index = first - 1;
                if word.is_call() {
                    let saved = columns.with_call(word.call(), |call| {
                        reverse_call(
                            columns, call, arguments, rest, call_work, &mut mode, context,
                        )
                    })?;
                    cursor.full -= saved;
                    continue;
                }
                for k in (0..count).rev() {
                    check_interval(k, context)?;
                    let argument = Word(columns.word(first + k));
                    cursor.pull(
                        columns,
                        argument.kind0(),
                        &mut arguments[argument.slot0()],
                        adjoint,
                    );
                }
            }
        }
        *adjoint = [V::zero(); K];
    }
    context.check().map_err(Into::into)
}

/// Gather active rows, evaluate a structured rule once and scatter by input.
#[inline(never)]
fn reverse_call<V: TapeValue, C: Columns<V>, const K: usize>(
    columns: &C,
    call: Option<&Call<V>>,
    arguments: &mut [[V; K]],
    rest: &mut [[V; K]],
    call_work: &mut [V],
    mode: &mut Pullback<'_, V>,
    context: ExecutionContext<'_>,
) -> Result<usize, SweepError> {
    let call =
        call.ok_or_else(|| SciOxideError::accounting_invariant("missing call entry", None))?;
    let (inputs, outputs) = (call.inputs, call.outputs);
    let first = arguments.len() - inputs;
    let size = call.saved_len();
    if call_work.len() / (K + 1) < size {
        return Err(short_scratch().into());
    }
    let (values, scratch) = call_work.split_at_mut(size);
    let (seeds, gradients) = scratch.split_at_mut(K * outputs);
    // Compact active rows in order. A zero primal alone does
    // not imply that a dual or jet adjoint is zero.
    let mut rows = [0; K];
    let mut active = 0;
    let bars = &mut rest[1..=outputs];
    for row in 0..K {
        let mut nonzero = false;
        for (j, bar) in bars.iter_mut().enumerate() {
            check_interval(j, context)?;
            let value = core::mem::replace(&mut bar[row], V::zero());
            seeds[active * outputs + j] = value;
            nonzero = nonzero || !crate::support::is_zero(value).all();
        }
        if nonzero {
            rows[active] = row;
            active += 1;
        }
    }
    if active == 0 {
        return Ok(size);
    }
    for (k, value) in values.iter_mut().enumerate() {
        check_interval(k, context)?;
        *value = columns.full(call.saved + k);
    }
    let gradients = &mut gradients[..active * inputs];
    gradients.fill(V::zero());
    call.pullback(
        values,
        active,
        &mut seeds[..active * outputs],
        gradients,
        mode,
        context,
    )?;
    for j in 0..inputs {
        check_interval(j, context)?;
        let slot = Word(columns.word(first + j)).slot0();
        let target = &mut arguments[slot];
        for (k, &row) in rows[..active].iter().enumerate() {
            target[row] += gradients[k * inputs + j];
        }
    }
    Ok(size)
}

/// Propagates tangents after the constant and independent inputs, which
/// the caller has seeded. These words consume no partials.
pub(crate) fn tangent<V: TapeValue, C: Columns<V>>(
    columns: &C,
    start: usize,
    end: usize,
    work: &mut [V],
    call_work: &mut [V],
    context: ExecutionContext<'_>,
) -> Result<(), SciOxideError> {
    context.check()?;
    let mut cursor = Cursor {
        full: 0,
        scalars: 0,
    };
    let work = &mut work[..end];
    let mut index = start;
    let mut since_check = 0;
    while index < end {
        since_check += 1;
        if since_check >= CHECK_INTERVAL {
            since_check = 0;
            context.check()?;
        }
        let word = Word(columns.word(index));
        match word.arity() {
            0 => {}
            1 => {
                let partial = cursor.next(columns, word.kind0());
                work[index] = partial.apply(work[word.slot0()]);
            }
            2 => {
                let left = cursor.next(columns, word.kind0());
                let right = cursor.next(columns, word.kind1());
                work[index] = left.apply(work[word.slot0()]) + right.apply(work[word.slot1()]);
            }
            _ => {
                let count = word.count();
                since_check += count;
                let copy = index + count + 1;
                if word.is_call() {
                    let saved = columns.with_call(word.call(), |call| {
                        let Some(call) = call else {
                            return Err(SciOxideError::accounting_invariant(
                                "missing call entry",
                                None,
                            ));
                        };
                        let (inputs, outputs) = (call.inputs, call.outputs);
                        if call_work.len() < 2 * (inputs + outputs) {
                            return Err(short_scratch());
                        }
                        let (values, rest) = call_work.split_at_mut(inputs + outputs);
                        let (input_tangents, rest) = rest.split_at_mut(inputs);
                        let output_tangents = &mut rest[..outputs];
                        for (k, value) in values.iter_mut().enumerate() {
                            check_interval(k, context)?;
                            *value = columns.full(call.saved + k);
                        }
                        for (k, tangent) in input_tangents.iter_mut().enumerate() {
                            check_interval(k, context)?;
                            *tangent = work[Word(columns.word(index + 1 + k)).slot0()];
                        }
                        let (input_values, output_values) = values.split_at(inputs);
                        call.pushforward(
                            input_values,
                            output_values,
                            input_tangents,
                            output_tangents,
                        )?;
                        for (k, &tangent) in output_tangents.iter().enumerate() {
                            check_interval(k, context)?;
                            work[copy + 1 + k] = tangent;
                        }
                        Ok(call.saved_len())
                    })?;
                    cursor.full += saved;
                } else {
                    let mut sum = V::constant(<V::Scalar as RealScalar>::NEG_ZERO);
                    for k in 0..count {
                        check_interval(k, context)?;
                        let argument = Word(columns.word(index + 1 + k));
                        let partial = cursor.next(columns, argument.kind0());
                        sum += partial.apply(work[argument.slot0()]);
                    }
                    work[copy] = sum;
                }
                index = copy;
            }
        }
        index += 1;
    }
    context.check()
}
