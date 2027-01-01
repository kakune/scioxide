//! Single-invocation recording and the buffers lent to its callback.

use alloc::vec::Vec;

use scioxide_core::{ExecutionContext, SciOxideError, backend::checked_add, quantity};

use super::block::Budget;
use super::recorder::{Counts, Recorder};
use super::spill::Spill;
use super::{Linearization, Tape, TapeValue, Var, word};

/// Holds the outputs and working variables of a [single recording](Tape::linearize_once).
///
/// Both buffers start empty on every invocation. Only the outputs become part
/// of the linearization. The tape keeps both allocations for reuse and charges
/// their capacities against its [byte limit](crate::TapeOptions::with_byte_limit).
pub struct Buffers<'t, V: TapeValue> {
    outputs: Vec<Var<'t, V>>,
    scratch: Vec<Var<'t, V>>,
    spill: &'t Spill<'t, V>,
}

impl<V: TapeValue> core::fmt::Debug for Buffers<'_, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Buffers")
            .field("outputs", &self.outputs.len())
            .field("scratch", &self.scratch.len())
            .finish_non_exhaustive()
    }
}

impl<'t, V: TapeValue> Buffers<'t, V> {
    /// Resizes the output and scratch buffers and borrows them in that order.
    ///
    /// Each buffer retains its common prefix and initializes new entries to
    /// passive zeros. Shrinking discards the suffix and keeps the capacity.
    /// Growing beyond capacity reserves the requested length fallibly.
    ///
    /// # Errors
    ///
    /// Returns `SizeOverflow`, `ResourceLimit` or `AllocationFailure` if either
    /// reservation fails. Both lengths and their contents stay unchanged.
    #[allow(clippy::type_complexity)]
    pub fn resize(
        &mut self,
        outputs: usize,
        scratch: usize,
    ) -> Result<(&mut [Var<'t, V>], &mut [Var<'t, V>]), SciOxideError> {
        let variables = quantity!("tape_variables");
        self.spill.reserve(&mut self.outputs, outputs, variables)?;
        self.spill.reserve(&mut self.scratch, scratch, variables)?;
        let zero = Var::passive_value(V::zero());
        self.outputs.resize(outputs, zero);
        self.scratch.resize(scratch, zero);
        Ok((&mut self.outputs, &mut self.scratch))
    }

    /// Appends one output when the final output count is unknown.
    ///
    /// Growth is geometric for amortized constant cost. If the spare capacity
    /// would exceed the byte limit, request just the next entry.
    ///
    /// # Errors
    ///
    /// Returns `SizeOverflow`, `ResourceLimit` or `AllocationFailure` if the
    /// buffer cannot grow. Existing outputs stay unchanged.
    pub fn push_output(&mut self, value: Var<'t, V>) -> Result<(), SciOxideError> {
        let len = self.outputs.len();
        if len == self.outputs.capacity() {
            let variables = quantity!("tape_variables");
            let target = (2 * len).max(1);
            self.spill
                .reserve(&mut self.outputs, target, variables)
                .or_else(|_| self.spill.reserve(&mut self.outputs, len + 1, variables))?;
        }
        self.outputs.push(value);
        Ok(())
    }
}

impl<V: TapeValue> Tape<V> {
    /// Records a vector function at `point` once and returns its auxiliary result
    /// and the linearization of the outputs in [`Buffers`].
    ///
    /// Use this for a consuming iterator, expensive evaluation or metadata tied
    /// to the recorded values. After checking the context, point and initial
    /// storage, the tape calls `function` exactly once, even on failure.
    /// [`crate::checkpointed_loop`] can still replay its body during products.
    ///
    /// The tape writes directly into retained columns. It stores any excess in
    /// temporary chunks and joins them in linear time before returning. Both
    /// the chunks and the destination count against the
    /// [byte limit](crate::TapeOptions::with_byte_limit) during the join.
    /// See [Tapes](crate#tapes) for the choice of recording strategy.
    ///
    /// # Errors
    ///
    /// Returns the callback's error unchanged, even if a statement could not
    /// be stored. Converts tape errors with `E::from`, including the policy,
    /// cancellation and storage errors of [`Tape::linearize`]. On failure the
    /// tape is reusable and neither result is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use scioxide_ad::Tape;
    /// use scioxide_core::{ExecutionContext, SciOxideError};
    ///
    /// let (cx, mut tape) = (ExecutionContext::sequential(), Tape::<f64>::default());
    /// let mut samples = [1.0, 3.0].into_iter();
    /// let (count, mut linear) = tape.linearize_once(
    ///     move |x, b| samples.try_fold(0, |n, s| b.push_output(x[0] * s).map(|()| n + 1)),
    ///     &[2.0],
    ///     cx,
    /// )?;
    /// let mut g = [0.0];
    /// linear.vjp_into(&[1.0; 2][..count], &mut g, cx)?;
    /// assert_eq!((linear.values(), g), (&[2.0, 6.0][..], [4.0]));
    /// # Ok::<(), SciOxideError>(())
    /// ```
    ///
    /// Variables cannot escape through the auxiliary result or the error.
    ///
    /// ```compile_fail
    /// use scioxide_ad::Tape;
    /// use scioxide_core::{ExecutionContext, SciOxideError};
    /// let mut tape = Tape::<f64>::default();
    /// let _ = tape.linearize_once(
    ///     |x, _| Ok::<_, SciOxideError>(x[0]),
    ///     &[1.0],
    ///     ExecutionContext::sequential(),
    /// );
    /// ```
    pub fn linearize_once<T, E, F>(
        &mut self,
        function: F,
        point: &[V],
        context: ExecutionContext<'_>,
    ) -> Result<(T, Linearization<'_, V>), E>
    where
        E: From<SciOxideError>,
        F: for<'t> FnOnce(&[Var<'t, V>], &mut Buffers<'t, V>) -> Result<T, E>,
    {
        context.check()?;
        self.check_point(point)?;
        let result = self.record_single(point, function);
        self.report.reserved_bytes = self.reserved_bytes();
        result.map(|value| (value, Linearization::new(self)))
    }

    fn record_single<T, E, F>(&mut self, point: &[V], function: F) -> Result<T, E>
    where
        E: From<SciOxideError>,
        F: for<'t> FnOnce(&[Var<'t, V>], &mut Buffers<'t, V>) -> Result<T, E>,
    {
        let words = checked_add(point.len(), 1, quantity!("tape_words"))?;
        if words > self.recording.words.len() || point.len() > self.inputs.capacity() {
            self.grow_to(
                Counts {
                    words,
                    ..Counts::default()
                },
                point.len(),
            )?;
        }
        let budget = Budget::new(self.options.byte_limit()).including(self.reserved_bytes())?;
        let spill = Spill::new(budget, &mut self.adjoints, self.recording.retained());
        let recording = &mut self.recording;
        let mut recorder = Recorder::new(
            &mut recording.words,
            &mut recording.full,
            &mut recording.scalars,
            &mut recording.calls,
            &mut recording.scratch,
            self.options.word_limit,
        );
        recorder.spill = Some(&spill);
        recorder.push_word(word::INPUT);
        let mut inputs = self.inputs.take();
        inputs.extend(point.iter().map(|&value| recorder.input(value)));
        let mut buffers = Buffers {
            outputs: self.outputs.take(),
            scratch: self.scratch.take(),
            spill: &spill,
        };
        let outcome = function(&inputs, &mut buffers).and_then(|value| {
            spill.finish()?;
            let variables = checked_add(
                point.len(),
                buffers.outputs.len(),
                quantity!("tape_variables"),
            )?;
            recorder.save_outputs(
                &buffers.outputs,
                variables,
                &mut recording.slots,
                &mut recording.values,
            )?;
            Ok((value, variables))
        });
        self.inputs.keep(inputs);
        if spill.overrun() {
            // A rounded allocation exceeded the budget. Preserve the callback's
            // slices until it returns, then discard the affected storage.
            recording.slots = Vec::new();
            recording.values = Vec::new();
        } else {
            self.outputs.keep(buffers.outputs);
            self.scratch.keep(buffers.scratch);
        }
        let counts = recorder.counts();
        let faults = recorder.faults();
        let overflowed = recorder.overflowed();
        self.report.recorded_twice = false;
        self.report.words = counts.words;
        self.report.kinks = recorder.kinks();
        let (value, variables) = outcome?;
        let mut tails = spill.tails;
        self.check_recording(faults, counts, self.report.kinks)?;
        if overflowed || !self.has_variables(variables) {
            self.reserve_columns(counts, variables, tails.bytes())?;
            tails.join(&mut self.recording);
        }
        self.recording.commit(point.len(), counts);
        Ok(value)
    }
}
