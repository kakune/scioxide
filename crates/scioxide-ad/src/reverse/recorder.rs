//! The recorder a transform builds on its stack for one recording.
//!
//! Its columns are `&[Cell<_>]` views of the tape's vectors, so `Var` operators can
//! append statements through a shared reference. A statement that does not fit is
//! counted for a second pass, or stored in temporary chunks for `linearize_once`.

use alloc::vec::Vec;
use core::cell::Cell;

use scioxide_core::{SciOxideError, quantity};

use super::call::{Call, Rule};
use super::spill::Spill;
use super::tape::reserve;
use super::word::{self, Kind};
use super::{TapeValue, Var};
use crate::rules::Class;

/// Operands from two recorders met in one operation.
pub(crate) const MIXED: u8 = 1;
/// The recording exceeded the word limit.
pub(crate) const WORD_LIMIT: u8 = 2;

/// Lengths of the columns of a recording.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) words: usize,
    pub(crate) full: usize,
    pub(crate) scalars: usize,
    pub(crate) calls: usize,
    pub(crate) scratch: usize,
}

/// Read access to the columns of a recording, through plain slices or cells.
pub(crate) trait Columns<V: TapeValue> {
    fn word(&self, index: usize) -> u64;
    fn full(&self, index: usize) -> V;
    fn scalar(&self, index: usize) -> V::Scalar;
    /// Runs `f` with call `index`.
    fn with_call<R>(&self, index: usize, f: impl FnOnce(Option<&Call<V>>) -> R) -> R;
}

/// A recording owns its columns. Only the prefixes in `counts` belong to
/// the current function. Products share this value immutably.
pub(super) struct Recording<V: TapeValue> {
    pub(super) words: Vec<u64>,
    pub(super) full: Vec<V>,
    pub(super) scalars: Vec<V::Scalar>,
    pub(super) calls: Vec<Option<Call<V>>>,
    pub(super) scratch: Vec<V>,
    pub(super) counts: Counts,
    pub(super) inputs: usize,
    /// Published count, independent of output columns staged during a failed attempt.
    pub(super) outputs: usize,
    pub(super) slots: Vec<u32>,
    pub(super) values: Vec<V>,
}

impl<V: TapeValue> Default for Recording<V> {
    fn default() -> Self {
        Self {
            words: Vec::new(),
            full: Vec::new(),
            scalars: Vec::new(),
            calls: Vec::new(),
            scratch: Vec::new(),
            counts: Counts::default(),
            inputs: 0,
            outputs: 0,
            slots: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl<V: TapeValue> core::fmt::Debug for Recording<V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Recording")
            .field("counts", &self.counts)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

impl<V: TapeValue> Recording<V> {
    /// Publish the shape only after staging the outputs and all column tails.
    pub(super) fn commit(&mut self, inputs: usize, counts: Counts) {
        self.inputs = inputs;
        self.outputs = self.slots.len();
        self.counts = counts;
    }

    /// Column lengths available for a new recording without growth.
    pub(super) fn retained(&self) -> Counts {
        Counts {
            words: self.words.len(),
            full: self.full.len(),
            scalars: self.scalars.len(),
            calls: self.calls.len(),
            scratch: self.scratch.len(),
        }
    }

    pub(super) fn calls(&self) -> impl Iterator<Item = &Call<V>> {
        self.calls[..self.counts.calls].iter().flatten()
    }
}

impl<V: TapeValue> Columns<V> for Recording<V> {
    #[inline(always)]
    fn word(&self, index: usize) -> u64 {
        self.words.get(index).copied().unwrap_or(word::INPUT)
    }
    #[inline(always)]
    fn full(&self, index: usize) -> V {
        self.full
            .get(index)
            .copied()
            .unwrap_or_else(|| V::constant(<V::Scalar as scioxide_core::RealScalar>::NAN))
    }
    #[inline(always)]
    fn scalar(&self, index: usize) -> V::Scalar {
        self.scalars
            .get(index)
            .copied()
            .unwrap_or(<V::Scalar as scioxide_core::RealScalar>::NAN)
    }
    #[inline]
    fn with_call<R>(&self, index: usize, f: impl FnOnce(Option<&Call<V>>) -> R) -> R {
        f(self.calls.get(index).and_then(Option::as_ref))
    }
}

/// The recorder of one recording.
pub(crate) struct Recorder<'r, V: TapeValue> {
    words: &'r [Cell<u64>],
    full: &'r [Cell<V>],
    scalars: &'r [Cell<V::Scalar>],
    calls: &'r [Cell<Option<Call<V>>>],
    scratch: Cell<Option<&'r mut [V]>>,
    pub(super) spill: Option<&'r Spill<'r, V>>,
    word_count: Cell<usize>,
    full_count: Cell<usize>,
    scalar_count: Cell<usize>,
    call_count: Cell<usize>,
    scratch_need: Cell<usize>,
    kinks: Cell<u64>,
    valid_lanes: Cell<usize>,
    faults: Cell<u8>,
    word_limit: usize,
}

impl<'r, V: TapeValue> Recorder<'r, V> {
    pub(crate) fn new(
        words: &'r mut [u64],
        full: &'r mut [V],
        scalars: &'r mut [V::Scalar],
        calls: &'r mut [Option<Call<V>>],
        scratch: &'r mut [V],
        word_limit: usize,
    ) -> Self {
        Self {
            words: Cell::from_mut(words).as_slice_of_cells(),
            full: Cell::from_mut(full).as_slice_of_cells(),
            scalars: Cell::from_mut(scalars).as_slice_of_cells(),
            calls: Cell::from_mut(calls).as_slice_of_cells(),
            scratch: Cell::new(Some(scratch)),
            spill: None,
            word_count: Cell::new(0),
            full_count: Cell::new(0),
            scalar_count: Cell::new(0),
            call_count: Cell::new(0),
            scratch_need: Cell::new(0),
            kinks: Cell::new(0),
            valid_lanes: Cell::new(usize::MAX),
            faults: Cell::new(0),
            word_limit,
        }
    }

    /// Appends a statement word and returns its slot.
    #[inline(always)]
    pub(crate) fn push_word(&self, word: u64) -> u32 {
        let index = self.word_count.get();
        self.word_count.set(index + 1);
        if let Some(cell) = self.words.get(index) {
            cell.set(word);
        } else if let Some(spill) = self.spill
            && index < self.word_limit
        {
            spill.push(&spill.tails.words, word);
        }
        if index >= self.word_limit {
            self.fault(WORD_LIMIT);
            return 0;
        }
        index as u32
    }

    #[inline(always)]
    pub(crate) fn push_full(&self, value: V) {
        let index = self.full_count.get();
        self.full_count.set(index + 1);
        if let Some(cell) = self.full.get(index) {
            cell.set(value);
        } else if let Some(spill) = self.spill {
            spill.push(&spill.tails.full, value);
        }
    }

    #[inline(always)]
    pub(crate) fn push_scalar(&self, value: V::Scalar) {
        let index = self.scalar_count.get();
        self.scalar_count.set(index + 1);
        if let Some(cell) = self.scalars.get(index) {
            cell.set(value);
        } else if let Some(spill) = self.spill {
            spill.push(&spill.tails.scalars, value);
        }
    }

    /// Save the inputs and outputs together, followed by the argument slots.
    pub(super) fn record_call(
        &self,
        rule: Rule<V>,
        inputs: usize,
        arguments: impl Iterator<Item = u32>,
        values: &[V],
    ) {
        let call = Call {
            rule,
            inputs,
            outputs: values.len() - inputs,
            saved: self.full_count.get(),
        };
        values.iter().for_each(|&value| self.push_full(value));
        // Products stage the values and adjoints of every call in the call scratch.
        self.scratch_need
            .set(self.scratch_need.get().max(values.len()));
        let index = self.call_count.get();
        self.call_count.set(index + 1);
        if let Some(cell) = self.calls.get(index) {
            cell.set(Some(call));
        } else if let Some(spill) = self.spill {
            spill.push(&spill.tails.calls, Some(call));
        }
        self.extended(
            Some(index.min(u32::MAX as usize) as u32),
            Class::Nonlinear,
            inputs,
            arguments.map(|slot| (slot, None)),
        );
    }

    /// Finish a call statement, or return passive results for passive inputs.
    pub(super) fn write_outputs(
        recorder: Option<&'r Self>,
        values: &[V],
        outputs: &mut [Var<'r, V>],
    ) {
        for (target, &value) in outputs.iter_mut().zip(values) {
            *target = match recorder {
                Some(r) => Var::active(value, r.push_word(word::CALL_OUTPUT), r),
                None => Var::passive_value(value),
            };
        }
    }

    /// Lend retained evaluation scratch, or obtain it for this attempt.
    pub(super) fn with_scratch<R>(
        recorder: Option<&Self>,
        len: usize,
        quantity: scioxide_core::Quantity,
        f: impl FnOnce(&mut [V]) -> Result<R, SciOxideError>,
    ) -> Result<R, SciOxideError> {
        if let Some(r) = recorder {
            match r.scratch.take() {
                Some(scratch) if scratch.len() >= len => {
                    let result = f(&mut scratch[..len]);
                    r.scratch.set(Some(scratch));
                    return result;
                }
                other => r.scratch.set(other),
            }
            if let Some(spill) = r.spill {
                return spill.with_scratch(len, f);
            }
        }
        f(&mut scioxide_core::backend::try_filled(
            len,
            V::zero(),
            quantity,
        )?)
    }

    /// Save output slots and values while their recorder is still in scope.
    pub(super) fn save_outputs(
        &self,
        results: &[Var<'r, V>],
        capacity: usize,
        slots: &mut Vec<u32>,
        values: &mut Vec<V>,
    ) -> Result<(), SciOxideError> {
        let quantity = quantity!("tape_outputs");
        if let Some(spill) = self.spill {
            spill.reserve(slots, capacity, quantity)?;
            spill.reserve(values, capacity, quantity)?;
        } else {
            reserve(slots, capacity, quantity)?;
            reserve(values, capacity, quantity)?;
        }
        slots.clear();
        values.clear();
        for result in results {
            let slot = match result.recorder() {
                Some(r) if !core::ptr::eq(r, self) => {
                    self.fault(MIXED);
                    0
                }
                _ => result.slot(),
            };
            slots.push(slot);
            values.push(result.value());
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn fault(&self, fault: u8) {
        self.faults.set(self.faults.get() | fault);
    }

    #[inline(always)]
    pub(crate) fn faults(&self) -> u8 {
        self.faults.get()
    }

    #[inline(always)]
    pub(crate) fn add_kinks(&self, hits: u64) {
        self.kinks.set(self.kinks.get() + hits);
    }

    pub(crate) fn kinks(&self) -> u64 {
        self.kinks.get()
    }

    /// The number of leading lanes whose kink hits are counted.
    #[inline(always)]
    pub(crate) fn valid_lanes(&self) -> usize {
        self.valid_lanes.get()
    }

    /// Counts kink hits only in the first `lanes` lanes (padded lanes repeat an
    /// item and are not counted).
    pub(crate) fn set_valid_lanes(&self, lanes: usize) {
        self.valid_lanes.set(lanes);
    }

    /// Resets every column to `mark`; kink counts are kept.
    pub(crate) fn rewind(&self, mark: Counts) {
        self.word_count.set(mark.words);
        self.full_count.set(mark.full);
        self.scalar_count.set(mark.scalars);
        self.call_count.set(mark.calls);
    }

    /// The column lengths counted so far.
    pub(crate) fn counts(&self) -> Counts {
        Counts {
            words: self.word_count.get(),
            full: self.full_count.get(),
            scalars: self.scalar_count.get(),
            calls: self.call_count.get(),
            scratch: self.scratch_need.get(),
        }
    }

    /// Whether some statement did not fit.
    pub(crate) fn overflowed(&self) -> bool {
        let counts = self.counts();
        counts.words > self.words.len()
            || counts.full > self.full.len()
            || counts.scalars > self.scalars.len()
            || counts.calls > self.calls.len()
            || self.scratch_need.get() > self.scratch_len()
    }

    fn scratch_len(&self) -> usize {
        let scratch = self.scratch.take();
        let len = scratch.as_ref().map_or(0, |s| s.len());
        self.scratch.set(scratch);
        len
    }

    /// Records an independent input and returns it.
    #[inline]
    pub(crate) fn input(&'r self, value: V) -> Var<'r, V> {
        let slot = self.push_word(word::INPUT);
        Var::active(value, slot, self)
    }

    /// Records a unary statement.
    #[inline(always)]
    pub(crate) fn unary(&self, kind: Kind, class: Class, slot: u32) -> u32 {
        self.push_word(word::unary(kind, class, slot))
    }

    /// Records a binary statement.
    #[inline(always)]
    pub(crate) fn binary(&self, kinds: [Kind; 2], class: Class, slots: [u32; 2]) -> u32 {
        self.push_word(word::binary(kinds, class, slots))
    }

    /// Records an extended statement with `count` arguments given as (slot, full
    /// partial) pairs.
    pub(crate) fn extended(
        &self,
        call: Option<u32>,
        class: Class,
        count: usize,
        arguments: impl Iterator<Item = (u32, Option<V>)>,
    ) -> u32 {
        let count = count.min(word::MAX_WORDS - 1) as u32;
        let header = word::header(call, class, count);
        self.push_word(header);
        for (slot, partial) in arguments {
            let kind = match partial {
                Some(partial) => {
                    self.push_full(partial);
                    Kind::Full
                }
                None => Kind::One,
            };
            self.push_word(word::argument(kind, slot));
        }
        self.push_word(header)
    }
}

impl<V: TapeValue> Columns<V> for Recorder<'_, V> {
    #[inline(always)]
    fn word(&self, index: usize) -> u64 {
        self.words.get(index).map_or(word::INPUT, Cell::get)
    }
    #[inline(always)]
    fn full(&self, index: usize) -> V {
        self.full.get(index).map_or_else(
            || V::constant(<V::Scalar as scioxide_core::RealScalar>::NAN),
            Cell::get,
        )
    }
    #[inline(always)]
    fn scalar(&self, index: usize) -> V::Scalar {
        self.scalars
            .get(index)
            .map_or(<V::Scalar as scioxide_core::RealScalar>::NAN, Cell::get)
    }
    fn with_call<R>(&self, index: usize, f: impl FnOnce(Option<&Call<V>>) -> R) -> R {
        match self.calls.get(index) {
            Some(cell) => {
                let call = cell.take();
                let result = f(call.as_ref());
                cell.set(call);
                result
            }
            None => f(None),
        }
    }
}
