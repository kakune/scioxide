//! Products of a read-only recording in reusable adjoint storage.

use alloc::vec::Vec;

use scioxide_core::{ExecutionContext, SciOxideError, backend::checked_mul, quantity};

use super::TapeValue;
use super::call::Pullback;
use super::loops::Replay;
use super::recorder::{Counts, Recording};
use super::sweep::{self, SweepError};
use super::tape::{Tape, bytes_for, grow};

/// Stores adjoints and staged results for [`Linearization::vjp_block_with`](crate::Linearization::vjp_block_with).
///
/// Share a linearization by reference and give each concurrent call its own
/// workspace. A workspace can serve different recordings of the same number
/// type. It grows fallibly on demand and retains its buffers for later calls,
/// independently of [`TapeOptions::byte_limit`](crate::TapeOptions::byte_limit).
///
/// Reuse the workspace across products to avoid repeatedly allocating and
/// initializing large buffers.
///
/// For `w` statement words, `s` values of recording scratch, `n` inputs and
/// `r` cotangents, a block of width `K ≤ ROWS` uses `K·w + (K + 1)·s + r·n`
/// values of type `V`. See [`Self::ROWS`] for the maximum width.
/// Checkpointed loops also retain snapshots, schedule control and
/// a tape for one step per nesting level. Structured operations on lanes and
/// derivative types may allocate additional temporary storage.
pub struct AdjointWorkspace<V: TapeValue> {
    pub(super) work: Vec<V>,
    pub(super) call_work: Vec<V>,
    pub(super) stage: Vec<V>,
    /// Leading values of `work` that may be nonzero.
    pub(super) dirty: usize,
    pub(super) replay: Replay<V>,
}

impl<V: TapeValue> core::fmt::Debug for AdjointWorkspace<V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdjointWorkspace")
            .field("reserved_bytes", &self.reserved_bytes())
            .finish_non_exhaustive()
    }
}

impl<V: TapeValue> Default for AdjointWorkspace<V> {
    fn default() -> Self {
        Self::new()
    }
}

pub(super) fn check_shape(
    count: usize,
    n: usize,
    m: usize,
    seeds: usize,
    results: usize,
) -> Result<(), SciOxideError> {
    let input = checked_mul(count, m, quantity!("cotangents"))?;
    let output = checked_mul(count, n, quantity!("adjoints"))?;
    crate::support::check_len(seeds, input)?;
    crate::support::check_len(results, output)
}

/// Bytes outside the buffers currently being sized, including any parent tape.
#[derive(Clone, Copy, Default)]
pub(super) struct Budget {
    other: usize,
    limit: Option<usize>,
}

impl Budget {
    pub(super) fn new(limit: Option<usize>) -> Self {
        Self { other: 0, limit }
    }

    pub(super) fn including(self, bytes: usize) -> Result<Self, SciOxideError> {
        let other = self.other.checked_add(bytes).ok_or_else(overflow)?;
        if let Some(limit) = self.limit
            && other > limit
        {
            return Err(SciOxideError::resource_limit(
                quantity!("tape_bytes"),
                other,
                limit,
            ));
        }
        Ok(Self { other, ..self })
    }

    /// Removes storage already included in this budget.
    pub(super) fn excluding(self, bytes: usize) -> Self {
        Self {
            other: self.other - bytes,
            ..self
        }
    }

    pub(super) fn remaining(self) -> Option<usize> {
        self.limit.map(|limit| limit - self.other)
    }
}

fn overflow() -> SciOxideError {
    SciOxideError::size_overflow(quantity!("tape_bytes"))
}

#[derive(Clone, Copy)]
pub(super) enum Seeds<'a, V> {
    Rows(&'a [V]),
    Identity,
}

/// Immutable inputs shared by every block and by retries at smaller widths.
struct Product<'a, V: TapeValue> {
    recording: &'a Recording<V>,
    count: usize,
    seeds: Seeds<'a, V>,
    context: ExecutionContext<'a>,
}

impl<V: TapeValue> Tape<V> {
    /// Uses disjoint borrows so the recording stays read-only throughout the sweep.
    pub(super) fn products(
        &mut self,
        count: usize,
        seeds: Seeds<'_, V>,
        context: ExecutionContext<'_>,
    ) -> Result<(), SciOxideError> {
        let budget = Budget::new(self.options.byte_limit()).including(self.recording_bytes())?;
        let outcome = self
            .adjoints
            .products(&self.recording, count, seeds, context, Some(budget));
        self.report.reserved_bytes = budget.other + self.adjoints.reserved_bytes();
        outcome
    }
}

impl<V: TapeValue> AdjointWorkspace<V> {
    /// The maximum number of cotangent rows in one reverse sweep.
    ///
    /// The width is a power of two up to eight, limited to 128 bytes of
    /// adjoints per word unless one value already exceeds that size.
    /// Splitting a large product at multiples of this width bounds staging
    /// storage without extra sweeps when the full width fits.
    pub const ROWS: usize = match size_of::<V>() {
        0..=16 => 8,
        17..=32 => 4,
        33..=64 => 2,
        _ => 1,
    };

    /// Creates an empty workspace without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            work: Vec::new(),
            call_work: Vec::new(),
            stage: Vec::new(),
            dirty: 0,
            replay: Replay::new(),
        }
    }

    /// Returns the bytes reserved by the workspace, including checkpoint
    /// replay at every nesting level. Excludes the shared recording and
    /// temporary allocations made by individual rules.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        let bytes = |buffer: &Vec<V>| buffer.capacity() * size_of::<V>();
        bytes(&self.work)
            + bytes(&self.call_work)
            + bytes(&self.stage)
            + self.replay.reserved_bytes()
    }

    /// Project the three flat buffers together. Replay uses the rest
    /// of the budget and checks its own storage as it grows.
    pub(super) fn buffer_bytes(&self, words: usize, scratch: usize, stage: usize) -> Option<usize> {
        bytes_for(&self.work, words)?
            .checked_add(bytes_for(&self.call_work, scratch)?)?
            .checked_add(bytes_for(&self.stage, stage)?)
    }

    /// Clear the prefix left by a tangent sweep, failure or unwind. Mark the
    /// new prefix before seeding so an interrupted sweep is safe to repeat.
    pub(super) fn begin_reverse(&mut self, words: usize) {
        self.work[..self.dirty].fill(V::zero());
        self.dirty = words;
    }

    /// The recorder tests column lengths, so every retained column must
    /// still have single-row scratch even after a shorter recording.
    pub(super) fn release(&mut self, keep: Counts) {
        self.replay = Replay::new();
        self.stage = Vec::new();
        self.work.truncate(keep.words);
        self.work.shrink_to_fit();
        self.dirty = self.dirty.min(keep.words);
        self.call_work.truncate(2 * keep.scratch);
        self.call_work.shrink_to_fit();
    }

    pub(super) fn products(
        &mut self,
        recording: &Recording<V>,
        count: usize,
        seeds: Seeds<'_, V>,
        context: ExecutionContext<'_>,
        tape: Option<Budget>,
    ) -> Result<(), SciOxideError> {
        context.check()?;
        let len = checked_mul(count, recording.inputs, quantity!("adjoints"))?;
        if len == 0 {
            return Ok(());
        }
        let product = Product {
            recording,
            count,
            seeds,
            context,
        };
        let budget = tape.unwrap_or_default();
        // A step's input count is known before replay. Its recording size
        // depends on the body and can only be checked when the step runs.
        let step = budget.limit.map_or(0, |_| {
            recording
                .calls()
                .filter(|call| call.needs_tape())
                .map(|call| call.inputs)
                .max()
                .unwrap_or(0)
        });
        let widest = count.min(Self::ROWS).next_power_of_two();
        let mut width = widest;
        let mut cached = true;
        loop {
            let retry = match self.prepare(recording.counts, len, step, width, budget) {
                // Prefer a narrower block that reuses the existing buffers.
                Err(_) if width > 1 => {
                    width /= 2;
                    continue;
                }
                // If even one row does not fit, recompute the width without
                // allocations retained from earlier products.
                Err(_) if cached => widest,
                Err(error) => return Err(error),
                // A replay may need more space than predicted. No row has
                // been published, so a smaller sweep can start over safely.
                Ok(remaining) => match self.sweep(&product, width, remaining) {
                    Err(SweepError::Storage(_)) if width > 1 || cached => (width / 2).max(1),
                    done => return done.map_err(SweepError::into_error),
                },
            };
            self.release(tape.map_or_else(Counts::default, |_| recording.retained()));
            cached = false;
            width = retry;
        }
    }

    /// Admit all buffers together before growing any of them.
    fn prepare(
        &mut self,
        counts: Counts,
        len: usize,
        step: usize,
        width: usize,
        budget: Budget,
    ) -> Result<Budget, SciOxideError> {
        let words = counts.words.checked_mul(width).ok_or_else(overflow)?;
        let scratch = counts.scratch.checked_mul(width + 1).ok_or_else(overflow)?;
        let bytes = self
            .buffer_bytes(words, scratch, len)
            .ok_or_else(overflow)?;
        let remaining = budget.including(bytes)?;
        let retained = remaining.including(self.replay.reserved_bytes())?;
        if width > 1 && step > 0 {
            retained.including(self.replay.extra_stage(step, width).ok_or_else(overflow)?)?;
        }
        grow(&mut self.stage, len, V::zero(), quantity!("adjoints"))?;
        grow(&mut self.work, words, V::zero(), quantity!("tape_adjoints"))?;
        grow(
            &mut self.call_work,
            scratch,
            V::zero(),
            quantity!("tape_call_work"),
        )?;
        Ok(remaining)
    }

    fn sweep(
        &mut self,
        product: &Product<'_, V>,
        width: usize,
        budget: Budget,
    ) -> Result<(), SweepError> {
        self.begin_reverse(width * product.recording.counts.words);
        (0..product.count).step_by(width).try_for_each(|first| {
            product.context.check()?;
            let rows = first..first + width.min(product.count - first);
            match rows.len() {
                1 => self.block::<1>(product, rows, budget),
                2 => self.block::<2>(product, rows, budget),
                3..=4 => self.block::<4>(product, rows, budget),
                _ => self.block::<8>(product, rows, budget),
            }
        })?;
        self.dirty = 0;
        product.context.check().map_err(Into::into)
    }

    fn block<const K: usize>(
        &mut self,
        product: &Product<'_, V>,
        rows: core::ops::Range<usize>,
        budget: Budget,
    ) -> Result<(), SweepError> {
        let recording = product.recording;
        let (n, m) = (recording.inputs, recording.slots.len());
        let work = &mut self.work.as_chunks_mut::<K>().0[..recording.counts.words];
        match product.seeds {
            Seeds::Rows(values) => {
                for (k, row) in rows.clone().enumerate() {
                    let row = &values[row * m..(row + 1) * m];
                    for (&slot, &seed) in recording.slots.iter().zip(row) {
                        work[slot as usize][k] += seed;
                    }
                }
            }
            Seeds::Identity => {
                for (k, &slot) in recording.slots[rows.clone()].iter().enumerate() {
                    work[slot as usize][k] += V::one();
                }
            }
        }
        sweep::reverse_block(
            recording,
            recording.counts,
            n + 1,
            work,
            &mut self.call_work,
            Pullback::Block(&mut self.replay, budget),
            product.context,
        )?;
        for (k, row) in rows.enumerate() {
            let out = &mut self.stage[row * n..(row + 1) * n];
            for (target, values) in out.iter_mut().zip(&work[1..=n]) {
                *target = values[k];
            }
        }
        work[..=n].fill([V::zero(); K]);
        Ok(())
    }
}
