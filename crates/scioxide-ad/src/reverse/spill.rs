//! Temporary column tails for a single invocation. Operators retain only slot
//! numbers, never references into a tail. This lets each push take its vector
//! out of a cell and return it before any user code can run.

use alloc::vec::Vec;
use core::cell::{Cell, OnceCell};

use scioxide_core::{Quantity, SciOxideError, quantity};

use super::block::Budget;
use super::call::Call;
use super::recorder::{Counts, Recording};
use super::{AdjointWorkspace, TapeValue};

/// All allocations made while the tape's columns are borrowed share one budget.
pub(super) struct Spill<'a, V: TapeValue> {
    budget: Cell<Budget>,
    adjoints: &'a Cell<AdjointWorkspace<V>>,
    retained: Counts,
    error: OnceCell<SciOxideError>,
    overrun: Cell<bool>,
    scratch: Cell<Vec<V>>,
    pub(super) tails: Tails<V>,
}

/// Only the column tails survive until consolidation.
pub(super) struct Tails<V: TapeValue> {
    pub(super) words: Chunks<u64>,
    pub(super) full: Chunks<V>,
    pub(super) scalars: Chunks<V::Scalar>,
    pub(super) calls: Chunks<Option<Call<V>>>,
}

impl<'a, V: TapeValue> Spill<'a, V> {
    pub(super) fn new(
        budget: Budget,
        adjoints: &'a mut AdjointWorkspace<V>,
        retained: Counts,
    ) -> Self {
        Self {
            budget: Cell::new(budget),
            adjoints: Cell::from_mut(adjoints),
            retained,
            error: OnceCell::new(),
            overrun: Cell::new(false),
            scratch: Cell::default(),
            tails: Tails {
                words: Chunks::new(),
                full: Chunks::new(),
                scalars: Chunks::new(),
                calls: Chunks::new(),
            },
        }
    }

    // No user code runs while the workspace is out of its cell. Commit the
    // release even if the subsequent allocation fails or is retried.
    #[cold]
    fn reclaim(&self, bytes: usize) -> Result<Budget, SciOxideError> {
        let mut workspace = self.adjoints.take();
        let before = workspace.reserved_bytes();
        workspace.release(self.retained);
        let freed = before - workspace.reserved_bytes();
        self.adjoints.set(workspace);
        let budget = self.budget.get().excluding(freed);
        self.budget.set(budget);
        budget.including(bytes)
    }

    fn project(&self, bytes: usize) -> Result<Budget, SciOxideError> {
        self.budget
            .get()
            .including(bytes)
            .or_else(|_| self.reclaim(bytes))
    }

    pub(super) fn overrun(&self) -> bool {
        self.overrun.get()
    }

    /// Reserve exactly, charging only growth beyond the capacity already counted.
    pub(super) fn reserve<T>(
        &self,
        buffer: &mut Vec<T>,
        len: usize,
        quantity: Quantity,
    ) -> Result<(), SciOxideError> {
        if self.overrun() {
            return self.check();
        }
        let old = buffer.capacity();
        if len <= old {
            return Ok(());
        }
        let requested = core::alloc::Layout::array::<T>(len)
            .map_err(|_| SciOxideError::size_overflow(quantity!("tape_bytes")))?;
        let projected = self.project(requested.size() - old * size_of::<T>())?;
        super::tape::reserve(buffer, len, quantity)?;
        if buffer.capacity() == len {
            self.budget.set(projected);
            return Ok(());
        }
        // An allocator may grant extra capacity. Never let an exact-size
        // retry succeed against an allocation that was not admitted.
        if let Ok(budget) = self.project((buffer.capacity() - old) * size_of::<T>()) {
            self.budget.set(budget);
            return Ok(());
        }
        buffer.shrink_to(len);
        let budget = self
            .project((buffer.capacity() - old) * size_of::<T>())
            .inspect_err(|error| {
                self.overrun.set(true);
                let _ = self.error.set(error.clone());
            })?;
        self.budget.set(budget);
        Ok(())
    }

    /// Ordinary arithmetic cannot return a storage error. Remember the first
    /// failure and stop growing tails, but let the callback finish normally.
    #[inline(always)]
    pub(super) fn push<T>(&self, column: &Chunks<T>, value: T) {
        let mut chunk = column.current.take();
        if chunk.len() < chunk.capacity() {
            chunk.push(value);
            column.current.set(chunk);
        } else if self.error.get().is_none() {
            self.advance(column, chunk, value);
        }
    }

    #[cold]
    fn advance<T>(&self, column: &Chunks<T>, mut chunk: Vec<T>, value: T) {
        if let Err(error) = column.advance(self, &mut chunk) {
            let _ = self.error.set(error);
        } else {
            chunk.push(value);
            column.current.set(chunk);
        }
    }

    fn check(&self) -> Result<(), SciOxideError> {
        self.error.get().map_or(Ok(()), |error| Err(error.clone()))
    }

    pub(super) fn with_scratch<R>(
        &self,
        len: usize,
        f: impl FnOnce(&mut [V]) -> Result<R, SciOxideError>,
    ) -> Result<R, SciOxideError> {
        let mut scratch = self.scratch.take();
        let result = self
            .reserve(&mut scratch, len, quantity!("tape_scratch"))
            .and_then(|()| {
                scratch.resize(len, V::zero());
                f(&mut scratch)
            });
        self.scratch.set(scratch);
        result
    }

    /// Release evaluation scratch before saving the outputs.
    pub(super) fn finish(&self) -> Result<(), SciOxideError> {
        self.check()?;
        let bytes = self.scratch.take().capacity() * size_of::<V>();
        self.budget.set(self.budget.get().excluding(bytes));
        Ok(())
    }
}

impl<V: TapeValue> Tails<V> {
    pub(super) fn bytes(&mut self) -> usize {
        self.words.bytes() + self.full.bytes() + self.scalars.bytes() + self.calls.bytes()
    }

    pub(super) fn join(self, recording: &mut Recording<V>) {
        self.words.join(&mut recording.words);
        self.full.join(&mut recording.full);
        self.scalars.join(&mut recording.scalars);
        self.calls.join(&mut recording.calls);
    }
}

pub(super) struct Chunks<T> {
    current: Cell<Vec<T>>,
    previous: Cell<Vec<Vec<T>>>,
}

impl<T> Chunks<T> {
    fn new() -> Self {
        Self {
            current: Cell::default(),
            previous: Cell::default(),
        }
    }

    #[cold]
    fn advance<V: TapeValue>(
        &self,
        spill: &Spill<'_, V>,
        current: &mut Vec<T>,
    ) -> Result<(), SciOxideError> {
        let quantity = quantity!("tape_chunks");
        // With a byte limit, start with one cache line. Otherwise eight lines
        // cover short recordings without allocating a list of previous chunks.
        let next = if current.is_empty() {
            let bytes = if spill.budget.get().remaining().is_some() {
                64
            } else {
                512
            };
            (bytes / size_of::<T>()).max(1)
        } else {
            let mut previous = self.previous.take();
            let len = previous.len() + 1;
            spill.reserve(&mut previous, len, quantity)?;
            let next = current.len() * 2;
            previous.push(core::mem::take(current));
            self.previous.set(previous);
            next
        };
        spill.reserve(current, next, quantity)
    }

    fn bytes(&mut self) -> usize {
        let previous = self.previous.get_mut();
        previous.capacity() * size_of::<Vec<T>>()
            + (previous.iter().map(Vec::capacity).sum::<usize>()
                + self.current.get_mut().capacity())
                * size_of::<T>()
    }

    fn join(self, column: &mut Vec<T>) {
        for mut chunk in self.previous.into_inner() {
            column.append(&mut chunk);
        }
        column.append(&mut self.current.into_inner());
    }
}
