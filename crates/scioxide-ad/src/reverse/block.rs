//! Products of a read-only recording in reusable adjoint storage.

use scioxide_core::{SciOxideError, backend::checked_mul, quantity};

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
