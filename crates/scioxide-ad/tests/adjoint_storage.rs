//! Retained adjoint storage saves time and never decides whether a call succeeds.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use scioxide_ad::{
    CheckpointSchedule, JacobianMode, Linearization, LoopBody, Real, Tape, TapeOptions,
    checkpointed_loop,
};
use scioxide_core::{Capacity, ExecutionContext, SciOxideError, SciOxideErrorView};

fn cx() -> ExecutionContext<'static> {
    ExecutionContext::sequential()
}

/// Records eight multiples of a chain of `steps` products and sums.
fn chain(tape: &mut Tape<f64>, steps: usize) -> Result<Linearization<'_, f64>, SciOxideError> {
    tape.linearize(
        |x, y| {
            let last = (0..steps).fold(x[0], |s, _| s * x[1] + x[0]);
            y.extend((1..=8).map(|k| last * f64::from(k)));
            Ok(())
        },
        &[0.5, 0.9],
        cx(),
    )
}

#[test]
fn a_block_product_leaves_room_for_later_recordings() {
    for steps in [16, 64, 256] {
        let mut larger = Tape::default();
        chain(&mut larger, 2 * steps).unwrap();
        let mut jacobian = [0.0; 16];
        let limit = larger.reserved_bytes() + size_of_val(&jacobian);
        let options = TapeOptions::new().with_jacobian_mode(JacobianMode::Reverse);
        let mut tape = Tape::new(options.with_byte_limit(Some(limit)));
        let mut linear = chain(&mut tape, steps).unwrap();
        linear.jacobian_into(&mut jacobian, cx()).unwrap();
        let required = larger.requirements();
        let before = tape.reserved_bytes();
        assert_eq!(tape.check(&required).unwrap(), Capacity::NeedsGrowth);
        assert_eq!(tape.reserved_bytes(), before);
        tape.try_reserve(&required).unwrap();
        assert_eq!(tape.check(&required).unwrap(), Capacity::Sufficient);
        chain(&mut tape, 2 * steps).unwrap();
        assert!(!tape.report().recorded_twice());
        assert!(tape.reserved_bytes() <= limit);
    }
}

#[test]
fn releasing_storage_keeps_one_sweep_of_every_earlier_recording() {
    let mut plain = Tape::default();
    let mut expected = [0.0; 2];
    let seed = [1.0; 8];
    let mut linear = chain(&mut plain, 500).unwrap();
    linear.vjp_into(&seed, &mut expected, cx()).unwrap();
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(plain.reserved_bytes())));
    chain(&mut tape, 500).unwrap();
    // The staged rows alone exceed the limit, so the tape releases what it can.
    let (rows, mut out) = (4096, vec![0.0; 2 * 4096]);
    let product =
        chain(&mut tape, 5)
            .unwrap()
            .vjp_block_into(rows, &vec![1.0; 8 * rows], &mut out, cx());
    assert!(matches!(product.unwrap_err().view(),
        SciOxideErrorView::ResourceLimit {resource, required, limit}
        if resource.as_str() == "tape_bytes" && required > limit && limit == plain.reserved_bytes()
    ));
    assert_eq!(out, vec![0.0; rows * 2]);
    // The columns still fit the first recording, which therefore grows nothing.
    let mut gradient = [0.0; 2];
    let mut linear = chain(&mut tape, 500).unwrap();
    linear.vjp_into(&seed, &mut gradient, cx()).unwrap();
    assert_eq!(gradient, expected);
}

#[test]
fn a_wider_sweep_can_give_way_to_more_staged_rows() {
    let mut plain = Tape::default();
    let mut expected = [0.0; 2];
    chain(&mut plain, 250)
        .unwrap()
        .vjp_into(&[1.0; 8], &mut expected, cx())
        .unwrap();
    let row = plain.requirements().words() * size_of::<f64>();
    let limit = plain.reserved_bytes() + 7 * row + 8 * size_of_val(&expected);
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
    let mut linear = chain(&mut tape, 250).unwrap();
    for count in [8, 64, 1, 8] {
        let mut out = vec![0.0; count * 2];
        linear
            .vjp_block_into(count, &vec![1.0; count * 8], &mut out, cx())
            .unwrap();
        assert!(out.chunks_exact(2).all(|actual| actual == expected));
    }
    assert!(tape.reserved_bytes() <= limit);
}

#[test]
fn a_short_tangent_sweep_preserves_the_extent_of_a_longer_one() {
    let mut tape = Tape::default();
    let mut expected = [0.0; 2];
    let mut linear = chain(&mut tape, 64).unwrap();
    linear.vjp_into(&[1.0; 8], &mut expected, cx()).unwrap();
    linear.jvp_into(&[1.0; 2], &mut [0.0; 8], cx()).unwrap();
    chain(&mut tape, 3)
        .unwrap()
        .jvp_into(&[2.0; 2], &mut [0.0; 8], cx())
        .unwrap();
    let mut out = [0.0; 16];
    chain(&mut tape, 64)
        .unwrap()
        .vjp_block_into(8, &[1.0; 64], &mut out, cx())
        .unwrap();
    assert!(out.chunks_exact(2).all(|row| row == expected));
}

#[test]
fn sparse_staging_can_reclaim_block_storage() {
    let mut plain = Tape::default();
    let mut expected = [0.0; 16];
    let linear = chain(&mut plain, 64).unwrap();
    let pattern = linear.jacobian_pattern().unwrap();
    let coloring = scioxide_sparse::derivative_coloring(pattern.view()).unwrap();
    let limit = plain.reserved_bytes() + (3 * plain.requirements().words() + 8) * size_of::<f64>();
    chain(&mut plain, 64)
        .unwrap()
        .sparse_jacobian_into(&coloring, &mut expected, cx())
        .unwrap();
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
    let mut linear = chain(&mut tape, 64).unwrap();
    linear
        .vjp_block_into(4, &[1.0; 32], &mut [0.0; 8], cx())
        .unwrap();
    let mut out = [0.0; 16];
    linear
        .sparse_jacobian_into(&coloring, &mut out, cx())
        .unwrap();
    assert_eq!(out, expected);
    assert!(tape.reserved_bytes() <= limit);
}

struct Coupled;

impl LoopBody for Coupled {
    fn step<R: Real>(&self, _: usize, state: &mut [R], p: &[R]) -> Result<(), SciOxideError> {
        let n = state.len();
        for i in 0..n {
            state[i] = state[i] * p[0] + state[(i + 1) % n] * 0.125;
        }
        Ok(())
    }
}

fn coupled(tape: &mut Tape<f64>) -> Linearization<'_, f64> {
    let schedule = CheckpointSchedule::binomial(4, 1).unwrap();
    let body = Arc::new(Coupled);
    tape.linearize(
        |x, y| {
            [4, 64].into_iter().try_for_each(|n| {
                let mut state = vec![x[1]; n];
                checkpointed_loop(&body, 4, &mut state, &x[..1], &schedule)?;
                y.push(state.iter().fold(x[0], |sum, &v| sum + v));
                Ok(())
            })
        },
        &[0.9, 1.1],
        cx(),
    )
    .unwrap()
}

#[test]
fn differently_sized_loops_fit_repeatedly_at_the_single_row_limit() {
    let mut plain = Tape::default();
    let mut expected = [0.0; 2];
    coupled(&mut plain)
        .vjp_block_into(1, &[1.0; 2], &mut expected, cx())
        .unwrap();
    let min = plain.reserved_bytes() + 7 * size_of_val(&expected);
    let req = plain.requirements();
    // Room for a second row of outer adjoints and two rows of the small
    // step's five inputs does not suffice for the larger step's 65 inputs.
    let extra = (req.words() + req.scratch() + 2 * 5) * size_of::<f64>();
    for limit in [min - 1, min, min + extra, min + 2 * extra] {
        let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
        let mut linear = coupled(&mut tape);
        for _ in 0..4 {
            let mut out = [17.0; 16];
            let result = linear.vjp_block_into(8, &[1.0; 16], &mut out, cx());
            if limit < min {
                assert!(
                    matches!(result.unwrap_err().view(), SciOxideErrorView::ResourceLimit {resource, required, limit} if resource.as_str() == "tape_bytes" && required > limit)
                );
                assert_eq!(out, [17.0; 16]);
            } else {
                result.unwrap();
                assert!(out.chunks_exact(2).all(|row| row == expected));
            }
        }
        assert!(tape.reserved_bytes() <= limit);
    }
}
