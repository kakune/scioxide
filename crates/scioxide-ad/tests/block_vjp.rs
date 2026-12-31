//! Block products compared with independent single-row pullbacks.
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use scioxide_ad::{
    AdjointWorkspace, CheckpointSchedule, Dual, ExternalRule, JacobianMode, Jet, Lanes, LoopBody,
    MultiDual, NonFinitePolicy, Real, Tape, TapeOptions, TapeValue, Var, checkpointed_loop, dot,
    solve_into,
};
use scioxide_core::{
    AlgebraicScalar, CancellationToken, ExecutionContext, NonFiniteOrigin, SciOxideError,
    SciOxideErrorView,
};

fn cx() -> ExecutionContext<'static> {
    ExecutionContext::sequential()
}

struct Identity;

impl<V: TapeValue> ExternalRule<V> for Identity {
    fn evaluate(&self, x: &[V], y: &mut [V]) -> Result<(), SciOxideError> {
        y.copy_from_slice(x);
        Ok(())
    }

    fn pullback(&self, _: &[V], _: &[V], w: &[V], g: &mut [V]) -> Result<(), SciOxideError> {
        for (target, &value) in g.iter_mut().zip(w) {
            *target += value;
        }
        Ok(())
    }
}

fn compare<V: TapeValue, B: Eq + std::fmt::Debug>(point: [V; 3], bits: impl Fn(V) -> B) {
    let mut tape = Tape::new(TapeOptions::new().with_jacobian_mode(JacobianMode::Reverse));
    let body = Arc::new(Growth::default());
    let schedule = CheckpointSchedule::binomial(3, 1).unwrap();
    let rule: Arc<dyn ExternalRule<V>> = Arc::new(Identity);
    let mut linear = tape
        .linearize(
            |x, y| {
                let a = x[0] * x[0] - x[1];
                let b = x[1].sin() + x[2] * (V::Scalar::ONE + V::Scalar::ONE);
                let z = dot(&[a, b, a], &[b, a, -x[2]])?;
                let c = Var::combine(
                    &[a, x[0], b, a],
                    z.value(),
                    &[point[2], -point[0], point[1], V::one()],
                )?;
                let d = Var::gather(&[c, a], x[2], |v| usize::from(v < V::Scalar::ZERO))?;
                let mut pair = [Var::zero(); 2];
                Var::external(&rule, &[z, d], &mut pair)?;
                // A positive definite matrix in every lane. Each right-hand
                // side follows the same substitution order in a packed solve.
                let two = Var::one() + Var::one();
                let matrix = [two + x[0] * x[0], x[0], x[0], two];
                let mut state = [Var::zero(); 2];
                solve_into(&matrix, 2, &pair, 1, &mut state)?;
                y.push(state[0]);
                checkpointed_loop(&body, 3, &mut state, &x[..2], &schedule)?;
                y.extend(state);
                // Duplicate output slots must accumulate seeds in output order.
                y.extend([a, b, z, c, d, pair[0] - pair[1], a, Var::one(), x[2]]);
                Ok(())
            },
            &point,
            cx(),
        )
        .unwrap();
    let mut work = AdjointWorkspace::new();
    let (n, m) = (linear.inputs(), linear.outputs());
    let choices = [V::zero(), point[0], -point[1], point[2], V::one()];
    let mut jacobian = vec![V::zero(); m * n];
    linear.jacobian_into(&mut jacobian, cx()).unwrap();
    for count in (0..=40).chain([1, 17, 3, 0]) {
        let seeds: Vec<_> = (0..count * m)
            .map(|i| {
                if count == m {
                    if i / m == i % m { V::one() } else { V::zero() }
                } else if (i / m) % 4 == 1 {
                    V::zero()
                } else {
                    choices[i % choices.len()]
                }
            })
            .collect();
        let mut expected = vec![V::zero(); count * n];
        for (seed, row) in seeds.chunks_exact(m).zip(expected.chunks_exact_mut(n)) {
            linear.vjp_into(seed, row, cx()).unwrap();
        }
        let check = |result: &[V]| {
            for (&actual, &want) in result.iter().zip(&expected) {
                assert_eq!(bits(actual), bits(want), "count={count}");
            }
        };
        if count == m {
            check(&jacobian);
        }
        let mut out = vec![V::one(); count * n];
        linear
            .vjp_block_into(count, &seeds, &mut out, cx())
            .unwrap();
        check(&out);
        out.fill(V::one());
        linear
            .vjp_block_with(count, &seeds, &mut out, &mut work, cx())
            .unwrap();
        check(&out);
        if count == 37 {
            let width = AdjointWorkspace::<V>::ROWS;
            let bytes = work.reserved_bytes();
            out.fill(V::one());
            for (seeds, rows) in seeds.chunks(width * m).zip(out.chunks_mut(width * n)) {
                linear
                    .vjp_block_with(seeds.len() / m, seeds, rows, &mut work, cx())
                    .unwrap();
            }
            check(&out);
            assert_eq!(work.reserved_bytes(), bytes);
        }
    }
}

#[test]
fn all_statement_shapes_match_scalar_sweeps_bit_for_bit() {
    compare([0.3, 2.0, -0.75], f32::to_bits);
    compare([0.3, 2.0, -0.75], f64::to_bits);
    compare([0.3, 2.0, -0.75].map(Dual::variable), |x: Dual<f64>| {
        [x.value(), x.derivative()].map(f64::to_bits)
    });
    let point = [
        Lanes::from_array([0.3, 0.2, 0.0, -0.9]),
        Lanes::from_array([2.0, -1.5, 0.5, 1.0]),
        Lanes::from_array([-0.75, 0.0, -1.0, 0.5]),
    ];
    let lane_bits = |x: Lanes<f64, 4>| x.to_array().map(f64::to_bits);
    compare(point, lane_bits);
    compare(point.map(Dual::variable), |x| {
        [x.value(), x.derivative()].map(lane_bits)
    });
}

#[test]
fn zero_primal_and_nonzero_derivatives_are_active() {
    fn check<V: TapeValue + PartialEq>(value: V) {
        let mut tape = Tape::default();
        let rule: Arc<dyn ExternalRule<V>> = Arc::new(Identity);
        let linear = tape
            .linearize(
                |x, y| {
                    y.push(Var::zero());
                    Var::external(&rule, x, y)
                },
                &[V::one()],
                cx(),
            )
            .unwrap();
        let mut out = [V::one(); 3];
        let seeds = [V::zero(), value, V::zero()];
        linear
            .vjp_block_with(3, &seeds, &mut out, &mut AdjointWorkspace::new(), cx())
            .unwrap();
        assert_eq!(out, seeds);
    }
    check(Dual::new(0.0_f64, 1.0));
    check(Dual::new(
        Lanes::splat(0.0_f64),
        Lanes::from_array([0.0, 1.0, 0.0, 0.0]),
    ));
    check(MultiDual::new(0.0_f64, [0.0, 1.0]));
    check(Jet::new([0.0_f64, 0.0, 1.0]));
    check(Dual::new(Dual::new(0.0_f64, 0.0), Dual::new(0.0, 1.0)));
}

#[test]
fn solve_packs_all_active_right_hand_sides_in_their_original_order() {
    let mut tape = Tape::<f64>::default();
    let mut linear = tape
        .linearize(
            |x, y| {
                y.resize(6, Var::zero());
                solve_into(&x[..4], 2, &x[4..], 3, y)
            },
            &[1.0, 2.0, 3.0, 1.0, 1.0, 4.0, 7.0, 2.0, 3.0, 6.0],
            cx(),
        )
        .unwrap();
    let seeds: Vec<_> = (0..19 * 6)
        .map(|i| {
            if i / 6 % 3 == 0 {
                0.0
            } else {
                (i as f64 - 20.0) / 11.0
            }
        })
        .collect();
    let mut out = [1.0; 190];
    linear.vjp_block_into(19, &seeds, &mut out, cx()).unwrap();
    for (seed, row) in seeds.chunks_exact(6).zip(out.chunks_exact(10)) {
        let mut expected = [0.0; 10];
        linear.vjp_into(seed, &mut expected, cx()).unwrap();
        for (&actual, want) in row.iter().zip(expected) {
            // Two substitutions and an inner product of length three for a well-conditioned system.
            assert!((actual - want).abs() <= 32.0 * f64::EPSILON * want.abs().max(1.0));
        }
    }
    let mut shared = [1.0; 190];
    linear
        .vjp_block_with(19, &seeds, &mut shared, &mut AdjointWorkspace::new(), cx())
        .unwrap();
    assert_eq!(out, shared);
}

#[derive(Default)]
struct Traced {
    blocks: Mutex<Vec<Vec<f64>>>,
    stop: CancellationToken,
}

impl ExternalRule<f64> for Traced {
    fn evaluate(&self, x: &[f64], y: &mut [f64]) -> Result<(), SciOxideError> {
        y.copy_from_slice(x);
        Ok(())
    }

    fn pushforward(
        &self,
        _: &[f64],
        _: &[f64],
        direction: &[f64],
        out: &mut [f64],
    ) -> Result<(), SciOxideError> {
        out.copy_from_slice(direction);
        Ok(())
    }

    fn pullback(
        &self,
        _: &[f64],
        _: &[f64],
        w: &[f64],
        g: &mut [f64],
    ) -> Result<(), SciOxideError> {
        assert!(w.iter().any(|&v| v != 0.0));
        if w[0] == -77.0 {
            return Err(SciOxideError::resource_limit(
                scioxide_core::quantity!("tape_bytes"),
                2,
                1,
            ));
        }
        if w[0] == -99.0 {
            return Err(SciOxideError::external("rejected row"));
        }
        if w[0] == -88.0 {
            self.stop.cancel();
        }
        for (target, &value) in g.iter_mut().zip(w) {
            *target += value;
        }
        Ok(())
    }

    fn pullback_block(
        &self,
        count: usize,
        x: &[f64],
        y: &[f64],
        w: &[f64],
        g: &mut [f64],
    ) -> Result<(), SciOxideError> {
        assert_eq!((w.len(), g.len()), (count * y.len(), count * x.len()));
        self.blocks.lock().unwrap().push(w.to_vec());
        w.chunks_exact(y.len())
            .zip(g.chunks_exact_mut(x.len()))
            .try_for_each(|(seed, grad)| self.pullback(x, y, seed, grad))
    }
}

fn identity<'a>(
    tape: &'a mut Tape<f64>,
    trace: &Arc<Traced>,
) -> scioxide_ad::Linearization<'a, f64> {
    let rule = Arc::clone(trace) as Arc<dyn ExternalRule<f64>>;
    tape.linearize(
        |x, y| {
            y.resize(2, Var::zero());
            Var::external(&rule, x, y)
        },
        &[0.2, 0.4],
        cx(),
    )
    .unwrap()
}

#[test]
fn auto_compares_block_sweeps_with_input_columns_and_breaks_ties_forward() {
    for (outputs, limit, reverse) in [
        (1, Some(1 << 20), true),
        (2, Some(1 << 20), false),
        (2, None, true),
        (8, None, true),
        (9, None, false),
    ] {
        let trace = Arc::new(Traced::default());
        let rule = Arc::clone(&trace) as Arc<dyn ExternalRule<f64>>;
        let mut tape = Tape::new(TapeOptions::new().with_byte_limit(limit));
        let mut linear = tape
            .linearize(
                |x, y| {
                    let mut pair = [Var::zero(); 2];
                    Var::external(&rule, x, &mut pair)?;
                    y.extend(pair.into_iter().cycle().take(outputs));
                    Ok(())
                },
                &[0.2, 0.4],
                cx(),
            )
            .unwrap();
        let mut jacobian = vec![0.0; 2 * outputs];
        linear.jacobian_into(&mut jacobian, cx()).unwrap();
        assert_eq!(trace.blocks.lock().unwrap().len(), usize::from(reverse));
        for (index, row) in jacobian.chunks_exact(2).enumerate() {
            assert_eq!(
                row,
                if index % 2 == 0 {
                    [1.0, 0.0]
                } else {
                    [0.0, 1.0]
                }
            );
        }
    }
}

#[test]
fn rules_receive_only_active_rows_in_order_and_jacobians_share_sweeps() {
    let trace = Arc::new(Traced::default());
    let mut tape = Tape::new(TapeOptions::new().with_jacobian_mode(JacobianMode::Reverse));
    let mut linear = identity(&mut tape, &trace);
    let seeds = [0.0, -0.0, 2.0, 3.0, 0.0, 0.0, 0.0, -4.0, 5.0, 0.0];
    let mut result = [7.0; 10];
    linear.vjp_block_into(5, &seeds, &mut result, cx()).unwrap();
    assert_eq!(result, seeds);
    linear.vjp_block_into(0, &[], &mut [], cx()).unwrap();
    linear
        .vjp_block_into(5, &[0.0; 10], &mut result, cx())
        .unwrap();
    assert_eq!(result, [0.0; 10]);
    let mut jac = [0.0; 4];
    linear.jacobian_into(&mut jac, cx()).unwrap();
    assert_eq!(jac, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        *trace.blocks.lock().unwrap(),
        [vec![2.0, 3.0, 0.0, -4.0, 5.0, 0.0], jac.to_vec()]
    );
}

#[test]
fn splitting_at_the_workspace_width_preserves_sweep_count() {
    assert_eq!(AdjointWorkspace::<f64>::ROWS, 8);
    assert_eq!(AdjointWorkspace::<Lanes<f64, 4>>::ROWS, 4);
    assert_eq!(AdjointWorkspace::<Dual<Lanes<f64, 4>>>::ROWS, 2);
    assert_eq!(AdjointWorkspace::<Dual<Lanes<f64, 16>>>::ROWS, 1);
    let trace = Arc::new(Traced::default());
    let mut tape = Tape::default();
    let linear = identity(&mut tape, &trace);
    let mut work = AdjointWorkspace::new();
    assert_eq!(work.reserved_bytes(), 0);
    let seeds = core::array::from_fn::<_, 74, _>(|i| i as f64 + 1.0);
    let mut out = [0.0; 74];
    for width in [37, AdjointWorkspace::<f64>::ROWS] {
        trace.blocks.lock().unwrap().clear();
        out.fill(0.0);
        for (block, result) in seeds.chunks(2 * width).zip(out.chunks_mut(2 * width)) {
            linear
                .vjp_block_with(block.len() / 2, block, result, &mut work, cx())
                .unwrap();
        }
        assert_eq!(out, seeds);
        assert_eq!(trace.blocks.lock().unwrap().len(), 5);
        assert!(work.reserved_bytes() >= width * 2 * size_of::<f64>());
    }
}

#[test]
fn default_block_rule_accumulates_and_stops_at_the_first_error() {
    struct Checked;
    impl ExternalRule<f64> for Checked {
        fn evaluate(&self, x: &[f64], y: &mut [f64]) -> Result<(), SciOxideError> {
            Identity.evaluate(x, y)
        }
        fn pullback(
            &self,
            _: &[f64],
            _: &[f64],
            w: &[f64],
            g: &mut [f64],
        ) -> Result<(), SciOxideError> {
            if w[0] < 0.0 {
                return Err(SciOxideError::external("first error"));
            }
            g[0] += w[0];
            Ok(())
        }
    }
    let mut g = [1.0, 2.0, 3.0];
    let err = Checked
        .pullback_block(3, &[0.0], &[0.0], &[2.0, -1.0, 4.0], &mut g)
        .unwrap_err();
    assert_eq!(err, SciOxideError::external("first error"));
    assert_eq!(g, [3.0, 2.0, 3.0]);
    assert!(matches!(
        Checked
            .pullback_block(2, &[0.0], &[0.0], &[], &mut g)
            .unwrap_err()
            .view(),
        SciOxideErrorView::DimensionMismatch {
            expected: [2],
            actual: [0]
        }
    ));
}

#[test]
fn late_failure_and_cancellation_leave_outputs_and_reusable_buffers_intact() {
    let trace = Arc::new(Traced::default());
    let mut tape = Tape::default();
    let mut linear = identity(&mut tape, &trace);
    let mut work = AdjointWorkspace::new();
    for shared in [false, true] {
        let mut apply = |w: &[f64], out: &mut [f64]| {
            let context = cx().with_cancellation(&trace.stop);
            if shared {
                linear.vjp_block_with(17, w, out, &mut work, context)
            } else {
                linear.vjp_block_into(17, w, out, context)
            }
        };
        for marker in [-99.0, -88.0, -77.0] {
            trace.blocks.lock().unwrap().clear();
            let mut out = [77.0; 34];
            let mut seeds = [1.0; 34];
            seeds[32] = marker;
            let error = apply(&seeds, &mut out).unwrap_err();
            if marker == -77.0 {
                assert_eq!(
                    error,
                    SciOxideError::resource_limit(scioxide_core::quantity!("tape_bytes"), 2, 1)
                );
                // The rule's own resource error must never trigger a retry.
                assert_eq!(trace.blocks.lock().unwrap().len(), 3);
            } else if marker == -99.0 {
                assert_eq!(error, SciOxideError::external("rejected row"));
            } else {
                assert!(matches!(
                    error.view(),
                    SciOxideErrorView::ExecutionStopped { .. }
                ));
                trace.stop.reset();
            }
            assert!(trace.blocks.lock().unwrap().len() > 1);
            assert_eq!(out, [77.0; 34]);
            seeds[32] = 6.0;
            apply(&seeds, &mut out).unwrap();
            assert_eq!(out, seeds);
        }
    }
}

#[test]
fn shapes_overflow_empty_dimensions_and_early_stop() {
    let trace = Arc::new(Traced::default());
    let mut tape = Tape::default();
    let mut linear = identity(&mut tape, &trace);
    let mut work = AdjointWorkspace::new();
    let mut out = [9.0; 4];
    let error = linear
        .vjp_block_with(usize::MAX, &[], &mut out, &mut work, cx())
        .unwrap_err();
    assert!(
        matches!(error.view(), SciOxideErrorView::SizeOverflow { context } if context.as_str() == "cotangents")
    );
    for (count, seeds, len) in [(0, 1, 0), (0, 0, 1), (2, 3, 4), (2, 4, 3)] {
        let error = linear
            .vjp_block_into(count, &[0.0; 4][..seeds], &mut out[..len], cx())
            .unwrap_err();
        assert!(matches!(
            error.view(),
            SciOxideErrorView::DimensionMismatch { .. }
        ));
    }
    trace.stop.cancel();
    let stopped = cx().with_cancellation(&trace.stop);
    let error = linear
        .vjp_block_into(2, &[1.0; 4], &mut out, stopped)
        .unwrap_err();
    assert!(matches!(
        error.view(),
        SciOxideErrorView::ExecutionStopped { .. }
    ));
    assert_eq!(out, [9.0; 4]);
    assert!(trace.blocks.lock().unwrap().is_empty());

    let mut linear = tape.linearize(|_, _| Ok(()), &[0.0, 1.0], cx()).unwrap();
    let error = linear
        .vjp_block_into(usize::MAX, &[], &mut [], cx())
        .unwrap_err();
    assert!(
        matches!(error.view(), SciOxideErrorView::SizeOverflow { context } if context.as_str() == "adjoints")
    );
    linear.vjp_block_into(2, &[], &mut out, cx()).unwrap();
    assert_eq!(out, [0.0; 4]);
    let linear = tape
        .linearize(
            |_, y| {
                y.push(Var::one());
                Ok(())
            },
            &[],
            cx(),
        )
        .unwrap();
    linear
        .vjp_block_with(3, &[1.0; 3], &mut [], &mut work, cx())
        .unwrap();
}

#[test]
fn absolute_zero_protects_individual_rows_and_strict_errors_are_atomic() {
    for policy in [NonFinitePolicy::Propagate, NonFinitePolicy::Error] {
        let mut tape = Tape::<f64>::new(TapeOptions::new().with_non_finite_policy(policy));
        let mut linear = tape
            .linearize(
                |x, y| {
                    y.extend([x[0].sqrt(), x[1] * x[1]]);
                    Ok(())
                },
                &[0.0, 2.0],
                cx(),
            )
            .unwrap();
        let mut out = [17.0; 20];
        let mut seeds = [0.0; 20];
        seeds[1] = 3.0;
        seeds[18] = 1.0;
        let result = linear.vjp_block_into(10, &seeds, &mut out, cx());
        if policy == NonFinitePolicy::Error {
            assert!(matches!(
                result.unwrap_err().view(),
                SciOxideErrorView::NonFinite {
                    origin: NonFiniteOrigin::Output,
                    ..
                }
            ));
            assert_eq!(out, [17.0; 20]);
        } else {
            result.unwrap();
            assert_eq!(out[18], f64::INFINITY);
        }
        seeds[18] = -0.0;
        linear.vjp_block_into(10, &seeds, &mut out, cx()).unwrap();
        assert_eq!(out[1], 12.0);
        out[1] = 0.0;
        assert_eq!(out.map(f64::to_bits), [0; 20]);
    }
}

#[test]
fn limits_include_call_scratch_and_the_whole_result_even_at_width_one() {
    let trace = Arc::new(Traced::default());
    let mut plain = Tape::default();
    identity(&mut plain, &trace);
    let base = plain.reserved_bytes();
    let requirement = plain.requirements();
    let extra_row = (requirement.words() + requirement.scratch()) * size_of::<f64>();
    let seeds = [1.0; 18];
    let min = base + size_of_val(&seeds);
    for (width, limit) in [(1, min), (2, min + extra_row), (4, min + 3 * extra_row)] {
        let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
        for _ in 0..2 {
            let mut out = [0.0; 18];
            trace.blocks.lock().unwrap().clear();
            identity(&mut tape, &trace)
                .vjp_block_into(9, &seeds, &mut out, cx())
                .unwrap();
            assert_eq!(trace.blocks.lock().unwrap().len(), 9_usize.div_ceil(width));
            assert_eq!(out, seeds);
            assert_eq!(tape.reserved_bytes(), limit);
            assert_eq!(tape.report().reserved_bytes(), limit);
        }
    }
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(min - 1)));
    let mut out = [9.0; 18];
    let mut linear = identity(&mut tape, &trace);
    let error = linear
        .vjp_block_into(9, &seeds, &mut out, cx())
        .unwrap_err();
    assert!(
        matches!(error.view(), SciOxideErrorView::ResourceLimit {resource, required, limit}
        if resource.as_str() == "tape_bytes" && required == min && limit == min - 1)
    );
    assert_eq!(out, [9.0; 18]);
    linear
        .vjp_block_with(9, &seeds, &mut out, &mut AdjointWorkspace::new(), cx())
        .unwrap();
    assert_eq!(out, seeds);
    assert_eq!(tape.reserved_bytes(), base);
}

#[derive(Default)]
struct Growth {
    advances: AtomicUsize,
    recordings: AtomicUsize,
}

impl<S: scioxide_core::RealScalar> LoopBody<S> for Growth {
    fn step<R: Real<S>>(&self, _: usize, state: &mut [R], p: &[R]) -> Result<(), SciOxideError> {
        let counter = if R::LEVEL == 0 {
            &self.advances
        } else {
            &self.recordings
        };
        counter.fetch_add(1, Ordering::Relaxed);
        state[0] *= p[0];
        state[1] += state[0] * p[1];
        Ok(())
    }
}

fn growth<'a>(
    tape: &'a mut Tape<f64>,
    body: &Arc<Growth>,
    schedule: &CheckpointSchedule,
) -> scioxide_ad::Linearization<'a, f64> {
    tape.linearize(
        |x, y| {
            y.extend_from_slice(&x[..2]);
            checkpointed_loop(body, schedule.steps(), y, &x[2..], schedule)
        },
        &[1.0, 0.1, 1.02, -0.3],
        cx(),
    )
    .unwrap()
}

#[test]
fn checkpoint_replay_is_shared_per_nonempty_block() {
    for schedule in [
        CheckpointSchedule::binomial(12, 2).unwrap(),
        CheckpointSchedule::explicit(12, &[0, 4, 8]).unwrap(),
        CheckpointSchedule::binomial(0, 0).unwrap(),
    ] {
        let body = Arc::new(Growth::default());
        for limit in [None, Some(1 << 30)] {
            let mut tape = Tape::new(TapeOptions::new().with_byte_limit(limit));
            let mut linear = growth(&mut tape, &body, &schedule);
            let mut seeds = [0.0; 38];
            seeds[..4].copy_from_slice(&[1.0, 2.0, -1.0, 0.0]);
            seeds[33] = 3.0;
            seeds[37] = -2.0;
            let mut expected = [0.0; 76];
            for (seed, row) in seeds.chunks_exact(2).zip(expected.chunks_exact_mut(4)) {
                linear.vjp_into(seed, row, cx()).unwrap();
            }
            let mut workspace = AdjointWorkspace::new();
            let advances = schedule.forward_steps()
                + schedule
                    .boundaries()
                    .and_then(|b| b.last())
                    .copied()
                    .unwrap_or(0);
            for shared in [false, true] {
                for cold in [true, false] {
                    body.recordings.store(0, Ordering::Relaxed);
                    body.advances.store(0, Ordering::Relaxed);
                    let mut out = [7.0; 76];
                    if shared {
                        linear
                            .vjp_block_with(19, &seeds, &mut out, &mut workspace, cx())
                            .unwrap();
                    } else {
                        linear.vjp_block_into(19, &seeds, &mut out, cx()).unwrap();
                    }
                    assert_eq!(out, expected);
                    // The middle eight rows are all zero. The first step sizes the
                    // empty inner tape once, independently of the number of rows.
                    assert_eq!(body.advances.load(Ordering::Relaxed), 2 * advances);
                    let extra = usize::from(cold && schedule.steps() != 0);
                    assert_eq!(
                        body.recordings.load(Ordering::Relaxed),
                        2 * schedule.steps() + extra
                    );
                }
            }
        }
    }
}

#[test]
fn separate_workspaces_share_the_same_loop_recording_across_threads() {
    let body = Arc::new(Growth::default());
    let schedule = CheckpointSchedule::binomial(30, 3).unwrap();
    let mut reference = Tape::default();
    growth(&mut reference, &body, &schedule);
    let limit = reference.reserved_bytes();
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
    let linear = growth(&mut tape, &body, &schedule);
    std::thread::scope(|scope| {
        for k in 1..=4 {
            let linear = &linear;
            scope.spawn(move || {
                let mut work = AdjointWorkspace::new();
                let seed = k as f64;
                for count in [9, 17, 2, 7] {
                    let mut out = vec![0.0; count * 4];
                    linear
                        .vjp_block_with(
                            count,
                            &[seed, 0.0].repeat(count),
                            &mut out,
                            &mut work,
                            cx(),
                        )
                        .unwrap();
                    for row in out.chunks_exact(4) {
                        // Roundoff from 30 products and the sum of 30 partials.
                        assert!((row[0] - seed * 1.02_f64.powi(30)).abs() < 1e-13);
                        assert!((row[2] - seed * 30.0 * 1.02_f64.powi(29)).abs() < 1e-11);
                        assert_eq!([row[1], row[3]], [0.0, 0.0]);
                    }
                }
            });
        }
    });
    assert_eq!(tape.reserved_bytes(), limit);
}

#[test]
fn bounded_replay_keeps_room_for_one_step_and_reuses_it() {
    let body = Arc::new(Growth::default());
    let schedule = CheckpointSchedule::binomial(12, 2).unwrap();
    let mut plain = Tape::default();
    let mut row = [0.0; 4];
    growth(&mut plain, &body, &schedule)
        .vjp_block_into(1, &[1.0, 0.0], &mut row, cx())
        .unwrap();
    // Extra staging for seven more rows, with no room to widen the sweep.
    let limit = plain.reserved_bytes() + 7 * size_of_val(&row);
    let seeds = [1.0, 0.0].repeat(8);
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
    for _ in 0..2 {
        let mut out = [0.0; 32];
        growth(&mut tape, &body, &schedule)
            .vjp_block_into(8, &seeds, &mut out, cx())
            .unwrap();
        assert!(out.chunks_exact(4).all(|result| result == row));
        assert_eq!(tape.reserved_bytes(), limit);
    }
    let mut smaller = Tape::new(TapeOptions::new().with_byte_limit(Some(limit - 1)));
    let mut out = [77.0; 32];
    let error = growth(&mut smaller, &body, &schedule)
        .vjp_block_into(8, &seeds, &mut out, cx())
        .unwrap_err();
    assert!(matches!(
        error.view(),
        SciOxideErrorView::ResourceLimit { .. }
    ));
    assert_eq!(out, [77.0; 32]);
    assert!(smaller.reserved_bytes() < limit);
}
