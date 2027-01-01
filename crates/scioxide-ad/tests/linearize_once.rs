//! A recording may spill any column, but it must never replay the callback.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use scioxide_ad::{
    Buffers, CheckpointSchedule, Dual, ExternalRule, KinkPolicy, Lanes, Linearization, LoopBody,
    NonFinitePolicy, Real, Tape, TapeOptions, TapeRequirements, TapeValue, Var, checkpointed_loop,
    dot, solve_into,
};
use scioxide_core::{
    CancellationToken, Capacity, DomainReason, ExecutionContext, NonFiniteOrigin, SciOxideError,
    SciOxideErrorView,
};

fn cx() -> ExecutionContext<'static> {
    ExecutionContext::sequential()
}

#[test]
fn consuming_a_stream_returns_matching_metadata_and_reuses_both_buffers() {
    let mut tape = Tape::default();
    let mut calls = 0;
    let mut peak = 0;
    for (i, n) in [0, 1, 1, 2, 97, 5, 0, 97].into_iter().enumerate() {
        let stream = (1..=n).map(f64::from).collect::<Vec<_>>().into_iter();
        let ((count, total), mut linear) = tape
            .linearize_once(
                |x, buffers| {
                    calls += 1;
                    let (_, work) = buffers.resize(0, stream.len())?;
                    assert!(work.iter().all(|v| !v.is_active() && v.value() == 0.0));
                    let mut total = 0.0;
                    for (slot, sample) in work.iter_mut().zip(stream) {
                        *slot = x[0] * sample;
                        total += sample;
                    }
                    let count = work.len();
                    let (out, work) = buffers.resize(count, count)?;
                    assert!(out.iter().all(|v| !v.is_active() && v.value() == 0.0));
                    out.copy_from_slice(work);
                    buffers.push_output(x[0] * total)?;
                    Ok::<_, SciOxideError>((count, total))
                },
                &[2.0],
                cx(),
            )
            .unwrap();
        assert_eq!(calls, i + 1);
        assert_eq!(count, n as usize);
        assert_eq!(total, f64::from(n * (n + 1)) / 2.0);
        assert_eq!(linear.outputs(), count + 1);
        assert_eq!(linear.values()[count], 2.0 * total);
        let mut gradient = [0.0];
        linear
            .vjp_into(&vec![1.0; count + 1], &mut gradient, cx())
            .unwrap();
        assert_eq!(gradient, [2.0 * total]);
        assert!(!tape.report().recorded_twice());
        assert_eq!(tape.report().reserved_bytes(), tape.reserved_bytes());
        assert_eq!(
            tape.check(&tape.requirements()).unwrap(),
            Capacity::Sufficient
        );
        if i == 4 {
            peak = tape.reserved_bytes();
        } else if i > 4 {
            assert_eq!(tape.reserved_bytes(), peak);
        }
    }
}

#[test]
fn truncation_erases_entries_and_scratch_never_becomes_an_output() {
    let mut tape = Tape::<f64>::default();
    let (_, linear) = tape
        .linearize_once(
            |x, b| {
                let (out, work) = b.resize(3, 2)?;
                out.fill(x[0]);
                work.fill(-x[0]);
                b.resize(1, 1)?;
                let (out, work) = b.resize(2, 2)?;
                assert!(!out[1].is_active() && !work[1].is_active());
                assert_eq!((out[1].value(), work[1].value()), (0.0, 0.0));
                out[1] = work[0];
                b.push_output(Var::constant(8.0))
            },
            &[3.0],
            cx(),
        )
        .unwrap();
    assert_eq!(linear.values(), [3.0, -3.0, 8.0]);
    for point in [&[1.0][..], &[]] {
        let (_, mut empty) = tape
            .linearize_once(|_, b| b.resize(0, 9).map(drop), point, cx())
            .unwrap();
        assert!(empty.values().is_empty());
        let mut g = vec![1.0; point.len()];
        empty.vjp_into(&[], &mut g, cx()).unwrap();
        assert!(g.iter().all(|&v| v == 0.0));
        assert_eq!(tape.requirements().variables(), point.len());
    }
}

struct Square;

impl<V: TapeValue> ExternalRule<V> for Square {
    fn evaluate(&self, x: &[V], y: &mut [V]) -> Result<(), SciOxideError> {
        y[0] = x[0] * x[0];
        Ok(())
    }

    fn pullback(&self, x: &[V], _: &[V], w: &[V], g: &mut [V]) -> Result<(), SciOxideError> {
        g[0] += (x[0] + x[0]) * w[0];
        Ok(())
    }

    fn pushforward(&self, x: &[V], _: &[V], dx: &[V], dy: &mut [V]) -> Result<(), SciOxideError> {
        dy[0] = (x[0] + x[0]) * dx[0];
        Ok(())
    }
}

struct Growth;

impl LoopBody for Growth {
    fn step<R: Real>(&self, _: usize, state: &mut [R], p: &[R]) -> Result<(), SciOxideError> {
        state[0] *= p[0];
        Ok(())
    }
}

/// Cross column boundaries at different offsets, including inside call statements.
fn model<'t, V: TapeValue<Scalar = f64>>(
    x: &[Var<'t, V>],
) -> Result<[Var<'t, V>; 4], SciOxideError> {
    let rule: Arc<dyn ExternalRule<V>> = Arc::new(Square);
    let body = Arc::new(Growth);
    let schedule = CheckpointSchedule::binomial(3, 1)?;
    let a = Var::select(x[0].gt(Var::zero()), x[0], -x[0]);
    let b = Var::gather(&[a, x[1]], x[0], |v| usize::from(v < 0.0))?;
    let mut z = dot(&[a, b, x[0]], &[x[1], a, b])?;
    let mut state = [Var::zero()];
    for _ in 0..12 {
        z = (0..7).fold(z, |v, _| v.sin() * 0.5 + x[0]);
        Var::external(&rule, &[z], &mut state)?;
        solve_into(&[x[1]], 1, &state, 1, std::slice::from_mut(&mut z))?;
        state[0] = z;
        checkpointed_loop(&body, 3, &mut state, &x[..1], &schedule)?;
        z = state[0];
    }
    Ok([z, x[0].abs() + b, z, Var::one()])
}

fn products<V: TapeValue>(mut linear: Linearization<'_, V>, direction: &[V]) -> Vec<V> {
    let mut values = linear.values().to_vec();
    let mut dy = [V::zero(); 4];
    linear.jvp_into(direction, &mut dy, cx()).unwrap();
    values.extend(dy);
    let mut g = [V::zero(); 2];
    linear.vjp_into(&dy, &mut g, cx()).unwrap();
    values.extend(g);
    let mut block = [V::zero(); 4];
    linear
        .vjp_block_into(2, &[dy, [V::one(); 4]].concat(), &mut block, cx())
        .unwrap();
    values.extend(block);
    let mut jacobian = [V::zero(); 8];
    linear.jacobian_into(&mut jacobian, cx()).unwrap();
    values.extend(jacobian);
    values
}

fn compare<V: TapeValue<Scalar = f64>, B: Eq + std::fmt::Debug>(
    point: [V; 2],
    bits: impl Fn(V) -> B,
) {
    let mut reference = Tape::default();
    let linear = reference
        .linearize(
            |x, out| {
                out.extend(model(x)?);
                Ok(())
            },
            &point,
            cx(),
        )
        .unwrap();
    let expected: Vec<_> = products(linear, &point).into_iter().map(&bits).collect();
    assert!(reference.report().recorded_twice());
    for initial in [
        TapeRequirements::default(),
        TapeRequirements::new(11, 7, 3, 2, 1, 6),
        reference.requirements(),
    ] {
        let mut tape = Tape::default();
        tape.try_reserve(&initial).unwrap();
        let mut retained = None;
        let mut calls = 0;
        for run in 1..=2 {
            let (_, linear) = tape
                .linearize_once(
                    |x, b| {
                        calls += 1;
                        model(x)?.into_iter().try_for_each(|v| b.push_output(v))
                    },
                    &point,
                    cx(),
                )
                .unwrap();
            assert_eq!(calls, run);
            let actual: Vec<_> = products(linear, &point).into_iter().map(&bits).collect();
            assert_eq!(actual, expected);
            assert_eq!(tape.requirements(), reference.requirements());
            assert_eq!(tape.report().words(), reference.report().words());
            assert_eq!(tape.report().kinks(), reference.report().kinks());
            assert!(!tape.report().recorded_twice());
            assert_eq!(
                *retained.get_or_insert(tape.reserved_bytes()),
                tape.reserved_bytes()
            );
        }
    }
}

#[test]
fn scalar_lane_and_dual_products_match_the_two_pass_recording_bit_for_bit() {
    compare([0.5, 1.5], f64::to_bits);
    compare(
        [
            Lanes::from_array([0.25, -0.5, 0.0, 0.75]),
            Lanes::splat(1.5),
        ],
        |v| v.to_array().map(f64::to_bits),
    );
    compare([Dual::new(0.5, 1.0), Dual::new(1.5, -2.0)], |v| {
        [v.value().to_bits(), v.derivative().to_bits()]
    });
}

#[derive(Debug, PartialEq)]
enum Error {
    Rejected(String),
    Tape(SciOxideError),
}

impl From<SciOxideError> for Error {
    fn from(error: SciOxideError) -> Self {
        Self::Tape(error)
    }
}

fn identity(tape: &mut Tape<f64>) {
    let (_, mut linear) = tape
        .linearize_once(|x, b| b.push_output(x[0]), &[2.0], cx())
        .unwrap();
    assert_eq!(linear.values(), [2.0]);
    let mut gradient = [0.0];
    linear.vjp_into(&[1.0], &mut gradient, cx()).unwrap();
    assert_eq!(gradient, [1.0]);
}

#[test]
fn checks_before_and_after_the_call_convert_only_tape_errors() {
    let options = TapeOptions::new()
        .with_non_finite_policy(NonFinitePolicy::Error)
        .with_kink_policy(KinkPolicy::Error);
    let mut tape = Tape::<f64>::new(options);
    let token = CancellationToken::new();
    token.cancel();
    let mut calls = 0;
    let mut attempt = |tape: &mut Tape<f64>, p, context, expected_calls| {
        let result = tape.linearize_once(
            |x, b| {
                calls += 1;
                b.push_output(x[0].abs())?;
                b.push_output(x[0] * x[0])?;
                Ok::<_, Error>(42)
            },
            &[p],
            context,
        );
        assert_eq!(calls, expected_calls);
        let Error::Tape(error) = result.unwrap_err() else {
            unreachable!()
        };
        error
    };
    assert!(matches!(
        attempt(&mut tape, f64::NAN, cx(), 0).view(),
        SciOxideErrorView::NonFinite {
            origin: NonFiniteOrigin::Input,
            ..
        }
    ));
    assert!(matches!(
        attempt(&mut tape, 1.0, cx().with_cancellation(&token), 0).view(),
        SciOxideErrorView::ExecutionStopped { .. }
    ));
    let mut limited = Tape::new(options.with_byte_limit(Some(1)));
    assert_limit(&attempt(&mut limited, 1.0, cx(), 0), 1);
    identity(&mut tape);
    let last = tape.requirements();
    for (run, p) in [(1, 0.0), (2, f64::MAX)] {
        let error = attempt(&mut tape, p, cx(), run);
        if p == 0.0 {
            assert!(
                matches!(error.view(), SciOxideErrorView::DomainError { argument, reason: DomainReason::Undefined, .. } if argument.as_str() == "point")
            );
        } else {
            assert!(matches!(
                error.view(),
                SciOxideErrorView::NonFinite {
                    origin: NonFiniteOrigin::Output,
                    ..
                }
            ));
        }
        assert_eq!(tape.requirements(), last);
        identity(&mut tape);
    }
    assert_eq!(calls, 2);
}

#[test]
fn a_callback_error_wins_even_after_overflow_or_several_chunks() {
    for limit in [None, Some(256)] {
        let mut tape = Tape::new(TapeOptions::new().with_byte_limit(limit));
        identity(&mut tape);
        let last = tape.requirements();
        for steps in [0, 4096] {
            let mut calls = 0;
            let message = format!("rejected after {steps}");
            let error = tape
                .linearize_once(
                    |x, b| {
                        calls += 1;
                        let y = (0..steps).fold(x[0], |y, _| y * 0.75 + x[0]);
                        b.push_output(y)?;
                        Err::<(), _>(Error::Rejected(message))
                    },
                    &[1.0],
                    cx(),
                )
                .unwrap_err();
            assert_eq!(error, Error::Rejected(format!("rejected after {steps}")));
            assert_eq!(calls, 1);
            assert_eq!(tape.requirements(), last);
            identity(&mut tape);
        }
    }
}

fn assert_limit(error: &SciOxideError, limit: usize) -> usize {
    let SciOxideErrorView::ResourceLimit {
        resource,
        required,
        limit: reported,
    } = error.view()
    else {
        unreachable!("{error}")
    };
    assert_eq!(resource.as_str(), "tape_bytes");
    assert_eq!(reported, limit);
    assert!(required > limit);
    required
}

fn limited(limit: usize) -> Tape<f64> {
    let mut tape = Tape::new(TapeOptions::new().with_byte_limit(Some(limit)));
    identity(&mut tape);
    tape
}

#[test]
fn one_extra_word_checks_the_whole_chunk_and_then_the_join() {
    let mut plain = Tape::default();
    identity(&mut plain);
    let base = plain.reserved_bytes();
    let mut limit = base;
    let mut calls = 0;
    for _ in 0..2 {
        let mut tape = limited(limit);
        let before = tape.requirements();
        let error = tape
            .linearize_once(
                |x, b| {
                    calls += 1;
                    b.push_output(-x[0])
                },
                &[1.0],
                cx(),
            )
            .unwrap_err();
        assert_eq!(tape.requirements(), before);
        assert_eq!(tape.report().words(), 3);
        assert!(!tape.report().recorded_twice());
        assert_eq!(tape.report().reserved_bytes(), tape.reserved_bytes());
        assert_eq!(tape.reserved_bytes(), base);
        identity(&mut tape);
        let required = assert_limit(&error, limit);
        if limit == base {
            assert!(required > base + size_of::<u64>());
        } else {
            assert_eq!(required, limit + size_of::<u64>() + size_of::<f64>());
        }
        limit = required;
    }
    assert_eq!(calls, 2);
    let mut tape = limited(limit);
    tape.linearize_once(|x, b| b.push_output(-x[0]), &[1.0], cx())
        .unwrap();
    assert_eq!(tape.report().words(), 3);
    // At the final retained size alone, a preallocated tape needs no chunks.
    let mut exact = Tape::new(TapeOptions::new().with_byte_limit(Some(tape.reserved_bytes())));
    exact.try_reserve(&tape.requirements()).unwrap();
    for _ in 0..2 {
        exact
            .linearize_once(|x, b| b.push_output(-x[0]), &[1.0], cx())
            .unwrap();
        assert_eq!(exact.reserved_bytes(), tape.reserved_bytes());
    }
}

#[test]
fn each_callback_buffer_and_call_scratch_obeys_the_same_limit() {
    let mut plain = Tape::default();
    identity(&mut plain);
    let limit = plain.reserved_bytes();
    for case in 0..6 {
        let mut tape = limited(limit);
        let mut calls = 0;
        let error = tape
            .linearize_once(
                |x, b: &mut Buffers<'_, f64>| {
                    calls += 1;
                    let result = match case {
                        0 => b.resize(3, 0).map(drop),
                        1 => b.resize(0, 1).map(drop),
                        2 => (0..3).try_for_each(|_| b.push_output(x[0])),
                        3 => solve_into(x, 1, x, 1, &mut [Var::zero()]),
                        4 => checkpointed_loop(
                            &Arc::new(Growth),
                            2,
                            &mut [x[0]],
                            x,
                            &CheckpointSchedule::binomial(2, 1)?,
                        ),
                        _ => {
                            let rule: Arc<dyn ExternalRule<f64>> = Arc::new(Square);
                            Var::external(&rule, x, &mut [Var::zero()])
                        }
                    };
                    assert!(result.is_err(), "growth must fail inside the callback");
                    result
                },
                &[2.0],
                cx(),
            )
            .unwrap_err();
        assert_eq!(calls, 1);
        assert_limit(&error, limit);
        assert_eq!(tape.reserved_bytes(), limit);
        identity(&mut tape);
    }
    for (out, work) in [(usize::MAX, 0), (0, usize::MAX)] {
        let mut tape = limited(limit);
        let error = tape
            .linearize_once(|_, b| b.resize(out, work).map(drop), &[1.0], cx())
            .unwrap_err();
        assert!(
            matches!(error.view(), SciOxideErrorView::SizeOverflow { context } if context.as_str() == "tape_bytes")
        );
        identity(&mut tape);
    }
}

#[test]
fn callback_scratch_is_retained_and_charged_to_later_transforms() {
    let mut plain = Tape::default();
    identity(&mut plain);
    let limit = plain.reserved_bytes() + 64 * size_of::<Var<'_, f64>>();
    let mut tape = limited(limit);
    for _ in 0..2 {
        let (_, linear) = tape
            .linearize_once(
                |x, buffers| {
                    let (out, work) = buffers.resize(1, 64)?;
                    work[63] = x[0];
                    out[0] = work[63];
                    // A failed resize preserves both slices, even if the first
                    // requested length was smaller than its current length.
                    let error = buffers.resize(0, 65).unwrap_err();
                    assert_limit(&error, limit);
                    let (out, work) = buffers.resize(1, 64)?;
                    assert!(out[0].is_active() && work[63].is_active());
                    Ok::<_, SciOxideError>(())
                },
                &[2.0],
                cx(),
            )
            .unwrap();
        assert_eq!(linear.values(), [2.0]);
        assert_eq!(tape.reserved_bytes(), limit);
        assert_eq!(tape.requirements(), plain.requirements());
    }
    let error = tape
        .linearize(
            |x, y| {
                y.push(-x[0]);
                Ok(())
            },
            &[2.0],
            cx(),
        )
        .unwrap_err();
    assert_limit(&error, limit);
    identity(&mut tape);
}

#[test]
fn an_unknown_output_count_can_grow_and_shrink_between_recordings() {
    let mut tape = Tape::<f64>::default();
    for n in [137, 0, 1, 137] {
        let (_, mut linear) = tape
            .linearize_once(
                |x, b| (0..n).try_for_each(|_| b.push_output(x[0])),
                &[3.0],
                cx(),
            )
            .unwrap();
        assert_eq!(linear.values(), vec![3.0; n]);
        let mut gradient = [0.0];
        linear.vjp_into(&vec![1.0; n], &mut gradient, cx()).unwrap();
        assert_eq!(gradient, [n as f64]);
    }
}

#[test]
fn single_recording_reclaims_cached_products_only_under_pressure() {
    let cached = |limit| {
        let mut tape = Tape::<f64>::new(TapeOptions::new().with_byte_limit(limit));
        tape.linearize(
            |x, y| {
                y.push(x[0] * x[0]);
                Ok(())
            },
            &[1.0],
            cx(),
        )
        .unwrap()
        .vjp_block_into(8, &[1.0; 8], &mut [0.0; 8], cx())
        .unwrap();
        tape
    };
    let limit = cached(None).reserved_bytes();
    for case in 0..3 {
        let mut tape = cached(Some(limit));
        assert_eq!(tape.reserved_bytes(), limit);
        let mut calls = 0;
        let (_, mut linear) = tape
            .linearize_once(
                |x, b| {
                    calls += 1;
                    match case {
                        0 => b.push_output(x[0]),
                        1 => {
                            let (out, work) = b.resize(1, 1)?;
                            work[0] = x[0];
                            out[0] = work[0];
                            Ok(())
                        }
                        _ => b.push_output(-(-x[0])),
                    }
                },
                &[2.0],
                cx(),
            )
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(linear.values(), [2.0]);
        let mut gradient = [0.0];
        linear.vjp_into(&[1.0], &mut gradient, cx()).unwrap();
        assert_eq!(gradient, [1.0]);
        assert_eq!(tape.reserved_bytes() == limit, case == 0);
        assert!(tape.reserved_bytes() <= limit);
        assert_eq!(
            tape.check(&tape.requirements()).unwrap(),
            Capacity::Sufficient
        );
    }
}

#[test]
fn report_describes_the_invocation_even_when_no_recording_is_published() {
    let mut tape = Tape::<f64>::new(TapeOptions::new().with_kink_policy(KinkPolicy::Error));
    tape.linearize(
        |x, y| {
            y.push(x[0].sin() + x[0]);
            Ok(())
        },
        &[1.0],
        cx(),
    )
    .unwrap();
    let previous = tape.report();
    let requirements = tape.requirements();
    assert!(previous.recorded_twice());
    let token = CancellationToken::new();
    token.cancel();
    let cancelled = tape
        .linearize_once(
            |x, b| b.push_output(x[0]),
            &[2.0],
            cx().with_cancellation(&token),
        )
        .unwrap_err();
    assert!(matches!(
        cancelled.view(),
        SciOxideErrorView::ExecutionStopped { .. }
    ));
    assert_eq!(tape.report(), previous);
    let error = tape
        .linearize_once(|x, b| b.push_output(x[0].abs()), &[0.0], cx())
        .unwrap_err();
    assert!(matches!(
        error.view(),
        SciOxideErrorView::DomainError {
            reason: DomainReason::Undefined,
            ..
        }
    ));
    assert_eq!(tape.report().kinks(), 1);
    assert_eq!(tape.report().words(), 3);
    assert!(!tape.report().recorded_twice());
    assert_eq!(tape.requirements(), requirements);
    let error = tape
        .linearize_once(
            |_, _| Err::<(), _>(Error::Rejected("stop".into())),
            &[1.0],
            cx(),
        )
        .unwrap_err();
    assert_eq!(error, Error::Rejected("stop".into()));
    assert_eq!(tape.report().words(), 2);
    assert_eq!(tape.report().kinks(), 0);
    assert!(!tape.report().recorded_twice());
    assert_eq!(tape.report().reserved_bytes(), tape.reserved_bytes());
    assert_eq!(tape.requirements(), requirements);
    identity(&mut tape);
}

#[test]
fn exact_push_retry_charges_the_last_available_entry() {
    let mut plain = Tape::default();
    identity(&mut plain);
    let limit = plain.reserved_bytes() + size_of::<Var<'_, f64>>();
    let mut tape = limited(limit);
    let (_, linear) = tape
        .linearize_once(
            |x, b| {
                // The retained capacity is two. Doubling would exceed the limit.
                (0..3).try_for_each(|_| b.push_output(x[0]))?;
                assert_limit(&b.push_output(x[0]).unwrap_err(), limit);
                let (outputs, _) = b.resize(1, 0)?;
                assert!(outputs[0].is_active());
                Ok::<_, SciOxideError>(())
            },
            &[3.0],
            cx(),
        )
        .unwrap();
    assert_eq!(linear.values(), [3.0]);
    assert_eq!(tape.reserved_bytes(), limit);
    identity(&mut tape);
}
