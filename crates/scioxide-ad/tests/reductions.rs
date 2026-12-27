//! Tie conventions, compensated components and the cost of recording a reduction.
#![allow(clippy::unwrap_used)]
use scioxide_ad::{
    Dual, Jet, KinkPolicy, Lanes, MultiDual, Real, RealSum, Tape, TapeOptions, grad, max_of, min_of,
};
use scioxide_core::{CompensatedSum, ExecutionContext, PromotingCompensatedSum, SciOxideErrorKind};

#[test]
fn permutation_invariant_extrema() {
    for i in 0..4 {
        let mut point = [2.0; 4];
        point[i] = 3.0;
        let mut expected = [1.0 / 3.0; 4];
        expected[i] = 0.0;
        assert_eq!(
            grad(|x| Ok(min_of(x.iter().copied())), &point)
                .unwrap()
                .as_slice(),
            expected
        );
        assert_eq!(
            grad(|x| Ok(max_of(x.iter().copied())), &point.map(|v| -v))
                .unwrap()
                .as_slice(),
            expected
        );
    }
    assert_eq!(min_of::<f64, f64>([]), f64::INFINITY);
    assert_eq!(max_of::<f64, f64>([]), f64::NEG_INFINITY);
    assert!(min_of([f64::NAN; 3]).is_nan());
    assert_eq!(
        max_of([f32::NAN, f32::NEG_INFINITY, f32::NAN]),
        f32::NEG_INFINITY
    );
    for (a, b) in [(-0.0_f64, 0.0), (0.0, -0.0)] {
        assert_eq!(max_of([a, b]).to_bits(), Real::max(a, b).to_bits());
        assert_eq!(min_of([a, b]).to_bits(), Real::min(a, b).to_bits());
    }
    let infinity = f64::INFINITY;
    let y = max_of([
        Dual::new(infinity, 1.0),
        Dual::new(infinity, 3.0),
        Dual::new(2.0, f64::NAN),
    ]);
    assert_eq!(y, Dual::new(infinity, 2.0));
    let y = min_of([
        Jet::new([0.0_f64, 1.0, 2.0]),
        Jet::new([0.0, 3.0, 8.0]),
        Jet::new([1.0, 0.0, 0.0]),
    ]);
    assert_eq!(y.coefficients(), [0.0, 2.0, 5.0]);
}

#[test]
fn only_lanes_with_active_ties_count_once() {
    type L = Lanes<f64, 4>;
    let cx = ExecutionContext::sequential();
    let mut tape = Tape::<L>::default();
    let point = [
        L::from_array([1.0, 3.0, 3.0, 1.0]),
        L::from_array([1.0, 3.0, 0.0, 2.0]),
        L::from_array([1.0, 2.0, 2.0, 3.0]),
    ];
    let mut g = [L::zero(); 3];
    tape.gradient_into(|x| Ok(max_of(x.iter().copied())), &point, &mut g, cx)
        .unwrap();
    assert_eq!(g[0].to_array(), [1.0 / 3.0, 0.5, 1.0, 0.0]);
    assert_eq!(g[1].to_array(), [1.0 / 3.0, 0.5, 0.0, 0.0]);
    assert_eq!(g[2].to_array(), [1.0 / 3.0, 0.0, 0.0, 1.0]);
    assert_eq!(tape.report().kinks(), 2);
    assert_eq!(tape.report().words(), 1 + 3 + 5);
    let mut tape = Tape::<f64>::new(TapeOptions::new().with_kink_policy(KinkPolicy::Error));
    let mut g = [0.0];
    tape.gradient_into(
        |x| Ok(min_of([x[0], Real::one(), Real::one()])),
        &[2.0],
        &mut g,
        cx,
    )
    .unwrap();
    assert_eq!(g, [0.0]);
    let error = tape
        .gradient_into(
            |x| Ok(min_of([x[0], Real::one(), Real::one()])),
            &[1.0],
            &mut g,
            cx,
        )
        .unwrap_err();
    assert_eq!(error.kind(), SciOxideErrorKind::DomainError);
}

fn accumulate<R: Real>(terms: impl IntoIterator<Item = R>) -> RealSum<R> {
    let mut sum = RealSum::zero();
    for x in terms {
        sum.add(x);
    }
    sum
}

#[test]
fn parts_survive_horizontal_cancellation() {
    let big = 2.0_f64.powi(54);
    let mut reference = CompensatedSum::ZERO;
    let terms = [big, 1.0, -big, 0.25, 0.75, f64::MIN_POSITIVE];
    for x in terms {
        reference.add(x).unwrap();
    }
    let sum = accumulate(terms);
    assert_eq!(sum.parts(), reference.parts());
    assert_eq!(sum.total(), reference.total().unwrap());
    assert_eq!(Lanes::from_array(terms).sum_lanes(), sum.total());
    let lanes = accumulate([
        Lanes::from_array([big, -big]),
        Lanes::from_array([1.0, 0.0]),
    ]);
    assert_eq!(lanes.total().sum_lanes(), 0.0);
    let [hi, lo] = lanes.parts();
    let mut merged = PromotingCompensatedSum::ZERO;
    for (v, e) in hi.to_array().into_iter().zip(lo.to_array()) {
        merged.add_value(v).unwrap();
        merged.add_value(e).unwrap();
    }
    assert_eq!(merged.total().unwrap().round().unwrap(), 1.0);
}

#[test]
fn compensation_preserves_all_tangents_and_tape_slots() {
    let terms = [1e16, 1.0, -1e16];
    let jet = accumulate(terms.map(|x| Jet::new([x, x, -x]))).total();
    assert_eq!(jet.coefficients(), [1.0, 1.0, -1.0]);
    let m = accumulate(terms.map(|x| MultiDual::new(x, [x, -x]))).total();
    assert_eq!(m, MultiDual::new(1.0, [1.0, -1.0]));
    let cx = ExecutionContext::sequential();
    let mut tape = Tape::<Dual<f64>>::default();
    let mut g = [Dual::zero(); 3];
    let y = tape
        .gradient_into(
            |x| Ok(accumulate(x.iter().copied()).normalized().total()),
            &terms.map(|x| Dual::new(x, x)),
            &mut g,
            cx,
        )
        .unwrap();
    assert_eq!(y, Dual::new(1.0, 1.0));
    assert_eq!(g, [Dual::one(); 3]);
    // Sentinel, inputs, and two active additions. No correction statements.
    assert_eq!(tape.report().words(), 1 + 3 + 2);
}

#[test]
fn merge_compensates_both_parts() {
    let large = 2.0_f64.powi(53);
    let mut left = RealSum::default();
    left.extend([0.5, large, -2.0_f64.powi(-54)]);
    let right = [1., -2. * large].into_iter().collect::<RealSum<_>>();
    let [hi, lo] = right.parts();
    left.merge(RealSum::from_parts(hi, lo));
    // Rounding the corrections together first would lose the low bit.
    assert_eq!(left.total(), -large + 1.);
    let mut dual = [Dual::new(large, large)]
        .into_iter()
        .collect::<RealSum<_>>();
    dual.merge(
        [Dual::new(1., 2.), Dual::new(-large, -large)]
            .into_iter()
            .collect(),
    );
    assert_eq!(dual.total(), Dual::new(1., 2.));
    assert_eq!(RealSum::<f64>::default().total().to_bits(), 0);
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!([x].into_iter().collect::<RealSum<_>>().total().is_nan());
    }
}

#[test]
fn sum_and_merge_in_iteration_order() {
    let terms = [1e16_f64, 1.0, -1e16];
    let left = RealSum::zero().added(terms[0]).added(terms[1]);
    let right = RealSum::zero().added(terms[2]);
    assert_eq!(left.parts(), [1e16, 1.0]);
    assert_eq!(terms.into_iter().sum::<RealSum<_>>(), accumulate(terms));
    assert_eq!(
        [left, right].into_iter().sum::<RealSum<_>>(),
        left.merged(right)
    );
    assert_eq!(left.merged(right).normalized().parts(), [1.0, 0.0]);
    assert_eq!(left.scaled(2.0).parts(), [2e16, 2.0]);
    assert_eq!(left.normalized(), left);
    assert_eq!(
        core::iter::empty::<f64>().sum::<RealSum<_>>(),
        RealSum::zero()
    );
    assert_eq!(
        core::iter::empty::<RealSum<f64>>().sum::<RealSum<_>>(),
        RealSum::zero()
    );
}

#[test]
fn scaling_and_normalization_retain_the_correction_derivative() {
    let mut tape = Tape::<Dual<f64>>::default();
    let mut g = [Dual::zero(); 2];
    // The running sum cancels. Only the correction contributes to the
    // derivative with respect to the factor.
    let value = tape
        .gradient_into(
            |x| {
                let sum = [Real::constant(1e16), x[0], Real::constant(-1e16)]
                    .into_iter()
                    .sum::<RealSum<_>>();
                let scaled = sum.scaled(x[1]).normalized();
                assert!(!scaled.parts()[1].is_active());
                Ok(scaled.total())
            },
            &[Dual::variable(1.), Dual::new(3., 2.)],
            &mut g,
            ExecutionContext::sequential(),
        )
        .unwrap();
    assert_eq!(value, Dual::new(3., 5.));
    assert_eq!(g, [Dual::new(3., 2.), Dual::new(1., 1.)]);
}

#[test]
fn only_active_members_use_tape_storage_but_all_ties_share_weight() {
    for (count, words) in [(0, 0), (1, 1), (2, 1), (3, 5)] {
        let mut tape = Tape::<f64>::default();
        let mut g = [0.; 3];
        tape.gradient_into(
            |x| {
                let mut args = [Real::one(); 6];
                for (i, &v) in x[..count].iter().enumerate() {
                    args[2 * i + 1] = v;
                }
                Ok(min_of(args))
            },
            &[1.; 3],
            &mut g,
            ExecutionContext::sequential(),
        )
        .unwrap();
        assert_eq!(
            g,
            core::array::from_fn(|i| if i < count { 1. / 6. } else { 0. })
        );
        assert_eq!(tape.report().words(), 1 + 3 + words);
        assert_eq!(tape.requirements().partials(), count);
        assert_eq!(tape.report().kinks(), u64::from(count > 0));
    }
}

#[test]
fn projections_and_filters_on_tape() {
    let x = [(-1, 3.0_f64), (2, 1.), (0, -2.)];
    assert_eq!(min_of(x.iter().map(|p| p.1)), -2.);
    assert_eq!(max_of(x.iter().filter(|p| p.0 > 0).map(|p| p.1)), 1.);
    let g = grad(
        |v| Ok(min_of(v.iter().copied().filter(|x| x.value() > 0.))),
        &[1., -2., 3., 1.],
    )
    .unwrap();
    assert_eq!(g.as_slice(), [0.5, 0., 0., 0.5]);
    let g = grad(|v| Ok(max_of(v.iter().map(|&x| x * x))), &[2., -2., 1.]).unwrap();
    assert_eq!(g.as_slice(), [2., -2., 0.]);
}
