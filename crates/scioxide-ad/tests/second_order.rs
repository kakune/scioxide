//! Mixed partials from a lower-triangular Hessian.
#![allow(clippy::unwrap_used)]
use scioxide_ad::{BaseReal, Dual, Jet, Lanes, MultiDual, Real, SecondOrder, Tape, grad, hessian};
use scioxide_core::{ExecutionContext, SciOxideError, SciOxideErrorView};

fn cubic<R: Real>([x, y]: [R; 2]) -> R {
    x * x * y + x * y * y
}
fn rule([x, y]: [f64; 2]) -> SecondOrder<f64, 2> {
    SecondOrder {
        value: cubic([x, y]),
        gradient: [2.0 * x * y + y * y, x * x + 2.0 * x * y],
        hessian: [[2.0 * y, f64::NAN], [2.0 * (x + y), 2.0 * x]],
    }
}

#[test]
fn mixed_terms_through_total_order_two() {
    let args = [
        Dual::new(Dual::new(2.0, 1.0), Dual::zero()),
        Dual::new(Dual::new(3.0, 0.0), Dual::one()),
    ];
    let mut count = 0;
    let y = Real::map_scalars(args, |v| {
        count += 1;
        rule(v)
    });
    assert_eq!(count, 1);
    assert_eq!(y, cubic(args));
    let args = MultiDual::<_, 2>::variables([2.0, 3.0]);
    assert_eq!(Real::map_scalars(args, rule), cubic(args));
    let args = [
        Jet::new([2.0, 3.0, -1.0, 0.0]),
        Jet::new([3.0, 4.0, 2.0, 0.0]),
    ];
    let y = Real::map_scalars(args, rule).coefficients();
    assert_eq!(y[..3], cubic(args).coefficients()[..3]);
    assert!(y[3].is_nan());
    let x = Dual::variable(Dual::variable(Dual::variable(2.0_f64)));
    assert!(
        Real::map_scalars([x, x], rule)
            .derivative()
            .derivative()
            .derivative()
            .is_nan()
    );
}

#[test]
fn tapes_record_one_rule_and_retain_mixed_partials() {
    let mut tape = Tape::<f64>::default();
    let mut g = [0.0; 2];
    let p = [2.0, 3.0];
    let value = tape
        .gradient_into(
            |x| Ok(Real::map_scalars([x[0], x[1]], rule)),
            &p,
            &mut g,
            ExecutionContext::sequential(),
        )
        .unwrap();
    assert_eq!(value, cubic(p));
    assert_eq!(g, rule(p).gradient);
    assert_eq!(tape.report().words(), 1 + 2 + 1);
    assert_eq!(tape.requirements().partials(), 2);
    let h = hessian(|x| Ok(Real::map_scalars([x[0], x[1]], rule)), &p).unwrap();
    assert_eq!(h.as_slice(), [6.0, 10.0, 10.0, 4.0]);
    let dx = grad(
        |x| Ok(Real::map_scalars([Dual::variable(x[0]), Dual::lift(x[1])], rule).derivative()),
        &p,
    )
    .unwrap();
    assert_eq!(dx.as_slice(), [6.0, 10.0]);
}

#[test]
fn lane_calls_and_errors() {
    type L = Lanes<f64, 4>;
    let x = L::from_fn(|i| i as f64);
    let args = [
        Dual::variable(Dual::variable(x)),
        Dual::variable(Dual::variable(L::one())),
    ];
    let mut seen = Vec::new();
    let y = Real::map_scalars(args, |v| {
        seen.push(v[0]);
        rule(v)
    });
    assert_eq!(seen, x.to_array());
    assert_eq!(y, cubic(args));
    let mut calls = 0;
    let err = Real::try_map_scalars(args, |v| {
        calls += 1;
        if v[0] >= 1.0 {
            Err(SciOxideError::singular(Some(v[0] as usize)))
        } else {
            Ok(rule(v))
        }
    })
    .unwrap_err();
    assert_eq!(calls, 2);
    assert!(matches!(
        err.view(),
        SciOxideErrorView::Singular { pivot: Some(1) }
    ));
    assert_eq!(
        L::try_from_fn(|i| if i == 1 { Err(i) } else { Ok(i as f64) }),
        Err(1)
    );
    assert_eq!(f32::try_from_fn(|i| Ok::<_, ()>(i as f32)), Ok(0.0));
    let v = f64::map_scalars([], |[]| SecondOrder {
        value: 2.0,
        gradient: [],
        hessian: [],
    });
    assert_eq!(v, 2.0);
}

#[test]
fn evaluated_rules_and_total_order() {
    fn order<R: Real>() -> usize {
        R::ORDER
    }
    type L = Lanes<f64, 3>;
    assert_eq!(order::<L>(), 0);
    assert_eq!(order::<MultiDual<L, 4>>(), 1);
    assert_eq!(order::<Jet<f64, 1>>(), 0);
    assert_eq!(order::<Jet<f64, 4>>(), 3);
    assert_eq!(order::<Dual<Jet<L, 4>>>(), 4);
    assert_eq!(order::<scioxide_ad::Var<'_, Dual<L>>>(), 2);

    let a = L::from_array([1., 3., 5.]);
    let b = L::from_array([2., 4., 6.]);
    let args = [Dual::variable(Dual::lift(a)), Dual::lift(Dual::variable(b))];
    let local = SecondOrder {
        value: a * b,
        gradient: [b, a],
        hessian: [[L::zero(), L::splat(f64::NAN)], [L::one(), L::zero()]],
    };
    assert_eq!(Real::from_second_order(args, local), args[0] * args[1]);

    let mut seen = Vec::new();
    let tables = [3., 4., 5.];
    let local = SecondOrder::try_from_lanes(|lane| {
        seen.push(lane);
        let scale = tables.get(lane).copied().ok_or(lane)?;
        Ok::<_, usize>(SecondOrder {
            value: a.lane(lane).ok_or(lane)? * scale,
            gradient: [scale],
            hessian: [[0.]],
        })
    })
    .unwrap();
    let lifted = Real::from_second_order([args[0]], local);
    assert_eq!(
        lifted,
        args[0] * Dual::lift(Dual::lift(L::from_array(tables)))
    );
    assert_eq!(seen, [0, 1, 2]);
}

#[test]
fn custom_errors_stop_before_later_lanes() {
    #[derive(Debug, PartialEq)]
    struct Missing(usize);
    type L = Lanes<f64, 4>;
    let mut seen = Vec::new();
    let result = SecondOrder::<L, 2>::try_from_lanes(|lane| {
        seen.push(lane);
        if lane == 2 {
            Err(Missing(lane))
        } else {
            Ok(rule([1., 2.]))
        }
    });
    assert_eq!(result, Err(Missing(2)));
    assert_eq!(seen, [0, 1, 2]);
    let x = L::from_array([1., 2., 3., 4.]);
    let mut calls = 0;
    let result = Real::try_map_scalars([x, x], |v| {
        calls += 1;
        if v[0] == 2. {
            Err(Missing(1))
        } else {
            Ok(rule(v))
        }
    });
    assert_eq!(result, Err(Missing(1)));
    assert_eq!(calls, 2);

    let mut seen = Vec::new();
    let result = Dual::variable(x).try_map_scalar(|v| {
        seen.push(v);
        if v == 2. {
            Err(Missing(1))
        } else {
            Ok([v * v, 2. * v, 2.])
        }
    });
    assert_eq!(result, Err(Missing(1)));
    assert_eq!(seen, [1., 2.]);
}

#[test]
fn fallible_unary_rules_match_map_scalar_and_record_only_on_success() {
    let x = Jet::new([1.0_f64, 1e-200, 0.0]);
    // Squaring the tangent first underflows, as in map_scalar.
    let rule = |v| [v * v, 2. * v, 1e200];
    assert_eq!(
        x.try_map_scalar(|v| Ok::<_, ()>(rule(v))),
        Ok(x.map_scalar(rule))
    );

    let mut tape = Tape::<f64>::default();
    let mut g = [0.0];
    let v = tape
        .gradient_into(
            |x| {
                let failed = x[0].try_map_scalar(|_| Err("missing"));
                assert_eq!(failed.unwrap_err(), "missing");
                x[0].try_map_scalar(|t| Ok([t * t, 2. * t, 2.]))
            },
            &[3.0],
            &mut g,
            ExecutionContext::sequential(),
        )
        .unwrap();
    assert_eq!((v, g), (9.0, [6.0]));
    assert_eq!(tape.report().words(), 3);
}

#[test]
fn first_order_rules_do_not_invent_curvature() {
    let rule = SecondOrder::first_order(6.0, [3.0, 2.0]);
    let args = MultiDual::<_, 2>::variables([2.0, 3.0]);
    assert_eq!(
        Real::from_second_order(args, rule),
        MultiDual::new(6., [3., 2.])
    );
    let args = [2.0, 3.0].map(Jet::<f64, 3>::variable);
    let [value, first, second] = Real::from_second_order(args, rule).coefficients();
    assert_eq!((value, first), (6.0, 5.0));
    assert!(second.is_nan());
    let x = Lanes::from_array([2.0_f64, 3.0]);
    let packed = SecondOrder::first_order(x * x, [x + x]);
    assert_eq!(
        Real::from_second_order([Dual::variable(x)], packed),
        Dual::new(x * x, x + x)
    );
}

#[test]
fn combine_preserves_active_slots_and_structural_dependencies() {
    let cx = ExecutionContext::sequential();
    for (count, words) in [(0, 0), (1, 1), (2, 1), (3, 5)] {
        let mut tape = Tape::<f64>::default();
        let mut linear = tape
            .linearize(
                |x, y| {
                    let mut args = [Real::one(); 6];
                    for (i, &v) in x[..count].iter().enumerate() {
                        args[2 * i] = v;
                    }
                    y.push(Real::combine(&args, 1., &[0., 1., 2., 3., 4., 5.])?);
                    Ok(())
                },
                &[1.; 3],
                cx,
            )
            .unwrap();
        // A zero partial at this point is still a structural dependency.
        let columns = [0, 1, 2];
        assert_eq!(
            linear.jacobian_pattern().unwrap().view().col_indices(),
            &columns[..count]
        );
        assert_eq!(
            linear.hessian_pattern().unwrap().view().col_indices(),
            columns[..count].repeat(count)
        );
        let mut g = [0.; 3];
        linear.vjp_into(&[1.], &mut g, cx).unwrap();
        assert_eq!(
            g,
            core::array::from_fn(|i| if i < count { 2. * i as f64 } else { 0. })
        );
        assert_eq!(tape.report().words(), 1 + 3 + words);
        assert_eq!(tape.requirements().partials(), count);
    }
    let g = grad(
        |x| Real::combine(&[x[0], Real::one(), x[0]], 1., &[3., 5., 7.]),
        &[1.],
    )
    .unwrap();
    assert_eq!(g.as_slice(), [10.]);
}
