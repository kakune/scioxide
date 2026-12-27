//! Reusing a verified base point and its fixed Jacobian.
#![allow(clippy::unwrap_used)]
use scioxide_ad::{
    Dual, Jet, Lanes, MultiDual, Real, Tape, Var, differentiate_root, differentiate_solution_into,
    grad, hessian, value_and_grad,
};
use scioxide_core::{ExecutionContext, NonFiniteOrigin, SciOxideError, SciOxideErrorView};

fn root<R: Real<Base = f64>>(p: R, calls: &mut usize) -> Result<R, SciOxideError> {
    differentiate_root(2.0, 4.0, |y: R| {
        *calls += 1;
        Ok(y * y - p)
    })
}

#[test]
fn negative_pivots_preserve_signed_zeros_at_every_order() {
    fn identity<R: Real<Base = f64>>(p: R) -> Result<R, SciOxideError> {
        differentiate_root(p.base(), -1.0, |y: R| {
            assert_eq!(y.base().to_bits(), p.base().to_bits());
            Ok(p - y)
        })
    }
    for zero in [-0.0_f64, 0.0] {
        assert_eq!(identity(zero).unwrap().to_bits(), zero.to_bits());
        let y = identity(Dual::variable(zero)).unwrap();
        assert_eq!(y.base().to_bits(), zero.to_bits());
        assert_eq!(y.derivative(), 1.0);
        let y = identity(Jet::<f64, 4>::variable(zero)).unwrap();
        assert_eq!(y.base().to_bits(), zero.to_bits());
        assert_eq!(y.coefficients()[1..], [1., 0., 0.]);
        let (y, g) = value_and_grad(|x| identity(x[0]), &[zero]).unwrap();
        assert_eq!(y.to_bits(), zero.to_bits());
        assert_eq!(g.as_slice(), [1.]);
    }

    let mut out = [Dual::<f64>::zero(); 2];
    differentiate_solution_into(
        &[-0.0, 0.0],
        &[0., 1., -1., 0.],
        |y, r| {
            r[0] = y[1];
            r[1] = Dual::variable(-0.0) - y[0];
            Ok(())
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(out.map(|v| v.base().to_bits()), [(-0.0_f64).to_bits(), 0]);
    assert_eq!(out.map(Dual::derivative), [1., 0.]);
}

#[test]
fn scalar_slope_checks_and_lane_division() {
    type L = Lanes<f64, 2>;
    let solution = L::from_array([-0.0, 2.0]);
    let slope = L::from_array([-1., 4.]);
    let y = differentiate_root(solution, slope, |y: Dual<L>| {
        Ok(y * Dual::lift(slope) - Dual::variable(L::from_array([0., 8.])))
    })
    .unwrap();
    assert_eq!(
        y.base().to_array().map(f64::to_bits),
        solution.to_array().map(f64::to_bits)
    );
    assert_eq!(y.derivative(), L::from_array([-1., 0.25]));

    // A direct quotient stays finite even when the reciprocal overflows.
    let tiny = f64::from_bits(1);
    let y =
        differentiate_root(0., tiny, |y: Dual<f64>| Ok((y - Dual::variable(0.)) * tiny)).unwrap();
    assert_eq!(y.derivative(), 1.);
    let mut calls = 0;
    let plain = differentiate_root(1., 0., |y: f64| {
        calls += 1;
        Ok(y)
    })
    .unwrap();
    assert_eq!(plain, 1.);
    let err = differentiate_root(solution, L::from_array([1., -0.]), |y: Dual<L>| {
        calls += 1;
        Ok(y)
    })
    .unwrap_err();
    assert!(matches!(
        err.view(),
        SciOxideErrorView::Singular { pivot: Some(0) }
    ));
    assert_eq!(calls, 0);
    let err = differentiate_root(0., tiny, |y: Dual<f64>| Ok(y - Dual::variable(0.))).unwrap_err();
    assert!(matches!(
        err.view(),
        SciOxideErrorView::NonFinite {
            origin: NonFiniteOrigin::Intermediate,
            ..
        }
    ));
}

#[test]
fn packed_corrections_divide_each_forward_component_directly() {
    type L = Lanes<f64, 2>;
    let a = L::from_array([-f64::from_bits(1), f64::MAX]);
    let b = L::from_array([f64::MAX, f64::from_bits(1)]);
    // F = (y − p) · a. The quotient a/a is exactly one in both lanes.
    fn identity<R: Real<Base = L>>(p: R, slope: L) -> Result<R, SciOxideError> {
        differentiate_root(L::zero(), slope, |y: R| Ok((y - p) * R::passive(slope)))
    }
    let d = Dual::variable(L::zero());
    assert_eq!(identity(d, a).unwrap(), d);
    let m = MultiDual::new(L::zero(), [L::one(), -L::one()]);
    assert_eq!(identity(m, a).unwrap(), m);
    let j = Jet::new([L::zero(), L::one(), -L::one()]);
    assert_eq!(identity(j, a).unwrap(), j);

    let mut out = [Dual::zero(); 2];
    differentiate_solution_into(
        &[L::zero(); 2],
        &[a, L::zero(), L::zero(), b],
        |y, r| {
            r[0] = (y[0] - d) * Dual::lift(a);
            r[1] = (y[1] - d) * Dual::lift(b);
            Ok(())
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [d; 2]);
}

#[test]
fn opposite_square_roots_on_a_packed_tape() {
    type L = Lanes<f64, 2>;
    let roots = L::from_array([2., -2.]);
    let mut tape = Tape::<Dual<L>>::default();
    let mut gradient = [Dual::zero()];
    let result = tape
        .gradient_into(
            |p| differentiate_root(roots, roots * 2., |y: Var<'_, Dual<L>>| Ok(y * y - p[0])),
            &[Dual::variable(L::splat(4.))],
            &mut gradient,
            ExecutionContext::sequential(),
        )
        .unwrap();
    let d = L::from_array([0.25, -0.25]);
    assert_eq!(result, Dual::new(roots, d));
    assert_eq!(
        gradient,
        [Dual::new(d, L::from_array([-1. / 32., 1. / 32.]))]
    );
}

#[test]
fn each_wrapper_contributes_its_order() {
    let mut calls = 0;
    assert_eq!(root(4.0, &mut calls).unwrap(), 2.0);
    assert_eq!(
        root(Jet::<f64, 1>::variable(4.0), &mut calls)
            .unwrap()
            .coefficients(),
        [2.0]
    );
    assert_eq!(calls, 0);
    let p = MultiDual::new(4.0, [1.0, 2.0]);
    assert_eq!(root(p, &mut calls).unwrap(), p.sqrt());
    assert_eq!(calls, 1);
    let p = Dual::variable(Jet::<f64, 3>::variable(4.0));
    assert_eq!(root(p, &mut calls).unwrap(), p.sqrt());
    assert_eq!(calls, 4);
    let p = Jet::<Dual<f64>, 3>::variable(Dual::variable(4.0));
    assert_eq!(root(p, &mut calls).unwrap(), p.sqrt());
    assert_eq!(calls, 7);
    let p = Dual::variable(Dual::variable(Dual::variable(4.0)));
    assert_eq!(root(p, &mut calls).unwrap(), p.sqrt());
    assert_eq!(calls, 10);
    let g = grad(|p| root(p[0], &mut 0), &[4.0]).unwrap();
    assert_eq!(g.as_slice(), [0.25]);
    let h = hessian(|p| root(p[0], &mut 0), &[4.0]).unwrap();
    assert_eq!(h.as_slice(), [-1.0 / 32.0]);
}

#[test]
fn coupled_system_through_third_order_is_independent_of_parameter_count() {
    // F=(y₂−y₁², y₃−y₁ y₂, y₁²−Σp). Row interchanges are necessary.
    type J = Jet<f64, 4>;
    for q in [1, 3, 100] {
        let mut p = vec![J::zero(); q];
        p[0] = J::variable(4.0);
        let mut calls = 0;
        let mut out = [J::zero(); 3];
        differentiate_solution_into(
            &[2.0, 4.0, 8.0],
            &[-4.0, 1.0, 0.0, -4.0, -2.0, 1.0, 4.0, 0.0, 0.0],
            |y, r| {
                calls += 1;
                r[0] = y[1] - y[0] * y[0];
                r[1] = y[2] - y[0] * y[1];
                r[2] = y[0] * y[0] - p.iter().copied().sum::<J>();
                Ok(())
            },
            &mut out,
        )
        .unwrap();
        let s = p[0].sqrt();
        assert_eq!(out, [s, p[0], p[0] * s]);
        assert_eq!(calls, 3);
    }
}

#[test]
fn lanes_choose_different_pivots_and_preserve_the_base() {
    type L = Lanes<f64, 2>;
    let z = L::from_array([0.0, 1.0]);
    let o = L::from_array([1.0, 0.0]);
    let a = [z, o, o, z];
    let solution = [L::from_array([2.0, 3.0]), L::from_array([4.0, 5.0])];
    let p = Dual::variable(L::from_array([4.0, 3.0]));
    let mut out = [Dual::zero(); 2];
    differentiate_solution_into(
        &solution,
        &a,
        |y, r| {
            // The deliberately nonzero base residual must not move the solution.
            r[0] = y[0] * Dual::lift(z) + y[1] * Dual::lift(o) - p + 0.125;
            r[1] = y[0] * Dual::lift(o) + y[1] * Dual::lift(z);
            Ok(())
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [Dual::new(solution[0], z), Dual::new(solution[1], o)]);
    let before = out;
    let err =
        differentiate_solution_into(&solution, &[z, o, z, o], |_, _| Ok(()), &mut out).unwrap_err();
    assert!(matches!(err.view(), SciOxideErrorView::Singular { .. }));
    assert_eq!(out, before);
}

#[test]
fn failures_leave_output_untouched() {
    let mut y = [Dual::<f64>::constant(7.0_f64)];
    for (solution, a) in [(f64::NAN, 1.0), (1.0, f64::INFINITY)] {
        let err =
            differentiate_solution_into(&[solution], &[a], |_, _| Ok(()), &mut y).unwrap_err();
        assert!(matches!(
            err.view(),
            SciOxideErrorView::NonFinite {
                origin: NonFiniteOrigin::Input,
                ..
            }
        ));
    }
    for (s, a) in [(&[1.0][..], &[][..]), (&[][..], &[][..])] {
        let err = differentiate_solution_into(s, a, |_, _| Ok(()), &mut y).unwrap_err();
        assert!(matches!(
            err.view(),
            SciOxideErrorView::DimensionMismatch { .. }
        ));
    }
    let err = differentiate_solution_into(
        &[1.0],
        &[1.0],
        |_, r| {
            r[0] = Dual::constant(f64::NAN);
            Ok(())
        },
        &mut y,
    )
    .unwrap_err();
    assert!(matches!(
        err.view(),
        SciOxideErrorView::NonFinite {
            origin: NonFiniteOrigin::Callback,
            ..
        }
    ));
    assert_eq!(y, [Dual::constant(7.0)]);
    let mut y = [Jet::<f64, 3>::constant(7.0)];
    let mut calls = 0;
    let err = differentiate_solution_into(
        &[1.0],
        &[1.0],
        |_, r| {
            calls += 1;
            r[0] = Jet::variable(0.0);
            if calls == 2 {
                Err(SciOxideError::singular(Some(17)))
            } else {
                Ok(())
            }
        },
        &mut y,
    )
    .unwrap_err();
    assert!(matches!(
        err.view(),
        SciOxideErrorView::Singular { pivot: Some(17) }
    ));
    assert_eq!(y, [Jet::constant(7.0)]);
}
