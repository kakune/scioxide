//! Independent interval and bivariate probability oracles and publication contracts.
#![allow(clippy::unwrap_used, clippy::panic)]

use scioxide_core::{
    Budget, ConvergenceReason, DomainReason, NonFiniteOrigin, NumericalIssue, RealScalar,
    SciOxideErrorView, argument,
};
use scioxide_special::*;

fn check<S: RealScalar>(line: &str, decode: impl Fn(&str) -> S) {
    let mut fields = line.split('\t').skip(1);
    let name = fields.next().unwrap();
    let args: Vec<_> = fields.next().unwrap().split(',').map(&decode).collect();
    let expected = decode(fields.next().unwrap());
    let options = ProbabilityOptions::default();
    let report = match name {
        "normal_interval" => normal_interval_with_options(args[0], args[1], options),
        "normal_log_interval" => normal_log_interval_with_options(args[0], args[1], options),
        "bivariate_normal_cdf" => {
            bivariate_normal_cdf_with_options(args[0], args[1], args[2], options)
        }
        "normal_copula_cdf" => normal_copula_cdf_with_options(args[0], args[1], args[2], options),
        _ => panic!("unknown fixture entry {line}"),
    }
    .unwrap_or_else(|e| panic!("{line}: {e}"));
    let actual = report.try_value().unwrap();
    if expected.is_infinite() {
        assert_eq!(actual, expected);
        assert_eq!(report.termination(), SpecialFunctionTermination::Limit);
        return;
    }
    let ulp = (expected.abs().next_after(S::INFINITY) - expected.abs()).into_f64();
    let error = (actual - expected).abs().into_f64();
    let tolerance = match name {
        "bivariate_normal_cdf" | "normal_copula_cdf" => {
            1e-15 + if S::MANTISSA_DIGITS == 24 { ulp } else { 0.0 }
        }
        _ if S::MANTISSA_DIGITS == 24 => ulp,
        "normal_log_interval" => 16.0 * ulp,
        _ => 8.0 * ulp,
    };
    assert!(
        error <= tolerance,
        "{line} {args:?}: {actual:?} vs {expected:?}, {} ulps",
        error / ulp
    );
    let published = report.value().unwrap().absolute_error().into_f64();
    assert!(
        error <= published + 0.5 * ulp,
        "{line}: {error:e} vs {published:e}"
    );
}

#[test]
fn reference_grid() {
    for line in include_str!("data/probability_regions.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        if line.starts_with("f32") {
            check(line, |s| {
                f32::from_bits(u32::from_str_radix(s, 16).unwrap())
            });
        } else {
            check(line, |s| {
                f64::from_bits(u64::from_str_radix(s, 16).unwrap())
            });
        }
    }
}

#[test]
fn limits_and_extreme_scales() {
    let options = ProbabilityOptions::new(Budget::ONE);
    for h in [0., -0.] {
        let p = normal_interval_with_options(1.0_f64, h, options).unwrap();
        assert_eq!(p.termination(), SpecialFunctionTermination::Exact);
        assert_eq!(p.try_value().unwrap(), 0.0);
        assert_eq!(normal_log_interval(1.0, h).unwrap(), f64::NEG_INFINITY);
    }
    let p = normal_interval_with_options(30.0_f64, 1e-130, options).unwrap();
    assert_eq!(p.try_value().unwrap(), 0.0);
    assert_eq!(p.counts().iterations(), 1);
    assert!(p.scaled().is_some());
    assert_eq!(
        p.logarithmic().unwrap().value().log_magnitude(),
        Some(normal_log_interval(30., 1e-130).unwrap())
    );
    assert_eq!(normal_interval(f64::MAX, f64::MAX).unwrap(), 0.5);
    assert_eq!(normal_interval(f64::MAX, 1.0).unwrap(), 0.0);
    assert_eq!(normal_log_interval(1e10, 1e-10).unwrap(), -5e19);
    assert_eq!(
        normal_log_interval(0.0, f64::MAX).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(matches!(
        normal_log_interval(f64::MAX, 1.0).unwrap_err().view(),
        SciOxideErrorView::NumericalInstability {
            issue: NumericalIssue::Overflow,
            ..
        }
    ));
    let max = normal_log_interval_with_options(f32::MAX, 1.0, options).unwrap();
    assert_eq!(max.scalar_representation(), ScalarRepresentation::Overflow);
    assert!(normal_log_interval(f32::MAX, 1.0).is_err());
    assert_eq!(
        bivariate_normal_cdf(f64::MAX, 1.0, -1.0).unwrap(),
        normal_cdf(1.0).unwrap()
    );
    assert_eq!(bivariate_normal_cdf(-f64::MAX, 1.0, 0.99).unwrap(), 0.0);
}

#[test]
fn correlation_identities_and_budget() {
    for x in [-8., -0.5, 0., 1., 8.] {
        for y in [-4., 0., 1., 4.] {
            let px = normal_cdf(x).unwrap();
            assert_eq!(
                bivariate_normal_cdf(x, y, 0.0).unwrap(),
                px * normal_cdf(y).unwrap()
            );
            for r in [
                -1.,
                -1.0_f64.next_down(),
                -0.94,
                -0.7,
                0.3,
                0.99,
                1.0_f64.next_down(),
                1.,
            ] {
                let p = bivariate_normal_cdf(x, y, r).unwrap();
                assert!((0.0..=1.).contains(&p));
                assert!((p - bivariate_normal_cdf(y, x, r).unwrap()).abs() <= 1e-15);
                assert!((p + bivariate_normal_cdf(x, -y, -r).unwrap() - px).abs() <= 1e-15);
            }
        }
    }
    let f = |options| bivariate_normal_cdf_with_options(1.0_f64, 0.25, 0.95, options);
    let report = f(ProbabilityOptions::default()).unwrap();
    let n = report.counts().iterations();
    assert_eq!(
        f(ProbabilityOptions::new(Budget::try_from(n).unwrap())).unwrap(),
        report
    );
    let e = f(ProbabilityOptions::new(Budget::try_from(n - 1).unwrap())).unwrap_err();
    assert!(
        matches!(e.view(),SciOxideErrorView::ConvergenceFailure{reason:ConvergenceReason::IterationLimit,diagnostics,..} if diagnostics.counts().total().unwrap().iterations()==n-1)
    );
}

#[test]
fn copula_limits_and_frechet_bounds() {
    let one = ProbabilityOptions::new(Budget::ONE);
    let next = 1.0_f64.next_down();
    for u in [0., f64::from_bits(1), 1e-315, 1e-14, 0.2, 0.75, next, 1.] {
        for r in [-1., -next, -0.5, 0., 0.5, next, 1.] {
            for (v, exact) in [(0., 0.), (1., u)] {
                let report = normal_copula_cdf_with_options(u, v, r, one).unwrap();
                assert_eq!(report.try_value().unwrap(), exact);
                assert_eq!(report.counts().iterations(), 0);
                assert_eq!(report.termination(), SpecialFunctionTermination::Exact);
                assert_eq!(normal_copula_cdf(v, u, r).unwrap(), exact);
            }
            for v in [0.125, 0.5, 0.8, next] {
                let p = normal_copula_cdf(u, v, r).unwrap();
                assert_eq!(p, normal_copula_cdf(v, u, r).unwrap());
                assert!((normal_copula_cdf(u, v, -1.).unwrap()..=u.min(v)).contains(&p));
                if r == 1. {
                    assert_eq!(p, u.min(v));
                } else if r == 0. {
                    assert_eq!(p, u * v);
                }
            }
        }
    }
    // The exact binary64 inputs sum to 1 + 2⁻⁵⁴, which rounds to 1.
    let p = normal_copula_cdf_with_options(0.2, 0.8, -1., one).unwrap();
    assert_eq!(p.termination(), SpecialFunctionTermination::Exact);
    assert_eq!(p.try_value().unwrap(), 2.0_f64.powi(-54));
    assert_eq!(normal_copula_cdf(0.25, 0.75, -1.).unwrap(), 0.);
}

#[test]
fn copula_charges_quantiles_and_quadrature_once() {
    for (rho, units) in [(0., 1), (0.25, 8), (0.5, 14), (-0.9, 22), (0.99, 23)] {
        let f = |budget| {
            normal_copula_cdf_with_options(0.25_f64, 0.4, rho, ProbabilityOptions::new(budget))
        };
        let result = f(Budget::try_from(units).unwrap()).unwrap();
        assert_eq!(result.counts().iterations(), units);
        if units > 1 {
            let error = f(Budget::try_from(units - 1).unwrap()).unwrap_err();
            assert!(
                matches!(error.view(), SciOxideErrorView::ConvergenceFailure {
                reason: ConvergenceReason::IterationLimit, diagnostics, ..
            } if diagnostics.counts().total().unwrap().iterations() == units - 1)
            );
        }
    }
}

#[test]
fn invalid_inputs_have_typed_errors() {
    for (result, arg) in [
        (normal_copula_cdf(-0.1, 0., 1.), argument!("u")),
        (
            normal_copula_cdf(1., 1.0_f64.next_up(), -1.),
            argument!("v"),
        ),
        (
            normal_copula_cdf(0., 0., -1.0_f64.next_up()),
            argument!("rho"),
        ),
        (normal_interval(0.0_f64, -1.), argument!("half_width")),
        (
            normal_log_interval(1., 0.0_f64.next_down()),
            argument!("half_width"),
        ),
        (
            bivariate_normal_cdf(0., 0., 1.0_f64.next_up()),
            argument!("rho"),
        ),
        (
            bivariate_normal_cdf(0., 0., -1.0_f64.next_up()),
            argument!("rho"),
        ),
    ] {
        assert!(
            matches!(result.unwrap_err().view(),SciOxideErrorView::DomainError{argument,reason:DomainReason::OutsideDomain,..} if argument==arg)
        );
    }
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for result in [
            normal_interval(v, 0.),
            normal_log_interval(0., v),
            bivariate_normal_cdf(v, 0., 0.),
            bivariate_normal_cdf(0., v, 1.),
            bivariate_normal_cdf(0., 0., v),
            normal_copula_cdf(v, 0., 1.),
            normal_copula_cdf(1., v, 0.),
            normal_copula_cdf(0., 0., v),
        ] {
            assert!(matches!(
                result.unwrap_err().view(),
                SciOxideErrorView::NonFinite {
                    origin: NonFiniteOrigin::Input,
                    ..
                }
            ));
        }
    }
}
