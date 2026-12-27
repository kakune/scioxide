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
        "bivariate_normal_cdf" => 1e-15 + if S::MANTISSA_DIGITS == 24 { ulp } else { 0.0 },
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
fn invalid_inputs_have_typed_errors() {
    for (result, arg) in [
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
