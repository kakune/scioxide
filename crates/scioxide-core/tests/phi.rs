//! Independent real and complex Kummer M references, rounded to the destination.
#![allow(clippy::unwrap_used)]
use scioxide_core::{
    Complex, DomainReason, InvalidInputReason, RealScalar, SciOxideErrorKind, SciOxideErrorView,
    argument, ln_ratio, phi_function,
};

fn check<S: RealScalar>(width: usize, decode: impl Fn(u64) -> S, bits: impl Fn(S) -> u64) {
    let mut seen = [false; 7];
    for row in include_str!("data/phi.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let mut fields = row.split_whitespace();
        if fields.next().unwrap().parse::<usize>().unwrap() != width {
            continue;
        }
        let k = fields.next().unwrap().parse::<usize>().unwrap();
        let mut read = || decode(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let z = Complex::new(read(), read());
        let reference = Complex::new(read(), read());
        if z.im == S::ZERO {
            let actual = phi_function(k, z.re).unwrap();
            let distance = bits(actual).abs_diff(bits(reference.re));
            seen[k] = true;
            assert!(distance <= 3, "{row}: {distance} ulps");
        }
        let actual = phi_function(k, z).unwrap();
        let scale = reference.re.abs().max(reference.im.abs());
        let error = (actual - reference).norm().into_f64()
            / (S::EPSILON * scale)
                .max(S::ZERO.next_after(S::ONE))
                .into_f64();
        assert!(error <= 4.0, "{row}: {error} eps");
    }
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn phi_reference_grid() {
    check(
        32,
        |bits| f32::from_bits(bits as u32),
        |x| x.to_bits().into(),
    );
    check(64, f64::from_bits, f64::to_bits);
}

#[test]
fn checked_errors_and_large_exponents() {
    for k in [7, usize::MAX] {
        assert!(matches!(phi_function(k, 0.0_f64).unwrap_err().view(),
            SciOxideErrorView::InvalidInput {argument, reason: InvalidInputReason::OutOfRange, ..}
            if argument==argument!("k")));
    }
    assert_eq!(
        phi_function(3, f64::NAN).unwrap_err().kind(),
        SciOxideErrorKind::NonFinite
    );
    assert_eq!(
        phi_function(2, 100.0_f32).unwrap_err().kind(),
        SciOxideErrorKind::NumericalInstability
    );
    assert!(phi_function(2, 720.0_f64).unwrap().is_finite());
    for k in 0..=6 {
        let z = Complex::new(1e-9_f64, -1e-12);
        let value = phi_function(k, z).unwrap();
        assert_eq!(phi_function(k, z.conj()).unwrap(), value.conj());
        let factorial = (1..=k).product::<usize>() as f64;
        let expected_imag = z.im / (factorial * (k + 1) as f64);
        assert!((value.im - expected_imag).abs() < expected_imag.abs() * 2e-9);
    }
    assert!(
        phi_function(2, Complex::new(720.0_f64, 0.25))
            .unwrap()
            .re
            .is_finite()
    );
    assert_eq!(phi_function(2, -f64::MAX).unwrap(), 1.0 / f64::MAX);
}
#[test]
fn ratios() {
    for b in [f64::MIN_POSITIVE, 1.0, 3.0, 1e300] {
        for a in [b.next_down(), b, b.next_up()] {
            let expected = ((a - b) / b).ln_1p();
            assert!(
                ln_ratio(a, b)
                    .unwrap()
                    .to_bits()
                    .abs_diff(expected.to_bits())
                    <= 2
            );
        }
        for c in [b * 0.5, b * 2.0] {
            for a in [c.next_down(), c, c.next_up()] {
                assert!((ln_ratio(a, b).unwrap() - (a / b).ln()).abs() <= 2.0 * f64::EPSILON);
            }
        }
    }
    for (a, b) in [
        (f64::MAX, f64::MIN_POSITIVE),
        (f64::from_bits(1), 1.0),
        (1.0, f64::MAX),
        (f64::MIN_POSITIVE, f64::MAX),
    ] {
        assert!((ln_ratio(a, b).unwrap() - (a.ln() - b.ln())).abs() < 4e-13);
    }
    assert_eq!(
        ln_ratio(f32::from_bits(1), f32::from_bits(2)).unwrap(),
        -core::f32::consts::LN_2
    );
    for x in [-1.0, 0.0, -0.0] {
        for (a, b, offender) in [(1.0_f64, x, argument!("b")), (x, 1.0, argument!("a"))] {
            assert!(matches!(ln_ratio(a,b).unwrap_err().view(),
                SciOxideErrorView::DomainError{argument,reason:DomainReason::OutsideDomain,..}
                if argument==offender));
        }
    }
    assert_eq!(
        ln_ratio(f32::INFINITY, 1.0).unwrap_err().kind(),
        SciOxideErrorKind::NonFinite
    );
}

#[test]
fn batch_matches_scalar_in_every_row() {
    use scioxide_core::backend::{real_phi_batch, real_phi_with_derivatives};
    fn check_batch<S: RealScalar, const W: usize>(input: [S; W]) {
        for k in 0..=7 {
            let [v] = real_phi_batch(k, input);
            let [p, d] = real_phi_batch(k, input);
            let [q, e, dd] = real_phi_batch(k, input);
            for (i, &x) in input.iter().enumerate() {
                let [a, b, c] = real_phi_with_derivatives(k, x).unwrap_or([S::NAN; 3]);
                for (actual, expected) in [
                    (v[i], a),
                    (p[i], a),
                    (q[i], a),
                    (d[i], b),
                    (e[i], b),
                    (dd[i], c),
                ] {
                    assert!(
                        (actual.is_nan() && expected.is_nan())
                            || actual.into_f64().to_bits() == expected.into_f64().to_bits(),
                        "k={k}, lane={i}, x={x:?}"
                    );
                }
            }
        }
    }
    for input in [
        [0., -0., 0.125, -0.125, 1e-12, -1e-12, 0.1, -0.1],
        [0., -0.125, 0.25, 0.49, -0.45, 1e-30, 0.125, -0.2],
        [0., -1., 1., -0.125, 0.125, 0.5, -0.5, 0.75],
        [-16., -8., -3., 0., 710., f64::NAN, f64::INFINITY, -1e30],
    ] {
        check_batch(input);
        check_batch(input.map(|x| x as f32));
    }
    check_batch::<f64, 0>([]);
}
