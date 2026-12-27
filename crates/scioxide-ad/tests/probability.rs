//! Analytic and high-precision checks of the probability rules.
#![allow(clippy::unwrap_used)]
use scioxide_ad::{
    Dual, Jet, Lanes, MultiDual, NonFinitePolicy, Real, Tape, TapeOptions, bivariate_normal_cdf,
    grad, hessian, hvp, normal_copula_cdf, normal_interval,
};

fn unary<R: Real>(x: R) -> [R; 5] {
    [
        x.erf(),
        x.erfc(),
        x.erfcinv(),
        x.normal_cdf(),
        x.normal_quantile(),
    ]
}

// The inputs have modest condition numbers. Allow 32 rounding units for
// evaluating an inverse followed by the density and two chain products.
fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 32.0 * f64::EPSILON * y.abs(), "{x} vs {y}");
}

#[test]
fn unary_modes_agree_with_independent_derivatives() {
    // mpmath 1.3.0, 100 decimal digits, diff at 1/4 through order two.
    // Inverses use erfinv(1−x) and √2 erfinv(2x−1).
    let expected = [
        [0.27632639016823696, 1.0600141293761143, -0.5300070646880571],
        [0.7236736098317631, -1.0600141293761143, 0.5300070646880571],
        [0.8134198475976185, -1.7174997693674523, 4.798860611815591],
        [0.5987063256829237, 0.3866681168028492, -0.0966670292007123],
        [-0.6744897501960817, 3.1468650805610925, -6.679310007532782],
    ];
    let x = 0.25;
    let dual = unary(Dual::variable(x));
    let second = unary(Dual::variable(Dual::variable(x)));
    let third = unary(Dual::variable(Dual::variable(Dual::variable(x))));
    let jet = unary(Jet::<_, 4>::variable(x));
    let lanes = unary(Jet::<_, 4>::variable(Lanes::<f64, 4>::splat(x)));
    for (i, [y, d, dd]) in expected.into_iter().enumerate() {
        close(dual[i].value(), y);
        close(dual[i].derivative(), d);
        close(second[i].derivative().derivative(), dd);
        assert!(third[i].derivative().derivative().derivative().is_nan());
        let [v, c1, c2, c3] = jet[i].coefficients();
        close(v, y);
        close(c1, d);
        close(2.0 * c2, dd);
        assert!(c3.is_nan());
        let [v, c1, c2, c3] = lanes[i].coefficients();
        close(v.to_array()[0], y);
        close(c1.to_array()[1], d);
        close(2.0 * c2.to_array()[2], dd);
        assert!(c3.to_array()[3].is_nan());
        let gradient = grad(|xs| Ok(unary(xs[0])[i]), &[x]).unwrap();
        let curvature = hessian(|xs| Ok(unary(xs[0])[i]), &[x]).unwrap();
        let mixed = grad(|xs| Ok(unary(Dual::variable(xs[0]))[i].derivative()), &[x]).unwrap();
        close(gradient.as_slice()[0], d);
        close(curvature.as_slice()[0], dd);
        close(mixed.as_slice()[0], dd);
    }
}

#[test]
fn inverse_endpoints_and_invalid_lanes() {
    assert_eq!(Real::normal_quantile(0.5_f64).to_bits(), 0);
    assert_eq!(
        Dual::variable(0.5_f32).normal_quantile().value().to_bits(),
        0
    );
    let p = Lanes::from_array([0.0_f32, 0.25, 1.0, 1.25]);
    let [q, d, dd] = Jet::<_, 3>::variable(p)
        .normal_quantile()
        .coefficients()
        .map(Lanes::to_array);
    assert_eq!(q[0], f32::NEG_INFINITY);
    assert_eq!(q[2], f32::INFINITY);
    assert!(q[3].is_nan());
    assert_eq!(q[1], -0.674_489_74);
    assert_eq!(d[1], 3.146_865_1);
    for i in [0, 2, 3] {
        assert!(d[i].is_nan() && dd[i].is_nan());
    }
    let y = Lanes::from_array([0.0_f64, 2.0, -0.25, f64::NAN]);
    let [v, d, dd] = Jet::<_, 3>::variable(y)
        .erfcinv()
        .coefficients()
        .map(Lanes::to_array);
    assert_eq!(v[0], f64::INFINITY);
    assert_eq!(v[1], f64::NEG_INFINITY);
    assert!(v[2].is_nan() && v[3].is_nan());
    assert!(d.into_iter().chain(dd).all(f64::is_nan));
    let x = 1e-22;
    close(Real::erf(x), x * core::f64::consts::FRAC_2_SQRT_PI);
    assert!(Real::erf(-0.0_f64).is_sign_negative());
}

#[test]
fn interval_hessian_retains_both_diagonals() {
    // mpmath 1.3.0, 110 decimal digits at exact binary64 inputs.
    // For a = m−h, b = m+h the diagonal is aφ(a)−bφ(b), the mixed
    // partial −aφ(a)−bφ(b). Round only after forming these differences.
    let tiny = 2.0_f64.powi(-60);
    for (m, h, diagonal, mixed) in [
        (0.5, tiny, -4.58051990561607e-19, -0.35206532676429947),
        (0.5, 1e-16, -5.280979901464492e-17, -0.35206532676429947),
        (2., tiny, 2.809781913033149e-19, -0.2159638660527522),
        (2., 1e-16, 3.239457990791283e-17, -0.2159638660527522),
        (8., tiny, 5.5215047510344435e-31, -8.083633733659027e-14),
        (8., 1e-16, 6.365861565256484e-29, -8.083633733659027e-14),
    ] {
        let matrix = hessian(|x| Ok(normal_interval(x[0], x[1])), &[m, h]).unwrap();
        for (&actual, expected) in matrix
            .as_slice()
            .iter()
            .zip([diagonal, mixed, mixed, diagonal])
        {
            close(actual, expected);
        }
        let w = Dual::variable(Dual::variable(h));
        close(
            normal_interval(Dual::constant(m), w)
                .derivative()
                .derivative(),
            diagonal,
        );
    }
    // The tangent of m·h overflows although both endpoint densities vanish.
    for m in [f64::MAX, -f64::MAX] {
        let product = hvp(|x| Ok(normal_interval(x[0], x[1])), &[m, 0.], &[0., 2.]).unwrap();
        assert_eq!(product.as_slice(), &[0., 0.]);
    }
}

#[test]
fn interval_limits_and_invalid_lanes() {
    let inf = f64::INFINITY;
    for (m, h, expected) in [
        (inf, 0.5, 0.),
        (-inf, 0.5, 0.),
        (1., inf, 1.),
        (-inf, 0., 0.),
    ] {
        let [x, y] = MultiDual::variables([m, h]);
        let p = normal_interval(x, y);
        assert_eq!(p.value(), expected);
        assert_eq!(p.gradient(), [0.; 2]);
        let g = grad(|v| Ok(normal_interval(v[0], v[1])), &[m, h]).unwrap();
        assert_eq!(g.as_slice(), &[0.; 2]);
    }
    for (m, h) in [
        (inf, inf),
        (-inf, inf),
        (inf, -1.),
        (0., -inf),
        (f64::NAN, inf),
        (inf, f64::NAN),
    ] {
        let p = normal_interval(Dual::variable(m), Dual::constant(h));
        assert!(p.value().is_nan() && p.derivative().is_nan());
        let g = grad(|v| Ok(normal_interval(v[0], v[1])), &[m, h]).unwrap();
        assert!(g.as_slice().iter().all(|x| x.is_nan()));
    }
    let m = Lanes::from_array([2., 40., f64::MAX, inf, 1., -inf, 1., 2.]);
    let h = Lanes::from_array([1e-16, 40., 0., 0.5, inf, inf, -1., 0.25]);
    let [x, y] = MultiDual::variables([m, h]);
    let p = normal_interval(x, y);
    for (i, (m, h)) in m.to_array().into_iter().zip(h.to_array()).enumerate() {
        let [x, y] = MultiDual::variables([m, h]);
        let scalar = normal_interval(x, y);
        for (row, expected) in p.gradient().into_iter().zip(scalar.gradient()) {
            let actual = row.to_array()[i];
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                close(actual, expected);
            }
        }
    }
}

#[test]
fn narrow_interval_keeps_width_and_mixed_derivatives() {
    let h = 2.0_f64.powi(-60);
    let [m, w] = MultiDual::variables([1., h]);
    let p = normal_interval(m, w);
    let phi = 0.241_970_724_519_143_37;
    close(p.value(), 2. * h * phi);
    close(p.gradient()[0], -2. * h * phi);
    close(p.gradient()[1], 2. * phi);
    let deriv = grad(|x| Ok(normal_interval(x[0], x[1])), &[1., h]).unwrap();
    close(deriv.as_slice()[0], -2. * h * phi);
    let hess = hessian(|x| Ok(normal_interval(x[0], x[1])), &[1., h]).unwrap();
    for &i in &[1, 2] {
        close(hess.as_slice()[i], -2. * phi);
    }
    let [m, w] = MultiDual::variables([1., 0.]);
    assert_eq!(normal_interval(m, w).gradient()[0], 0.);
    close(normal_interval(m, w).gradient()[1], 2. * phi);
    let jet = normal_interval(Jet::<_, 3>::constant(1.), Jet::variable(h));
    close(jet.coefficients()[1], 2. * phi);
    assert!(jet.coefficients()[2].is_nan());
    let w = Dual::variable(Lanes::from_array([h, 1., -1., f64::NAN]));
    let out = normal_interval(Dual::constant(1.), w);
    let g = out.derivative().to_array();
    close(g[0], 2. * phi);
    assert!(g[1].is_finite() && g[2].is_nan() && g[3].is_nan());
}

#[test]
fn bivariate_partials_and_hessian() {
    // At x=y=0 the value is 1/4 + asin(ρ)/(2π).
    let r = 0.5_f64;
    let joint = 1.0 / (core::f64::consts::TAU * (1. - r * r).sqrt());
    let slope = 0.5 / core::f64::consts::TAU.sqrt();
    let point = [0., 0., r];
    let g = grad(|x| Ok(bivariate_normal_cdf(x[0], x[1], x[2])), &point).unwrap();
    let h = hessian(|x| Ok(bivariate_normal_cdf(x[0], x[1], x[2])), &point).unwrap();
    for (&a, b) in g.as_slice().iter().zip([slope, slope, joint]) {
        close(a, b);
    }
    for (&a, b) in h.as_slice().iter().zip([
        -r * joint,
        joint,
        0.,
        joint,
        -r * joint,
        0.,
        0.,
        0.,
        r * joint / (1. - r * r),
    ]) {
        close(a, b);
    }
    let t = Jet::<f64, 3>::variable(r);
    let [p, d, dd] = bivariate_normal_cdf(Jet::zero(), Jet::zero(), t).coefficients();
    close(p, 1. / 3.);
    close(d, joint);
    assert!(dd.is_nan());
}

#[test]
fn singular_and_regular_correlations_can_share_a_pack() {
    let (x, y, r) = (
        Lanes::from_array([0., 0., 0., 0., 0., 0., 0., 0.]),
        Lanes::from_array([1., -1., 1., -1., 0., 0., 0., 1.]),
        Lanes::from_array([1., 1., -1., -1., 1., -1., 0., 1.1_f64]),
    );
    let [x, y, r] = MultiDual::variables([x, y, r]);
    let p = bivariate_normal_cdf(x, y, r);
    let [dx, dy, dr] = p.gradient().map(Lanes::to_array);
    let phi = 0.398_942_280_401_432_7;
    close(dx[0], phi);
    assert_eq!(dy[0], 0.);
    assert_eq!(dx[1], 0.);
    close(dy[1], 0.241_970_724_519_143_37);
    close(dx[2], phi);
    close(dy[2], 0.241_970_724_519_143_37);
    assert_eq!((dx[3], dy[3]), (0., 0.));
    for i in [4, 5, 7] {
        assert!(dx[i].is_nan() && dy[i].is_nan());
    }
    assert!(dr[..6].iter().all(|v| v.is_nan()) && dr[7].is_nan());
    close(dx[6], phi * 0.5);
    close(dy[6], phi * 0.5);
    close(dr[6], 1. / core::f64::consts::TAU);
    assert!(p.value().to_array()[7].is_nan());
}

// mpmath 1.3.0, 100 decimal digits, exact binary64 inputs. All nonzero
// references here are normal. Allow 8ε for the compensated exponent,
// normalization, and the products or sums in the derivative.
fn close_tail(actual: f64, reference: f64) {
    assert!(
        (actual - reference).abs() <= 8.0 * f64::EPSILON * reference.abs(),
        "{actual:e} vs {reference:e}"
    );
}

#[test]
fn compensated_density_and_forward_slopes_in_the_tails() {
    // φ(x) = exp(−x²/2)/√(2π). The nonintegers exercise rounding of x².
    for (x, phi) in [
        (0.0, 0.3989422804014327),
        (5.0, 1.4867195147342977e-6),
        (5.1, 8.972435162383345e-7),
        (8.05, 3.382407931778651e-15),
        (20.0, 5.520948362159764e-88),
        (20.1, 7.434525389680312e-89),
        (28.53, 7.104710535310805e-178),
        (30.1, 7.300259384280611e-198),
        (36.6, 5.23783696963577e-292),
        (37.0_f64.next_down(), 2.120006551525163e-298),
        (37.0, 2.1200065515246056e-298),
    ] {
        for t in [x, -x] {
            let z = Dual::variable(t);
            close_tail(z.normal_cdf().derivative(), phi);
            close_tail(z.normal_pdf().value(), phi);
            close_tail(z.normal_pdf().derivative(), -t * phi);
            let g = grad(|x| Ok(x[0].normal_pdf()), &[t]).unwrap();
            close_tail(g.as_slice()[0], -t * phi);
        }
        let z = Dual::variable(Lanes::from_array([x, -x, f64::INFINITY, f64::NAN]));
        for row in [z.normal_pdf().value(), z.normal_cdf().derivative()] {
            let [a, b, c, d] = row.to_array();
            close_tail(a, phi);
            close_tail(b, phi);
            assert_eq!(c, 0.0);
            assert!(d.is_nan());
        }
    }
    // 2 exp(−x²)/√π.
    let x = Dual::variable(20.1_f64);
    close_tail(x.erf().derivative(), 3.9186946644591955e-176);
    close_tail(x.erfc().derivative(), -3.9186946644591955e-176);
}

#[test]
fn inverse_tail_derivatives_cancel_the_forward_exponent() {
    // Both factors use the same rounded inverse argument. Its error
    // cancels in the product, even for a very large inverse slope.
    for p in [1e-250, 1e-150, 1e-50, f64::EPSILON] {
        let x = Dual::variable(p);
        close_tail(x.normal_quantile().normal_cdf().derivative(), 1.0);
        close_tail(x.erfcinv().erfc().derivative(), 1.0);
    }
    let p = Dual::variable(f64::from_bits(1));
    assert_eq!(p.normal_quantile().derivative(), f64::INFINITY);
    assert_eq!(p.erfcinv().derivative(), f64::NEG_INFINITY);
}

#[test]
fn binary32_density_corrects_the_square_at_lane_precision() {
    // mpmath 1.3.0 at 100 digits, rounded once from the exact binary32
    // inputs. Use the same 8ε allowance in the destination precision.
    let x = Dual::variable(Lanes::from_array([8.05_f32, -10.1]));
    let expected = [3.382_402_7e-15, 2.816_555_6e-23];
    for (p, reference) in x.normal_pdf().value().to_array().into_iter().zip(expected) {
        assert!((p - reference).abs() <= 8.0 * f32::EPSILON * reference);
    }
    let [m, h] = MultiDual::variables([8.0_f32, 0.05]);
    let [dm, dh] = normal_interval(m, h).gradient();
    assert!((dm / -4.145_279_3e-15 - 1.).abs() <= 8.0 * f32::EPSILON);
    assert!((dh / 1.091_009_5e-14 - 1.).abs() <= 8.0 * f32::EPSILON);
}

#[test]
fn density_propagates_higher_orders_and_saturates() {
    let x = 0.25_f64;
    let phi = 0.3866681168028492;
    let third = (3.0 - x * x) * x * phi;
    let v = Dual::variable(Dual::variable(Dual::variable(x)));
    close(v.normal_pdf().derivative().derivative().derivative(), third);
    let [v, d, dd, ddd] = Jet::<_, 4>::variable(x).normal_pdf().coefficients();
    close(v, phi);
    close(d, -x * phi);
    close(dd * 2.0, (x * x - 1.0) * phi);
    close(ddd * 6.0, third);
    for t in [f64::NEG_INFINITY, f64::INFINITY, -f64::MAX, f64::MAX] {
        assert_eq!(
            Jet::<_, 4>::variable(t).normal_pdf().coefficients(),
            [0.; 4]
        );
        let g = grad(|x| Ok(x[0].normal_pdf()), &[t]).unwrap();
        assert_eq!(g.as_slice(), &[0.]);
    }
    for x in [f64::NEG_INFINITY, f64::INFINITY] {
        let z = Jet::<_, 3>::variable(x);
        let [e, c, p] = if x < 0. { [-1., 2., 0.] } else { [1., 0., 1.] };
        assert_eq!(z.erf().coefficients(), [e, 0., 0.]);
        assert_eq!(z.erfc().coefficients(), [c, 0., 0.]);
        assert_eq!(z.normal_cdf().coefficients(), [p, 0., 0.]);
    }
}

#[test]
fn interval_partials_retain_tail_and_endpoint_precision() {
    // High-precision difference and sum of φ(m+h) and φ(m−h) before
    // rounding either endpoint. The smallest h disappears in both sums.
    let tiny = 2.0_f64.powi(-60);
    for (m, h, dm, dh) in [
        (8., tiny, -7.011434604488181e-32, 1.0104542167073784e-14),
        (8., 1e-8, -8.0836337336590365e-22, 1.0104542167073817e-14),
        (8., 0.05, -4.145279357252319e-15, 1.091009522080966e-14),
        (8., 1.3, -7.131328117391499e-11, 7.13132813060066e-11),
        (30., tiny, -7.669105636368901e-213, 2.947292269757095e-196),
        (30., 1e-8, -8.841876809271418e-203, 2.9472922697572273e-196),
        (30., 0.05, -6.267769267833097e-196, 6.924577540302305e-196),
        (30., 1.3, -5.481496818489505e-180, 5.481496818489505e-180),
        (30., 10.1, -4.059113326509946e-87, 4.059113326509946e-87),
    ] {
        let [x, y] = MultiDual::variables([m, h]);
        let [a, b] = normal_interval(x, y).gradient();
        close_tail(a, dm);
        close_tail(b, dh);
        let g = grad(|x| Ok(normal_interval(x[0], x[1])), &[m, h]).unwrap();
        close_tail(g.as_slice()[0], dm);
        close_tail(g.as_slice()[1], dh);
        let m = Dual::variable(Lanes::from_array([m, -m]));
        let h = Dual::new(Lanes::splat(h), Lanes::zero());
        let [a, b] = normal_interval(m, h).derivative().to_array();
        close_tail(a, dm);
        close_tail(b, -dm);
    }
}

fn joint_quantiles<R: Real>(u: R, v: R, rho: R) -> R {
    bivariate_normal_cdf(u.normal_quantile(), v.normal_quantile(), rho)
}

#[test]
fn quantile_composition_preserves_endpoint_values_and_gradients() {
    // mpmath 1.3.0 at 100 digits for u = v = 0.2: integrate the conditional
    // CDF against the marginal, then evaluate the two analytic partials
    // (conditional CDF for either probability and joint density for ρ).
    for (rho, joint, du, dr) in [
        (
            -0.5,
            0.008437779103307194,
            0.07245738807133167,
            0.04457025227754972,
        ),
        (0.0, 0.04000000000000001, 0.2, 0.078378676878428),
        (
            0.5,
            0.08715056666457005,
            0.3135154018741715,
            0.11460617832712439,
        ),
    ] {
        for u in [0., 0.2, 1.] {
            for v in [0., 0.2, 1.] {
                let (value, gradient) = match (u, v) {
                    (0.2, 0.2) => (joint, [du, du, dr]),
                    (1., 0.2) => (v, [0., 1., 0.]),
                    (0.2, 1.) => (u, [1., 0., 0.]),
                    _ => (u * v, [0.; 3]),
                };
                let point = [u, v, rho];
                let [x, y, r] = MultiDual::variables(point);
                let p = joint_quantiles(x, y, r);
                let direct = normal_copula_cdf(x, y, r);
                assert!((direct.value() - value).abs() <= 1e-15);
                for (slope, expected) in direct.gradient().into_iter().zip(gradient) {
                    close(slope, expected);
                }
                let (q, g) =
                    scioxide_ad::value_and_grad(|z| Ok(joint_quantiles(z[0], z[1], z[2])), &point)
                        .unwrap();
                assert_eq!(p.value(), q);
                assert!((q - value).abs() <= 1e-15);
                for ((a, &b), expected) in p.gradient().into_iter().zip(g.as_slice()).zip(gradient)
                {
                    close(a, expected);
                    close(b, expected);
                }
            }
        }
    }
}

#[test]
fn endpoint_products_follow_the_derivative_mode() {
    let u = Dual::variable(0.0);
    let f = joint_quantiles(u, Dual::constant(0.2), Dual::constant(0.5));
    assert_eq!((f.value(), f.derivative()), (0.0, 0.0));
    // The quantile slope is NaN. Jet uses the IEEE product even for
    // a vanishing partial, while Dual uses the absolute-zero product.
    let u = Jet::<_, 3>::variable(0.0);
    let j = joint_quantiles(u, Jet::constant(0.2), Jet::constant(0.5));
    let [p, d, dd] = j.coefficients();
    assert_eq!(p, 0.0);
    assert!(d.is_nan() && dd.is_nan());
}

#[test]
fn infinite_thresholds_keep_singularities_and_invalid_lanes_local() {
    let inf = f64::INFINITY;
    let x = Lanes::from_array([inf, -inf, inf, inf, 41., inf, -inf, f64::NAN]);
    let y = Lanes::from_array([0., 0., inf, -inf, 42., 0., 0., inf]);
    let r = Lanes::from_array([0.5, -0.5, 1., -1., 1., 1., 1.1, 0.]);
    let [x, y, r] = MultiDual::variables([x, y, r]);
    let p = bivariate_normal_cdf(x, y, r);
    let [dx, dy, dr] = p.gradient().map(Lanes::to_array);
    let values = p.value().to_array();
    assert_eq!(&values[..6], &[0.5, 0., 1., 0., 1., 0.5]);
    assert_eq!([dx[0], dr[0], dx[1], dy[1], dr[1]], [0.; 5]);
    assert_eq!([dx[4], dy[4], dx[5]], [0.; 3]);
    for i in [0, 5] {
        close(dy[i], 0.3989422804014327);
    }
    for i in [2, 3, 6, 7] {
        assert!(dx[i].is_nan() && dy[i].is_nan());
    }
    assert!(dr[2..].iter().all(|x| x.is_nan()));
    assert!(values[6..].iter().all(|x| x.is_nan()));
    for r in [f64::NAN, inf, -inf] {
        assert!(bivariate_normal_cdf(-inf, inf, r).is_nan());
    }
}

#[test]
fn copula_hessian_and_mixed_modes() {
    // mpmath 1.3.0 at 420 digits. The six independent entries are in
    // the upper triangle, row by row, from differentiating the conditional CDFs.
    for (point, slopes, [uu, uv, ur, vv, vr, rr]) in [
        (
            [0.25, 0.625, 0.5],
            [0.7755798637728242, 0.1678239001163589, 0.10988799435141582],
            [
                -0.5440972084199518,
                0.9119383726795621,
                0.38444472856906897,
                -0.38211535673032154,
                -0.25342724280597606,
                -0.03357834548842197,
            ],
        ),
        (
            [0.2, 0.7, -0.875],
            [0.3307139339599163, 0.2145747335248566, 0.2096070583822679],
            [
                2.3400009210280874,
                2.1533343775564804,
                1.2227408931710662,
                1.5171308006695783,
                0.5453458627242201,
                -0.4728659758955757,
            ],
        ),
    ] {
        let g = grad(|x| Ok(normal_copula_cdf(x[0], x[1], x[2])), &point).unwrap();
        for (&actual, expected) in g.as_slice().iter().zip(slopes) {
            close(actual, expected);
        }
        let h = hessian(|x| Ok(normal_copula_cdf(x[0], x[1], x[2])), &point).unwrap();
        for (&actual, expected) in h
            .as_slice()
            .iter()
            .zip([uu, uv, ur, uv, vv, vr, ur, vr, rr])
        {
            close(actual, expected);
        }
        let mixed = grad(
            |x| {
                let [u, v, r] = [x[0], x[1], x[2]];
                Ok(normal_copula_cdf(Dual::variable(u), Dual::lift(v), Dual::lift(r)).derivative())
            },
            &point,
        )
        .unwrap();
        for (&actual, expected) in mixed.as_slice().iter().zip([uu, uv, ur]) {
            close(actual, expected);
        }
    }
}

#[test]
fn copula_tail_derivatives_avoid_reciprocal_density() {
    let options = TapeOptions::new().with_non_finite_policy(NonFinitePolicy::Error);
    let mut tape = Tape::<f64>::new(options);
    // Exact IEEE inputs at 420 digits. Quantile errors in exponents grow
    // as ε·a², where |a| < 39. Allow 8192ε for the density ratios.
    for (u, du, uu, uv) in [
        (
            1e-14,
            0.9999949981214445,
            -171723685.11904603,
            6.695360330029779e-5,
        ),
        (
            1e-24,
            0.9999999980512556,
            -661125352833901.8,
            3.412299548810162e-8,
        ),
        (1e-200, 1., -6.944985723813804e131, 1.0528181806107051e-66),
        (1e-315, 1., -2.768465407836466e208, 5.273142453912766e-105),
    ] {
        for v in [1., 0.5] {
            let point = [u, v, 0.5];
            let mut g = [0.; 3];
            let p = tape
                .gradient_into(
                    |x| Ok(normal_copula_cdf(x[0], x[1], x[2])),
                    &point,
                    &mut g,
                    scioxide_core::ExecutionContext::sequential(),
                )
                .unwrap();
            let h = hessian(|x| Ok(normal_copula_cdf(x[0], x[1], x[2])), &point).unwrap();
            let matrix = h.as_slice();
            assert!(matrix.iter().all(|x| x.is_finite()));
            if v == 1. {
                assert_eq!(p, u);
                assert_eq!(g, [1., 0., 0.]);
                assert_eq!(matrix, &[0.; 9]);
            } else {
                close(g[0], du);
                for (actual, expected) in [(matrix[0], uu), (matrix[1], uv), (matrix[3], uv)] {
                    assert!((actual / expected - 1.).abs() <= 8192. * f64::EPSILON);
                }
            }
        }
    }
    let second = |r| {
        let u = Dual::variable(Dual::variable(1e-315_f64));
        normal_copula_cdf(u, Dual::constant(0.5), Dual::constant(r))
            .derivative()
            .derivative()
    };
    assert_eq!(second(0.), 0.);
    assert!((second(1e-315) / -0.010500248866134118 - 1.).abs() <= 8192. * f64::EPSILON);
    let u = Dual::variable(Dual::variable(1e-40_f32));
    let p = normal_copula_cdf(u, Dual::constant(0.5), Dual::constant(0.5));
    assert_eq!(p.derivative().value(), 1.);
    // At |a| ≈ 13.3 the binary32 exponent amplifies rounding by a².
    assert!((p.derivative().derivative() / -2.576107e25 - 1.).abs() <= 512. * f32::EPSILON);
}

#[test]
fn copula_endpoints_and_singular_lanes() {
    for u in [0., 0.25, 1.] {
        for v in [0., 1.] {
            let x = Jet::<f64, 3>::variable(u);
            let y = Jet::constant(v);
            let r = Jet::constant(0.5);
            for p in [normal_copula_cdf(x, y, r), normal_copula_cdf(y, x, r)] {
                let [value, first, second] = p.coefficients();
                assert_eq!(value, u * v);
                assert_eq!(first, if u == 0.25 { v } else { 0. });
                assert!(second.is_nan());
            }
        }
    }
    let [u, v, r] = MultiDual::variables([
        Lanes::from_array([0.2_f64, 0.25, 0.25, 0.75, 0.25, 0.5, 1e-315, 1.1]),
        Lanes::from_array([0.8, 0.75, 0.5, 0.25, 0.25, 0.5, 1., 0.]),
        Lanes::from_array([-1., -1., -1., 1., 1., 0.5, 0., 0.]),
    ]);
    let p = normal_copula_cdf(u, v, r);
    let [du, dv, dr] = p.gradient().map(Lanes::to_array);
    assert_eq!(p.value().to_array()[0], 2.0_f64.powi(-54));
    assert_eq!(
        [du[0], dv[0], du[2], dv[2], du[3], dv[3]],
        [1., 1., 0., 0., 0., 1.]
    );
    for i in [1, 4, 7] {
        assert!(du[i].is_nan() && dv[i].is_nan());
    }
    assert!(dr[..5].iter().all(|x| x.is_nan()));
    assert_eq!([du[5], dv[5], du[6], dv[6], dr[6]], [0.5, 0.5, 1., 0., 0.]);
    close(dr[5], 0.18377629847393068);
    assert!(p.value().to_array()[7].is_nan() && dr[7].is_nan());
}

#[test]
fn copula_curvature_in_mixed_lanes() {
    // At the two medians s = t = 0, hence Cᵤᵤ = −ρ/w. A neighboring
    // inverse endpoint or singular correlation must not affect this lane.
    let near = 1.0_f64.next_down();
    let u = Lanes::from_array([0.5, 0.5, 1e-315, 0.5, 1e-315, 0., 0.5, 0.5]);
    let v = Lanes::from_array([0.5, 0.5, 0.5, 0.5, 1., 0.5, 0.1, 0.5]);
    let rho = Lanes::from_array([near, -near, 0.5, 0., 0.5, 0.5, 1., f64::NAN]);
    let p = normal_copula_cdf(
        Dual::variable(Dual::variable(u)),
        Dual::lift(Dual::lift(v)),
        Dual::lift(Dual::lift(rho)),
    );
    let uu = p.derivative().derivative().to_array();
    let w = ((1. - near) * (1. + near)).sqrt();
    close(uu[0], -near / w);
    close(uu[1], near / w);
    assert!((uu[2] / -2.768465407836466e208 - 1.).abs() <= 8192. * f64::EPSILON);
    assert_eq!(&uu[3..7], &[0.; 4]);
    assert!(p.value().value().to_array()[7].is_nan());
}
