#![allow(clippy::unwrap_used)]
mod support;
use scioxide_ad::{Dual, Jet, Lanes, Real, grad};
use scioxide_core::RealScalar;
use support::{decode, rows, ulps};

fn check<S: RealScalar>(width: usize) {
    let mut seen = [false; 7];
    for (row, fields) in rows(include_str!("data/phi.txt")) {
        if fields[0].parse::<usize>().unwrap() != width {
            continue;
        }
        let k = fields[1].parse::<usize>().unwrap();
        let x = decode::<S>(fields[2], width);
        let y = Dual::variable(Dual::variable(x)).phi_function(k);
        assert_eq!(
            y.value().value(),
            scioxide_core::phi_function(k, x).unwrap()
        );
        for (i, d) in [y.derivative().value(), y.derivative().derivative()]
            .into_iter()
            .enumerate()
        {
            let err = ulps(d, decode::<S>(fields[i + 3], width));
            seen[k] = true;
            assert!(err <= if k <= 3 { 4 } else { 6 }, "{row} {i}: {err}");
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn derivatives() {
    check::<f32>(32);
    check::<f64>(64);
    assert!(Dual::variable(0.0_f64).phi_function(7).value().is_nan());
    assert!(Jet::<f64, 4>::variable(0.0).phi_function(2).coefficients()[3].is_nan());
}
#[test]
fn logarithmic_partials_and_lanes() {
    let a = Lanes::from_array([2.0_f64, 0.0, 1.0, f64::MAX]);
    let b = Lanes::from_array([1.0, 1.0, -1.0, f64::MIN_POSITIVE]);
    let y = Dual::variable(a).ln_ratio(Dual::lift(b));
    let [ok, p, q, tail] = y.value().to_array();
    assert_eq!(ok, core::f64::consts::LN_2);
    assert!(p.is_nan() && q.is_nan() && tail.is_finite());
    assert_eq!(y.derivative().lane(0), Some(0.5));
    let g = grad(|v| Ok(v[0].ln_ratio(v[1])), &[2.0, 4.0]).unwrap();
    assert_eq!(g.as_slice(), [0.5, -0.25]);
    let x = Jet::<f64, 4>::variable(1.0);
    assert_eq!(x.ln_ratio(Jet::constant(1.0)), x.ln());
}
