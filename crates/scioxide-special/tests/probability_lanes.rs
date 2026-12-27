//! Independent binary64 references and fixed-width lane invariants.
#![allow(clippy::unwrap_used)]

use scioxide_special::backend::{
    lanes_erf, lanes_erfc, lanes_erfcinv, lanes_normal_cdf, lanes_normal_quantile,
};

fn decode(hex: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

#[test]
fn lane_accuracy_against_independent_references() {
    type Kernel = fn([f64; 1]) -> [f64; 1];
    let mut counts = [0; 5];
    for line in [
        include_str!("data/probability_normal.tsv"),
        include_str!("data/probability_normal_boundaries.tsv"),
        include_str!("data/erfc_reference.tsv"),
        include_str!("data/special_oracle.tsv"),
    ]
    .into_iter()
    .flat_map(str::lines)
    {
        let mut fields = line
            .trim_start_matches("extended\t")
            .trim_start_matches("quick\t")
            .split('\t');
        if fields.next() != Some("f64") {
            continue;
        }
        let (i, kernel, ulps): (usize, Kernel, u64) = match fields.next() {
            Some("erfc") => (0, lanes_erfc, 4),
            Some("erfcinv") => (1, lanes_erfcinv, 4),
            Some("normal_cdf") => (2, lanes_normal_cdf, 8),
            Some("normal_quantile") => (3, lanes_normal_quantile, 4),
            Some("erf") => (4, lanes_erf, 4),
            _ => continue,
        };
        let x = decode(fields.next().unwrap().trim_start_matches("f:"));
        let expected = decode(fields.next().unwrap());
        let [actual] = kernel([x]);
        counts[i] += 1;
        assert!(
            actual.to_bits().abs_diff(expected.to_bits()) <= ulps || actual == expected,
            "{line} at {x:e}: {actual:e} vs {expected:e}"
        );
    }
    assert!(counts.into_iter().all(|n| n > 1000), "{counts:?}");
}

fn independence<const W: usize>() {
    let values = [
        f64::NAN,
        0.5,
        0.02,
        30.0,
        -1.0,
        -0.0,
        1.75,
        f64::from_bits(1),
        1e-75,
        0.995,
        1e-16,
        1e-210,
        1.0,
        f64::INFINITY,
        -38.0,
        f64::NEG_INFINITY,
    ];
    for offset in 0..values.len() {
        let x: [f64; W] = core::array::from_fn(|i| values[(offset + i) % values.len()]);
        for (actual, expected) in [
            (lanes_erf(x), x.map(|v| lanes_erf([v])[0])),
            (lanes_erfc(x), x.map(|v| lanes_erfc([v])[0])),
            (lanes_erfcinv(x), x.map(|v| lanes_erfcinv([v])[0])),
            (lanes_normal_cdf(x), x.map(|v| lanes_normal_cdf([v])[0])),
            (
                lanes_normal_quantile(x),
                x.map(|v| lanes_normal_quantile([v])[0]),
            ),
        ] {
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
            }
        }
    }
}

#[test]
fn independent_of_neighbors_width_and_position() {
    independence::<1>();
    independence::<2>();
    independence::<4>();
    independence::<8>();
}

#[test]
fn domains_and_limits() {
    let inf = f64::INFINITY;
    let q = 2.0_f64.powi(-53);
    assert_eq!(lanes_erf([-inf, 0., inf]), [-1., 0., 1.]);
    let tiny = f64::from_bits(1);
    let x = [-tiny, -0.0, 0.0, tiny];
    assert_eq!(lanes_erf(x).map(f64::to_bits), x.map(f64::to_bits));
    assert_eq!(lanes_erfc([-inf, 0., inf]), [2., 1., 0.]);
    assert_eq!(lanes_normal_cdf([-inf, 0., inf]), [0., 0.5, 1.]);
    assert_eq!(lanes_erfcinv([0., 1., 2.]), [inf, 0., -inf]);
    assert_eq!(lanes_normal_quantile([0., 0.5, 1.]), [-inf, 0., inf]);
    assert_eq!(lanes_normal_quantile([-0.0]), [-inf]);
    assert_eq!(lanes_normal_quantile([0.5])[0].to_bits(), 0);
    assert_eq!(lanes_erfcinv([1.])[0].to_bits(), 0);
    let [l, r] = lanes_normal_quantile([q, 1.0 - q]);
    assert_eq!(l, -r);
    assert!(l.is_finite());
    for x in [f64::NAN, -inf, inf, 0.0_f64.next_down(), 2.0_f64.next_up()] {
        assert!(lanes_erfcinv([x])[0].is_nan());
        assert!(lanes_normal_quantile([x])[0].is_nan());
    }
    assert!(lanes_normal_quantile([1.0_f64.next_up()])[0].is_nan());
    assert!(lanes_erf([f64::NAN])[0].is_nan());
    assert!(lanes_erfc([f64::NAN])[0].is_nan());
    assert!(lanes_normal_cdf([f64::NAN])[0].is_nan());
}

fn monotone(grid: impl IntoIterator<Item = f64>, f: impl Fn(f64) -> f64) {
    let mut previous = f64::NEG_INFINITY;
    for x in grid {
        let next = f(x);
        assert!(
            next >= previous,
            "at {x:.17e}: {previous:.17e} -> {next:.17e}"
        );
        previous = next;
    }
}

fn neighbors(x: f64) -> impl Iterator<Item = f64> {
    let start = (0..16).fold(x, |v, _| v.next_down());
    std::iter::successors(Some(start), |v| Some(v.next_up())).take(33)
}

#[test]
fn monotonicity_and_switches() {
    let grid = (0..=8192).map(|i| f64::from(i) / 8192.0);
    let inv = |y| -lanes_erfcinv([y])[0];
    let quantile = |p| lanes_normal_quantile([p])[0];
    let cdf = |x| lanes_normal_cdf([x])[0];
    let erf = |x| lanes_erf([x])[0];
    let erfc = |x| -lanes_erfc([x])[0];
    monotone(grid.clone(), quantile);
    monotone(grid.clone().map(|y| y * 2.), inv);
    monotone(grid.clone().map(|x| x * 80. - 40.), cdf);
    monotone(grid.clone().map(|x| x * 12. - 6.), erf);
    monotone(grid.map(|x| x * 56. - 28.), erfc);
    for q in [
        f64::MIN_POSITIVE,
        (-324.0_f64).exp(),
        (-36.0_f64).exp(),
        (-9.0_f64).exp(),
        0.25,
        0.5,
        1.0,
    ] {
        for y in [q, 2.0 - q] {
            monotone(neighbors(y).filter(|&v| v <= 2.), inv);
            monotone(neighbors(y * 0.5).filter(|&v| v <= 1.), quantile);
        }
    }
    for sign in [-1., 1.] {
        monotone(neighbors(0.5 * sign), erf);
        monotone(neighbors(sign), erf);
        monotone(neighbors(6.0 * sign), erf);
        monotone(neighbors(sign), erfc);
        monotone(neighbors(sign * core::f64::consts::SQRT_2), cdf);
    }
    for x in [f64::from_bits(1), 1.0_f64.next_down()] {
        monotone(neighbors(x).filter(|v| (0.0..=1.0).contains(v)), quantile);
        monotone(neighbors(2.0 * x).filter(|v| (0.0..=2.0).contains(v)), inv);
    }
}
