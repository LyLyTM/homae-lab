import unittest
from fractions import Fraction as F

from homae.core import (
    ENCODERS, bias_decode, curve_direction, curve_u, direction,
    direction_grid, exceedance, hae_decode, hae_encode, homogeneity_error,
    independence_tv, interp_direction, knot_decode, knot_encode,
    knot_reconstruct, l1, latent_joint, magnitude_ratio, make_knots,
    pareto_weights, relative_error, scale, tail_slope, tv_distance,
)

DIRS = direction_grid(F(1, 4))
CURVE_DIRS = [curve_direction(t) for t in
              (F(1, 4), F(1, 2), F(1), F(2), F(4))]


class TestHomogeneity(unittest.TestCase):
    def test_hae_homogeneous_exact(self):
        for d in DIRS:
            for r in (F(1, 100), F(1), F(100)):
                for c in (F(1, 10), F(3), F(100)):
                    self.assertEqual(
                        homogeneity_error(hae_encode, scale(r, d), c), 0)

    def test_hae_magnitude_exact(self):
        for d in DIRS:
            for r in (F(1, 1000), F(1), F(1000)):
                self.assertEqual(magnitude_ratio(hae_encode, scale(r, d)), 1)

    def test_pca_homogeneous_but_shrinks(self):
        ratios = [magnitude_ratio(ENCODERS["pca"], scale(F(5), d)) for d in DIRS]
        self.assertTrue(all(r < 1 for r in ratios))
        self.assertGreater(max(ratios) - min(ratios), F(1, 10))
        for d in DIRS:
            self.assertEqual(
                homogeneity_error(ENCODERS["pca"], scale(F(5), d), F(7)), 0)

    def test_bias_and_sigmoid_not_homogeneous(self):
        x = scale(F(1), curve_direction(F(2)))
        self.assertGreater(homogeneity_error(ENCODERS["bias"], x, F(10)), 0)
        self.assertGreater(homogeneity_error(ENCODERS["sigmoid"], x, F(10)), 0)

    def test_sigmoid_magnitude_saturates(self):
        theta = curve_direction(F(2))
        big = l1(ENCODERS["sigmoid"](scale(F(10) ** 6, theta)))
        self.assertLess(big, 2)  # hai đầu ra softclip, mỗi cái < 1

    def test_swap_magnitude_preserving_not_homogeneous(self):
        for d in DIRS:
            self.assertEqual(magnitude_ratio(ENCODERS["swap"], scale(F(9), d)), 1)
        x = scale(F(2), curve_direction(F(2)))
        self.assertGreater(homogeneity_error(ENCODERS["swap"], x, F(10)), 0)

    def test_threshold_hae_homogeneous_above_threshold(self):
        for d in CURVE_DIRS:
            x = scale(F(8), d)
            for c in (F(1), F(2), F(50)):
                self.assertEqual(
                    homogeneity_error(ENCODERS["thr_hae"], x, c), 0)


class TestCurveAE(unittest.TestCase):
    def test_knot_hae_error_scale_invariant(self):
        knots = make_knots(5)
        for d in CURVE_DIRS:
            e1 = relative_error(scale(F(1), d),
                                knot_reconstruct(scale(F(1), d), knots))
            e2 = relative_error(scale(F(1000), d),
                                knot_reconstruct(scale(F(1000), d), knots))
            self.assertEqual(e1, e2)

    def test_knot_exact_at_knots(self):
        knots = make_knots(5)
        for t in (F(1, 4), F(1, 2), F(1), F(2), F(4)):
            x = scale(F(7), curve_direction(t))
            self.assertEqual(knot_reconstruct(x, knots), x)

    def test_more_knots_less_error(self):
        ts = (F(1, 3), F(2, 3), F(3, 2), F(3))
        errs = []
        for k in (2, 3, 5, 9, 17):
            knots = make_knots(k)
            errs.append(sum(
                relative_error(curve_direction(t),
                               knot_reconstruct(curve_direction(t), knots))
                for t in ts))
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_bias_hurts_small_saturate_hurts_large(self):
        knots = make_knots(5)
        d = curve_direction(F(1, 3))
        hae = relative_error(d, knot_reconstruct(d, knots))
        bias_small = relative_error(
            scale(F(1, 100), d),
            knot_reconstruct(scale(F(1, 100), d), knots, "bias"))
        sat_big = relative_error(
            scale(F(1000), d),
            knot_reconstruct(scale(F(1000), d), knots, "saturate"))
        self.assertGreater(bias_small, 5 * hae)
        self.assertGreater(sat_big, 5 * hae)

    def test_knot_latent_magnitude_exact_all_kinds(self):
        knots = make_knots(5)
        for kind in ("hae", "bias", "saturate"):
            z = knot_encode(scale(F(13), curve_direction(F(2))), knots, kind)
            self.assertEqual(l1(z), 13)
            self.assertEqual(l1(knot_decode(z, knots)), 13)

    def test_curve_u_monotone(self):
        us = [curve_u(curve_direction(t)) for t in
              (F(1, 4), F(1, 2), F(1), F(2), F(4))]
        self.assertEqual(us, sorted(us))
        self.assertEqual(len(set(us)), len(us))


class TestIndependence(unittest.TestCase):
    def test_hae_preserves_independence_exactly(self):
        joint = latent_joint(hae_encode, [F(1), F(2), F(8), F(32)], CURVE_DIRS)
        self.assertEqual(independence_tv(joint), 0)

    def test_others_break_independence(self):
        for name in ("bias", "sigmoid", "pca", "swap", "thr_hae"):
            joint = latent_joint(ENCODERS[name], [F(1), F(2), F(8), F(32)],
                                 CURVE_DIRS)
            self.assertGreater(independence_tv(joint), 0, name)

    def test_threshold_hae_independent_above_threshold(self):
        joint = latent_joint(ENCODERS["thr_hae"], [F(8), F(32)], CURVE_DIRS)
        self.assertEqual(independence_tv(joint), 0)
        joint_swap = latent_joint(ENCODERS["swap"], [F(8), F(32)], CURVE_DIRS)
        self.assertEqual(independence_tv(joint_swap), 0)
        # nhưng swap phá độc lập khi gộp qua ngưỡng
        joint_all = latent_joint(ENCODERS["swap"], [F(1), F(32)], CURVE_DIRS)
        self.assertGreater(independence_tv(joint_all), 0)

    def test_tv_distance_basics(self):
        p = {"a": F(1, 2), "b": F(1, 2)}
        self.assertEqual(tv_distance(p, p), 0)
        self.assertEqual(tv_distance(p, {"a": F(1)}), F(1, 2))


class TestTail(unittest.TestCase):
    def test_pareto_weights_sum_and_tail(self):
        mags, probs = pareto_weights(2, 14)
        self.assertEqual(sum(probs, F(0)), 1)
        # P(R > 64) với alpha=1 xấp xỉ 1/128 (rời rạc hoá)
        self.assertAlmostEqual(float(exceedance(probs, mags, F(64))),
                               1 / 128, delta=0.001)

    def test_hae_tail_index_unchanged(self):
        mags, probs = pareto_weights(2, 14)
        theta = curve_direction(F(2))
        vals = [l1(hae_encode(scale(r, theta))) for r in mags]
        self.assertEqual(vals, mags)
        self.assertAlmostEqual(tail_slope(probs, vals, F(8), F(512)), 1.0,
                               delta=0.05)

    def test_sigmoid_kills_tail(self):
        mags, probs = pareto_weights(2, 14)
        theta = curve_direction(F(2))
        vals = [l1(ENCODERS["sigmoid"](scale(r, theta))) for r in mags]
        self.assertEqual(exceedance(probs, vals, F(64)), 0)

    def test_pca_tail_scale_shift_not_index(self):
        mags, probs = pareto_weights(2, 14)
        theta = curve_direction(F(2))
        vals = [l1(ENCODERS["pca"](scale(r, theta))) for r in mags]
        ratio = exceedance(probs, vals, F(64)) / exceedance(probs, mags, F(64))
        self.assertLess(ratio, 1)
        self.assertAlmostEqual(tail_slope(probs, vals, F(8), F(512)), 1.0,
                               delta=0.1)


class TestIteration(unittest.TestCase):
    def test_hae_iteration_magnitude_invariant(self):
        x = scale(F(100), curve_direction(F(2)))
        for _ in range(5):
            x = hae_decode(hae_encode(x))
            self.assertEqual(l1(x), 100)

    def test_bias_iteration_collapses_magnitude(self):
        finals = []
        for r0 in (F(1, 100), F(10000)):
            x = scale(r0, curve_direction(F(2)))
            for _ in range(30):
                x = bias_decode(ENCODERS["bias"](x))
            finals.append(l1(x))
        # hai điểm đầu cách nhau 6 bậc độ lớn hội tụ gần cùng độ lớn
        self.assertLess(abs(finals[0] - finals[1]), F(1, 10))


if __name__ == "__main__":
    unittest.main()
