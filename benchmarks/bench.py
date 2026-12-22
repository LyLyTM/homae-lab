"""Benchmark 8 bảng cho homae-lab. Chạy: python3 -m benchmarks.bench"""

from fractions import Fraction as F
from math import sqrt

from homae.core import (
    ENCODERS, bias_decode, bias_encode, curve_direction, curve_u,
    direction, direction_grid, exceedance, hae_decode, hae_encode,
    homogeneity_error, independence_tv, interp_direction, knot_decode,
    knot_encode, knot_reconstruct, l1, l2sq, latent_joint, magnitude_ratio,
    make_knots, pareto_weights, relative_error, scale, tail_slope,
)

DIRS = direction_grid(F(1, 4))
CURVE_TS = [F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(1), F(3, 2), F(2), F(3), F(4)]
CURVE_DIRS = [curve_direction(t) for t in CURVE_TS]


def mean(xs):
    return sum(xs, F(0)) / len(xs)


def table1():
    print("== Bảng 1: thuần nhất + bảo toàn độ lớn (lưới hướng, c=10) ==")
    print(f"{'encoder':<10} {'max loi thuan nhat':>18} {'ti so do lon min':>16} {'max':>8}")
    for name, enc in ENCODERS.items():
        errs = [homogeneity_error(enc, scale(r, d), F(10))
                for d in DIRS for r in (F(1, 10), F(1), F(10))]
        ratios = [magnitude_ratio(enc, scale(r, d))
                  for d in DIRS for r in (F(1, 100), F(1), F(100))]
        print(f"{name:<10} {float(max(errs)):>18.4f} {float(min(ratios)):>16.4f} "
              f"{float(max(ratios)):>8.4f}")


def table2():
    print("\n== Bảng 2: tái cấu trúc mặt cong theo độ lớn (5 knots, lỗi tương đối TB) ==")
    knots = make_knots(5)
    print(f"{'r':>8} {'hae':>8} {'bias':>8} {'saturate':>9}")
    for r in (F(1, 100), F(1, 10), F(1), F(10), F(100), F(1000)):
        row = []
        for kind in ("hae", "bias", "saturate"):
            errs = [relative_error(scale(r, d), knot_reconstruct(scale(r, d), knots, kind))
                    for d in CURVE_DIRS]
            row.append(float(mean(errs)))
        print(f"{float(r):>8.2f} {row[0]:>8.4f} {row[1]:>8.4f} {row[2]:>9.4f}")


def table3():
    print("\n== Bảng 3: số knots (tham số) vs lỗi tái cấu trúc ==")
    print(f"{'knots':>6} {'hae TB':>8} {'hae max':>8} {'bias r=1':>9} {'bias r=100':>10} {'sat r=100':>9}")
    for k in (2, 3, 5, 9, 17):
        knots = make_knots(k)
        def err(kind, r):
            return mean([relative_error(scale(r, d),
                                        knot_reconstruct(scale(r, d), knots, kind))
                         for d in CURVE_DIRS])
        hae_max = max(relative_error(d, knot_reconstruct(d, knots)) for d in CURVE_DIRS)
        print(f"{k:>6} {float(err('hae', F(1))):>8.4f} {float(hae_max):>8.4f} "
              f"{float(err('bias', F(1))):>9.4f} {float(err('bias', F(100))):>10.4f} "
              f"{float(err('saturate', F(100))):>9.4f}")


def table4():
    print("\n== Bảng 4: chỉ số đuôi xuyên tâm (Pareto alpha=1, hướng cố định) ==")
    mags, probs = pareto_weights(2, 14)
    theta = curve_direction(F(2))
    print(f"{'encoder':<10} {'P(lat>64)':>10} {'P(R>64)':>9} {'ti so':>8} {'alpha uoc luong':>15}")
    p_true = exceedance(probs, mags, F(64))
    for name in ("hae", "bias", "sigmoid", "pca"):
        enc = ENCODERS[name]
        vals = [l1(enc(scale(r, theta))) for r in mags]
        p = exceedance(probs, vals, F(64))
        slope = tail_slope(probs, vals, F(8), F(512))
        print(f"{name:<10} {float(p):>10.5f} {float(p_true):>9.5f} "
              f"{float(p / p_true) if p_true else 0:>8.3f} {slope:>15.3f}")
    # Hướng cực trị thẳng hàng hướng yếu của PCA: theta trôi theo r
    print("-- cực trị trôi về hướng yếu của PCA (theta3 tăng theo r):")
    vals_pca, vals_hae = [], []
    for k, r in enumerate(mags):
        t = F(2) ** (k // 2)  # t ~ sqrt(r): huong cuc tri troi khong chan
        x = scale(r, curve_direction(t))
        vals_pca.append(l1(ENCODERS["pca"](x)))
        vals_hae.append(l1(hae_encode(x)))
    for label, vals in (("hae", vals_hae), ("pca", vals_pca)):
        print(f"   {label}: alpha uoc luong (4..32) = "
              f"{tail_slope(probs, vals, F(4), F(32)):.3f}, "
              f"P(lat>16)/P(R>16) = {float(exceedance(probs, vals, F(16)) / exceedance(probs, mags, F(16))):.3f}")


def table5():
    print("\n== Bảng 5: độc lập độ lớn-hướng trong latent (TV joint vs tích biên) ==")
    mags = [F(1), F(2), F(8), F(32)]
    for name, enc in ENCODERS.items():
        tv = independence_tv(latent_joint(enc, mags, CURVE_DIRS))
        # TV dieu kien: phan phoi huong latent theo tung r co doi khong
        cond = []
        for r in mags:
            dist = {}
            for d in CURVE_DIRS:
                z = enc(scale(r, d))
                b = round(float(direction(z)[0]) * 8)  # bin huong 1/8
                dist[b] = dist.get(b, F(0)) + F(1, len(CURVE_DIRS))
            cond.append(dist)
        from homae.core import tv_distance
        cond_tv = max(tv_distance(cond[i], cond[j])
                      for i in range(len(mags)) for j in range(i))
        print(f"{name:<10} TV joint = {float(tv):.4f}, TV huong theo r (max cap) = {float(cond_tv):.4f}")
    # Điều kiện hoá trên ngưỡng cho thr_hae / swap
    for name in ("thr_hae", "swap"):
        enc = ENCODERS[name]
        for label, ms in (("r>4", [F(8), F(32)]), ("r<=4", [F(1), F(2)])):
            tv = independence_tv(latent_joint(enc, ms, CURVE_DIRS))
            print(f"{name:<10} TV | {label:<5} = {float(tv):.4f}")


def table6():
    print("\n== Bảng 6: sinh exceedance (hướng học ở r=2, sinh ở R=200) ==")
    knots = make_knots(9)
    for kind in ("hae", "bias", "saturate"):
        errs, gen_dirs, true_dirs = [], {}, {}
        for d in CURVE_DIRS:
            z = knot_encode(scale(F(2), d), knots, kind)
            u = z[0] / l1(z)
            gen = interp_direction(u, knots)
            errs.append(l1(tuple(a - b for a, b in zip(gen, d))))
            gen_dirs[gen] = gen_dirs.get(gen, F(0)) + F(1, len(CURVE_DIRS))
            true_dirs[d] = true_dirs.get(d, F(0)) + F(1, len(CURVE_DIRS))
        print(f"{kind:<9} loi huong L1 TB = {float(mean(errs)):.4f}, "
              f"max = {float(max(errs)):.4f}, do lon sinh = 200 chinh xac")


def table7():
    print("\n== Bảng 7: độ lớn quy định L1 vs các độ lớn khác (lưới hướng) ==")
    print(f"{'encoder':<10} {'L2 ratio min':>12} {'max':>8} {'max-norm min':>12} {'max':>8}")
    for name in ("hae", "pca", "bias"):
        enc = ENCODERS[name]
        l2r = [sqrt(float(l2sq(enc(scale(F(10), d))))) / sqrt(float(l2sq(scale(F(10), d))))
               for d in DIRS]
        mxr = [float(max(enc(scale(F(10), d)))) / float(max(scale(F(10), d))) for d in DIRS]
        print(f"{name:<10} {min(l2r):>12.4f} {max(l2r):>8.4f} {min(mxr):>12.4f} {max(mxr):>8.4f}")


def table8():
    print("\n== Bảng 8: lặp encode-decode 30 lần (float), độ lớn cuối theo độ lớn đầu ==")
    theta = curve_direction(F(2))
    print(f"{'r0':>8} {'hae':>10} {'bias':>10} {'sigmoid+hae_dec':>16}")
    for r0 in (F(1, 100), F(1), F(100), F(10000)):
        x = scale(r0, theta)
        finals = []
        for enc, dec in ((hae_encode, hae_decode),
                         (ENCODERS["bias"], bias_decode),
                         (ENCODERS["sigmoid"], hae_decode)):
            y = tuple(float(v) for v in x)
            for _ in range(30):
                yf = tuple(F(v).limit_denominator(10 ** 6) for v in y)
                y = tuple(float(v) for v in dec(enc(yf)))
            finals.append(sum(abs(v) for v in y))
        print(f"{float(r0):>8.2f} {finals[0]:>10.4f} {finals[1]:>10.4f} {finals[2]:>16.4f}")


if __name__ == "__main__":
    for fn in (table1, table2, table3, table4, table5, table6, table7, table8):
        fn()
