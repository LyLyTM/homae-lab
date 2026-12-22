"""Homogeneous autoencoder (HAE) exact-rational toy model.

Reconstruction of the mechanism in arXiv:2612.34479 (abstract only):
an encoder/decoder pair that is positively homogeneous of degree 1 and
preserves a prescribed magnitude exactly, versus standard autoencoders
(bias / saturating nonlinearity) and PCA, which do not.

Everything is exact ``Fraction`` arithmetic on the positive orthant with
the L1 magnitude ``r = ||x||_1`` and direction ``theta = x / r`` on the
simplex.  A map is magnitude preserving when ``||E(x)||_1 = ||x||_1`` for
every x, and positively homogeneous when ``E(c x) = c E(x)`` for c > 0.
"""

from fractions import Fraction
from itertools import product

F = Fraction


# ---------------------------------------------------------------- vectors
def l1(x):
    return sum((abs(v) for v in x), F(0))


def l2sq(x):
    return sum((v * v for v in x), F(0))


def scale(c, x):
    return tuple(c * v for v in x)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def direction(x):
    r = l1(x)
    if r == 0:
        raise ValueError("zero vector has no direction")
    return scale(F(1, 1) / r, x)


def relu(x):
    return tuple(v if v > 0 else F(0) for v in x)


def matvec(W, x):
    return tuple(sum((w * v for w, v in zip(row, x)), F(0)) for row in W)


def softclip(x):
    """Rational saturating nonlinearity v / (1 + |v|), a sigmoid stand-in."""
    return tuple(v / (1 + abs(v)) for v in x)


def with_magnitude(y, r):
    """Rescale y to L1 magnitude exactly r (the HAE normalisation step)."""
    m = l1(y)
    if m == 0:
        raise ValueError("cannot rescale the zero vector")
    return scale(r / m, y)


# ---------------------------------------------------------------- encoders
# Ambient R^3 (positive orthant) -> latent R^2.
W1 = ((F(2), F(-1), F(0)), (F(0), F(1), F(1)), (F(-1), F(0), F(2)))
W2 = ((F(1), F(2), F(0)), (F(0), F(1), F(1)))
B1 = (F(1, 2), F(-1, 4), F(1, 4))
B2 = (F(1, 4), F(-1, 2))


def hae_encode(x):
    """ReLU net without bias, renormalised to the input magnitude.

    Positively homogeneous and magnitude preserving, both exactly.
    """
    return with_magnitude(matvec(W2, relu(matvec(W1, x))), l1(x))


def bias_encode(x):
    """Standard AE encoder: same weights plus biases, no renormalisation."""
    h = relu(add(matvec(W1, x), B1))
    return relu(add(matvec(W2, h), B2))


def sigmoid_encode(x):
    """Saturating encoder: softclip hidden and output units."""
    h = softclip(matvec(W1, x))
    return softclip(matvec(W2, h))


def pca_encode(x):
    """Linear projection onto the first two coordinates (homogeneous,
    but the magnitude shrinks by a direction-dependent factor)."""
    return (x[0], x[1])


def swap_encode(x, threshold=F(4)):
    """Magnitude preserving but NOT homogeneous: above the threshold the
    latent coordinates are swapped.  ||E(x)||_1 = ||x||_1 exactly, yet the
    latent direction depends on the magnitude."""
    z = hae_encode(x)
    if l1(x) > threshold:
        return (z[1], z[0])
    return z


def threshold_hae_encode(x, threshold=F(4)):
    """Biased below the threshold, homogeneous above it: the latent
    direction is shifted by a fixed amount only for small magnitudes."""
    z = hae_encode(x)
    if l1(x) <= threshold:
        return (z[1], z[0])
    return z


ENCODERS = {
    "hae": hae_encode,
    "bias": bias_encode,
    "sigmoid": sigmoid_encode,
    "pca": pca_encode,
    "swap": swap_encode,
    "thr_hae": threshold_hae_encode,
}


def homogeneity_error(encode, x, c):
    """||E(c x) - c E(x)||_1 / (c ||x||_1), exact."""
    return l1(sub(encode(scale(c, x)), scale(c, encode(x)))) / (c * l1(x))


def magnitude_ratio(encode, x):
    return l1(encode(x)) / l1(x)


# ------------------------------------------------------- curved-surface AE
# Data directions lie on the rational curve theta(t) ~ (1, t, t^2),
# t in [1/4, 4].  The homogeneous knot AE encodes u = (x2 + 2 x3) / (2 r)
# (a degree-0 functional, strictly increasing in t) and decodes by
# piecewise-linear interpolation of theta over u-knots, rescaled to the
# latent magnitude.  The biased variant shifts u by b / (r + b), i.e. a
# bias that matters at small magnitude and vanishes at large magnitude;
# the saturating variant compresses u towards 1/2 as r grows.

def curve_direction(t):
    return direction((F(1), t, t * t))


def curve_u(theta):
    return (theta[1] + 2 * theta[2]) / 2


def make_knots(k):
    """k knots, t geometric from 1/4 to 4 (ratio 16^(1/(k-1)) kept
    rational by using t_j = (1/4) * (something) only for k in {2,3,5,9}
    via repeated square roots of 16: 4, 2, sqrt2... -- instead use the
    rational ladder t = 2^(j/2) approximated by exact fractions below."""
    ladders = {
        2: [F(1, 4), F(4)],
        3: [F(1, 4), F(1), F(4)],
        5: [F(1, 4), F(1, 2), F(1), F(2), F(4)],
        9: [F(1, 4), F(3, 8), F(1, 2), F(3, 4), F(1), F(3, 2), F(2), F(3), F(4)],
        17: [F(1, 4), F(5, 16), F(3, 8), F(7, 16), F(1, 2), F(5, 8), F(3, 4),
             F(7, 8), F(1), F(5, 4), F(3, 2), F(7, 4), F(2), F(5, 2), F(3),
             F(7, 2), F(4)],
    }
    if k not in ladders:
        raise ValueError("knot count not in ladder table")
    return [(curve_u(curve_direction(t)), curve_direction(t)) for t in ladders[k]]


def interp_direction(u, knots):
    """Piecewise-linear interpolation of direction over u (clamped)."""
    if u <= knots[0][0]:
        return knots[0][1]
    if u >= knots[-1][0]:
        return knots[-1][1]
    for (u0, d0), (u1, d1) in zip(knots, knots[1:]):
        if u0 <= u <= u1:
            w = (u - u0) / (u1 - u0)
            return tuple(a + w * (b - a) for a, b in zip(d0, d1))
    raise AssertionError("unreachable")


def knot_encode(x, knots, kind="hae", bias=F(1, 2)):
    """Latent z = r * (u, 1 - u) in R^2; kind perturbs u by magnitude."""
    r = l1(x)
    u = curve_u(direction(x))
    if kind == "hae":
        pass
    elif kind == "bias":
        u = u + bias / (r + bias) * (1 - u) / 2
    elif kind == "saturate":
        # u pulled towards 1/2 by factor r/(r+2): large events look average
        u = F(1, 2) + (u - F(1, 2)) * 2 / (r + 2)
    else:
        raise ValueError(kind)
    return (r * u, r * (1 - u))


def knot_decode(z, knots):
    """Homogeneous decoder: direction from u = z1/||z||_1, magnitude ||z||_1."""
    r = l1(z)
    if r == 0:
        raise ValueError("zero latent")
    u = z[0] / r
    return scale(r, interp_direction(u, knots))


def knot_reconstruct(x, knots, kind="hae"):
    return knot_decode(knot_encode(x, knots, kind), knots)


def relative_error(x, xhat):
    return l1(sub(x, xhat)) / l1(x)


# ------------------------------------------------------------- distributions
def tv_distance(p, q):
    """Total variation between two dict distributions (exact)."""
    keys = set(p) | set(q)
    return sum((abs(p.get(k, F(0)) - q.get(k, F(0))) for k in keys), F(0)) / 2


def independence_tv(joint):
    """TV between a joint dict {(a, b): prob} and the product of marginals.
    Zero iff magnitude and direction are exactly independent."""
    pa, pb = {}, {}
    for (a, b), p in joint.items():
        pa[a] = pa.get(a, F(0)) + p
        pb[b] = pb.get(b, F(0)) + p
    product_dist = {(a, b): pa[a] * pb[b] for a in pa for b in pb}
    return tv_distance(joint, product_dist)


def latent_joint(encode, magnitudes, directions, weights=None):
    """Joint distribution of (latent magnitude, latent direction) when the
    input magnitude and direction are independent by construction."""
    joint = {}
    nm, nd = len(magnitudes), len(directions)
    for i, r in enumerate(magnitudes):
        for j, theta in enumerate(directions):
            w = F(1, nm * nd) if weights is None else weights[i][j]
            if w == 0:
                continue
            z = encode(scale(r, theta))
            key = (l1(z), direction(z))
            joint[key] = joint.get(key, F(0)) + w
    return joint


def direction_grid(step=F(1, 4)):
    """Simplex grid of directions in R^3 with the given step (positive)."""
    n = int(1 / step)
    out = []
    for i, j in product(range(n + 1), repeat=2):
        k = n - i - j
        if k >= 0:
            out.append((F(i, n), F(j, n), F(k, n)))
    return [d for d in out if all(v > 0 for v in d)]


# ---------------------------------------------------------------- tail index
def pareto_weights(alpha_num, levels):
    """Discretised Pareto radial law on r = 2^k, k = 0..levels-1, with
    P(R >= 2^k) proportional to 2^(-alpha k).  alpha = alpha_num / 2 keeps
    every weight rational: weights are 2^(-alpha_num k / 2); for odd
    alpha_num use the squared scale r = 4^k instead (handled by caller
    choosing even alpha_num).  Returns (magnitudes, probs) exact."""
    if alpha_num % 2:
        raise ValueError("use even alpha_num (alpha = alpha_num/2)")
    mags = [F(2) ** k for k in range(levels)]
    raw = [F(1, 2) ** (alpha_num // 2 * k) for k in range(levels)]
    # P(R = 2^k) = P(R >= 2^k) - P(R >= 2^(k+1)); last level keeps its tail
    probs = []
    for k in range(levels):
        nxt = raw[k + 1] if k + 1 < levels else F(0)
        probs.append(raw[k] - nxt)
    total = sum(probs, F(0))
    return mags, [p / total for p in probs]


def exceedance(probs, values, threshold):
    return sum((p for p, v in zip(probs, values) if v > threshold), F(0))


def tail_slope(probs, values, t_lo, t_hi):
    """Estimated radial tail index between two thresholds:
    -log(P(>t_hi)/P(>t_lo)) / log(t_hi/t_lo), as a float."""
    import math

    p_lo = float(exceedance(probs, values, t_lo))
    p_hi = float(exceedance(probs, values, t_hi))
    if p_lo == 0 or p_hi == 0:
        return float("inf")
    return -math.log(p_hi / p_lo) / math.log(float(t_hi) / float(t_lo))


# ---------------------------------------------------------------- decoders
WD = ((F(1, 16), F(0)), (F(1, 16), F(1, 16)), (F(0), F(1, 8)))
BD = (F(1, 4), F(-1, 4), F(1, 2))


def hae_decode(z):
    """Homogeneous, magnitude-preserving decoder R^2 -> R^3."""
    return with_magnitude(relu(matvec(WD, z)), l1(z))


def bias_decode(z):
    return relu(add(matvec(WD, z), BD))
