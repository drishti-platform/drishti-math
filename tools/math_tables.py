#!/usr/bin/env python3
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
# Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
"""Writes the reference tables the tests of the special functions, distributions and generators compare against.

  python tools/math_tables.py tables   JSONL tables from mpmath at 40 digits (java/math-core/src/test/resources/tables/)
  python tools/math_tables.py sobol    the Joe-Kuo direction numbers (first 1024 dimensions) from the data file of scipy,
                                       and the known-answer points of scipy.stats.qmc.Sobol (unscrambled)
  python tools/math_tables.py s6       regression, PCA, robust and time-series tables from numpy and scipy (seeded, no mpmath needed)
  python tools/math_tables.py s7       value-at-risk, expected shortfall, components, parametric forms, aggregation and traffic-light tables
                                       from numpy and scipy (seeded; independent formulations of the same definitions)
  python tools/math_tables.py s8       interpolation (scipy interp1d, CubicSpline, PchipInterpolator, RectBivariateSpline), least-squares fits, linear and
                                       quadratic programs (scipy least_squares, linprog, SLSQP); seeded
  python tools/math_tables.py rng      known-answer vectors of Philox4x32-10, SplitMix64 and xoshiro256++ from an independent
                                       implementation in this file

The script needs mpmath and scipy (any interpreter that has them; nothing is installed by this script). The committed outputs are
deterministic; the tests read them and never need Python. Source of the values: mpmath 40 digits, rounded to the nearest double.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "java/math-core/src/test/resources/tables"
SOBOL_DATA = ROOT / "java/math-core/src/main/resources/com/ash/drishtiplatform/math/random/sobol-joe-kuo.txt"


def emit(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"wrote {len(rows)} rows to {path}")


def tables():
    from mpmath import mp, mpf, gamma, loggamma, digamma, erf, erfc, erfinv, ncdf, npdf, betainc, gammainc, log, exp, sqrt, pi, findroot, binomial, floor, factorial
    mp.dps = 40
    F = lambda v: float(v)
    rows = []

    def add(fn, args, v):
        rows.append({"f": fn, "a": [F(a) for a in args], "v": F(v)})

    for x in [1e-5, 0.1, 0.5, 0.9, 1.0000001, 1.1, 1.5, 2.5, 5, 10.5, 20, 50.5, 100, 170, 1e3, 1e5, 1e8, -0.5, -1.5, -2.7, -10.3]:
        add("lnGamma", [x], loggamma(mpf(x)) if x > 0 else log(abs(gamma(mpf(x)))))
    for x in [0.5, 1, 2.5, 10.5, 30.25, 100, 170.5, -0.5, -2.3]:
        add("gamma", [x], gamma(mpf(x)))
    for x in [1e-4, 0.1, 0.5, 1, 2.5, 7, 10, 25.5, 100, 1e4, -0.5, -3.7]:
        add("digamma", [x], digamma(mpf(x)))
    for a, b in [(0.5, 0.5), (1, 2), (2.5, 7.5), (10, 20), (100, 200), (1000, 3000), (0.1, 50)]:
        add("lnBeta", [a, b], loggamma(mpf(a)) + loggamma(mpf(b)) - loggamma(mpf(a) + mpf(b)))
    for x in [1e-10, 0.01, 0.1, 0.5, 1, 1.4999, 1.5, 2, 3, 5, 8, 10, 20, 26, 27, -0.3, -2]:
        add("erf", [x], erf(mpf(x)))
        add("erfc", [x], erfc(mpf(x)))
    for y in [1e-12, 1e-10, 1e-3, 0.1, 0.4999, 0.5, 0.9, 0.999, 1 - 1e-9, -0.2, -0.95]:
        add("erfInv", [y], erfinv(mpf(y)))
    for c in [1e-300, 1e-100, 1e-20, 1e-5, 0.1, 0.5, 1.0, 1.5, 1.9, 1.99]:
        add("erfcInv", [c], erfinv_c(mpf(c)))
    for p in [1e-300, 1e-100, 1e-16, 1e-10, 1e-5, 0.001, 0.025, 0.1, 0.3, 0.5, 0.7, 0.975, 0.999999, 1 - 1e-12]:
        add("normalQuantile", [p], -mp.sqrt(2) * erfinv_c(2 * mpf(p)))
    for x in [-30, -10, -5, -2, -0.5, 0, 0.5, 2, 5, 8]:
        add("normalCdf", [x], ncdf(mpf(x)))
    for a in [0.1, 0.5, 1, 2.5, 10, 50, 200, 1000, 1e4]:
        for m in [0.01, 0.5, 0.9, 1, 1.1, 2]:
            x = a * m
            p, q = gamma_pq(mpf(a), mpf(x))
            add("gammaP", [a, x], p)
            add("gammaQ", [a, x], q)
    for a in [0.5, 1, 2.5, 10, 100, 1000]:
        for b in [0.5, 1, 2.5, 10, 100, 1000]:
            mean = a / (a + b)
            for x in [0.01, 0.2, 0.5, 0.8, 0.99, mean, min(0.999, mean * 1.2)]:
                add("beta", [x, a, b], betainc(mpf(a), mpf(b), 0, mpf(x), regularized=True))
    emit(TABLES / "special.jsonl", rows)

    # distributions: cdf, pdf at points and quantiles at probabilities, from the formulas, 40 digits
    drows = []

    def dist(name, par, cdf, pdf, xs, ps, discrete=False):
        for x in xs:
            drows.append({"d": name, "p": par, "f": "cdf", "x": F(x), "v": F(cdf(mpf(x)))})
            drows.append({"d": name, "p": par, "f": "pdf", "x": F(x), "v": F(pdf(mpf(x)))})
        for q in ps:
            if discrete:
                k = 0
                while cdf(mpf(k)) < mpf(q) * (1 - mpf(10) ** -30):
                    k += 1
                drows.append({"d": name, "p": par, "f": "quantile", "x": F(q), "v": float(k)})
            else:
                x0 = solve(cdf, mpf(q), name, par)
                drows.append({"d": name, "p": par, "f": "quantile", "x": F(q), "v": F(x0)})

    def solve(cdf, q, name, par):
        # bisection in 40 digit arithmetic on a bracket found by doubling; robust and independent of derivatives
        lo, hi = (mpf(0), mpf(1)) if name in ("chiSquared", "gamma", "beta", "fDist", "exponential", "weibull", "lognormal", "gpd") else (mpf(-1), mpf(1))
        if name == "beta":
            hi = mpf(1)
        else:
            while cdf(hi) < q:
                hi *= 2
            while name not in ("chiSquared", "gamma", "fDist", "exponential", "weibull", "lognormal", "gpd") and cdf(lo) > q:
                lo *= 2
        for _ in range(200):
            mid = (lo + hi) / 2
            if cdf(mid) < q:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    PS = [1e-10, 1e-6, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1 - 1e-6]
    for mu, sg in [(0, 1), (2.5, 0.3)]:
        dist("normal", [mu, sg], lambda x, m=mu, s=sg: ncdf(x, m, s), lambda x, m=mu, s=sg: npdf(x, m, s), [mu - 6 * sg, mu - 2 * sg, mu, mu + sg, mu + 5 * sg], PS)
    for nu in [1, 2, 3, 5.5, 30, 400]:
        c = lambda x, nu=nu: (1 - betainc(mpf(nu) / 2, mpf(1) / 2, 0, mpf(nu) / (nu + x * x), regularized=True) / 2) if x > 0 else betainc(mpf(nu) / 2, mpf(1) / 2, 0, mpf(nu) / (nu + x * x), regularized=True) / 2
        p = lambda x, nu=nu: exp(loggamma((nu + 1) / mpf(2)) - loggamma(nu / mpf(2))) / sqrt(nu * pi) * (1 + x * x / nu) ** (-(mpf(nu) + 1) / 2)
        dist("studentT", [nu], c, p, [-8, -2, -0.3, 0, 0.5, 1.7, 6], PS)
    for k in [1, 2, 5, 10.5, 100]:
        c = lambda x, k=k: gammainc(mpf(k) / 2, 0, x / 2, regularized=True) if x > 0 else mpf(0)
        p = lambda x, k=k: exp((mpf(k) / 2 - 1) * log(x) - x / 2 - (mpf(k) / 2) * log(2) - loggamma(mpf(k) / 2)) if x > 0 else mpf(0)
        dist("chiSquared", [k], c, p, [0.01, 0.5, k * 0.5, k, k * 1.5, k * 3], PS)
    for sh, sc in [(0.5, 2), (2.5, 1), (30, 0.1), (400, 3)]:
        c = lambda x, sh=sh, sc=sc: gammainc(mpf(sh), 0, x / sc, regularized=True) if x > 0 else mpf(0)
        p = lambda x, sh=sh, sc=sc: exp((sh - 1) * log(x) - x / sc - sh * log(sc) - loggamma(mpf(sh))) if x > 0 else mpf(0)
        dist("gamma", [sh, sc], c, p, [sh * sc * m for m in (0.05, 0.5, 1, 1.5, 3)], PS)
    for a, b in [(0.5, 0.5), (2, 5), (10, 3), (50, 70)]:
        c = lambda x, a=a, b=b: betainc(mpf(a), mpf(b), 0, x, regularized=True)
        p = lambda x, a=a, b=b: exp((a - 1) * log(x) + (b - 1) * log(1 - x) + loggamma(mpf(a) + b) - loggamma(mpf(a)) - loggamma(mpf(b)))
        dist("beta", [a, b], c, p, [0.01, 0.2, 0.5, 0.8, 0.99], PS)
    for d1, d2 in [(1, 1), (3, 7), (10, 4.5), (50, 200)]:
        c = lambda x, d1=d1, d2=d2: betainc(mpf(d1) / 2, mpf(d2) / 2, 0, d1 * x / (d1 * x + d2), regularized=True) if x > 0 else mpf(0)
        p = lambda x, d1=d1, d2=d2: exp((mpf(d1) / 2) * log(mpf(d1) / d2) + (mpf(d1) / 2 - 1) * log(x) - ((mpf(d1) + d2) / 2) * log(1 + d1 * x / mpf(d2)) - (loggamma(mpf(d1) / 2) + loggamma(mpf(d2) / 2) - loggamma((mpf(d1) + d2) / 2))) if x > 0 else mpf(0)
        dist("fDist", [d1, d2], c, p, [0.05, 0.5, 1, 2, 6], PS)
    for mu, sg in [(0, 1), (-1, 0.4)]:
        dist("lognormal", [mu, sg], lambda x, m=mu, s=sg: ncdf(log(x), m, s) if x > 0 else mpf(0), lambda x, m=mu, s=sg: exp(-(log(x) - m) ** 2 / (2 * s * s)) / (x * s * sqrt(2 * pi)) if x > 0 else mpf(0), [0.05, 0.5, 1, 3, 20], PS)
    for r in [0.5, 3]:
        dist("exponential", [r], lambda x, r=r: 1 - exp(-r * x) if x > 0 else mpf(0), lambda x, r=r: r * exp(-r * x) if x >= 0 else mpf(0), [0.01, 0.3, 1, 4], PS)
    for sh, sc in [(0.7, 1), (1.5, 2), (5, 10)]:
        dist("weibull", [sh, sc], lambda x, sh=sh, sc=sc: 1 - exp(-(x / sc) ** sh) if x > 0 else mpf(0), lambda x, sh=sh, sc=sc: (sh / sc) * (x / sc) ** (sh - 1) * exp(-(x / sc) ** sh) if x > 0 else mpf(0), [0.1 * sc, sc, 2 * sc], PS)
    for mu, sg, xi in [(0, 1, 0.2), (1, 2, -0.3), (0, 1, 0)]:
        def gc(x, mu=mu, sg=sg, xi=xi):
            z = (x - mu) / sg
            if xi == 0:
                return exp(-exp(-z))
            t = 1 + xi * z
            return exp(-t ** (-1 / mpf(xi))) if t > 0 else (mpf(0) if xi > 0 else mpf(1))
        def gp(x, mu=mu, sg=sg, xi=xi):
            z = (x - mu) / sg
            if xi == 0:
                return exp(-z - exp(-z)) / sg
            t = 1 + xi * z
            return (t ** (-1 / mpf(xi) - 1)) * exp(-t ** (-1 / mpf(xi))) / sg if t > 0 else mpf(0)
        dist("gev", [mu, sg, xi], gc, gp, [mu - 1, mu, mu + 1, mu + 4], PS)
    for mu, sg, xi in [(0, 1, 0.3), (0, 2, -0.2), (1, 1, 0)]:
        def pc(x, mu=mu, sg=sg, xi=xi):
            z = (x - mu) / sg
            if z <= 0:
                return mpf(0)
            if xi == 0:
                return 1 - exp(-z)
            t = 1 + xi * z
            return 1 - t ** (-1 / mpf(xi)) if t > 0 else mpf(1)
        def pp(x, mu=mu, sg=sg, xi=xi):
            z = (x - mu) / sg
            if z < 0:
                return mpf(0)
            if xi == 0:
                return exp(-z) / sg
            t = 1 + xi * z
            return t ** (-1 / mpf(xi) - 1) / sg if t > 0 else mpf(0)
        dist("gpd", [mu, sg, xi], pc, pp, [mu + 0.1, mu + 1, mu + 3], PS)
    for n, pr in [(10, 0.3), (250, 0.01), (1000, 0.5)]:
        pm = lambda k, n=n, pr=pr: binomial(n, k) * mpf(pr) ** k * (1 - mpf(pr)) ** (n - k)
        cd = lambda k, n=n, pr=pr: (betainc(n - int(k), int(k) + 1, 0, 1 - mpf(pr), regularized=True) if k < n else mpf(1)) if k >= 0 else mpf(0)
        dist("binomial", [n, pr], cd, pm, [0, 1, int(n * pr), int(n * pr) + 3], PS[2:-1], True)
    for lam in [0.7, 12.5, 400]:
        pm = lambda k, lam=lam: exp(-mpf(lam) + k * log(mpf(lam)) - loggamma(k + 1))
        cd = lambda k, lam=lam: gammainc(int(k) + 1, mpf(lam), mp.inf, regularized=True) if k >= 0 else mpf(0)
        dist("poisson", [lam], cd, pm, [0, 1, int(lam), int(lam) + 4], PS[2:-1], True)
    emit(TABLES / "distributions.jsonl", drows)


def gamma_pq(a, x):
    """P and Q of the regularised incomplete gamma function: the positive series below a + 1, mpmath's upper function above."""
    from mpmath import mp, gammainc, exp, log, loggamma, mpf
    if x < a + 1:
        term = total = mpf(1)
        n = 1
        while abs(term) > mpf(10) ** -45 * total:
            term *= x / (a + n)
            total += term
            n += 1
        p = exp(a * log(x) - x - loggamma(a + 1)) * total
        return p, 1 - p
    q = gammainc(a, x, mp.inf, regularized=True)
    return 1 - q, q


def erfinv_c(c):
    from mpmath import mp, erfinv, mpf
    if c >= 0.5:
        return erfinv(1 - c)
    mp.dps = 60
    z = mp.findroot(lambda t: mp.log(mp.erfc(t)) - mp.log(c), mp.sqrt(-mp.log(c)))
    mp.dps = 40
    return z


def sobol():
    import numpy as np
    import scipy.stats._sobol as sb
    from scipy.stats import qmc
    z = np.load(os.path.join(os.path.dirname(sb.__file__), "_sobol_direction_numbers.npz"))
    vinit, poly = z["vinit"], z["poly"]
    lines = ["# Direction numbers of Joe and Kuo, new-joe-kuo-6.21201 (first 1024 dimensions; dimension 1 is implicit: all m = 1).",
             "# Source: S. Joe and F. Y. Kuo, Constructing Sobol sequences with better two-dimensional projections, SIAM J. Sci. Comput. 30 (2008),",
             "# 2635-2654; data as distributed with SciPy (BSD 3-Clause). Copyright (c) 2008, Frances Y. Kuo and Stephen Joe. All rights reserved.",
             "# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the copyright notice, the list of",
             "# conditions and the disclaimer of the licence (see THIRD-PARTY-NOTICES.md) are retained.",
             "# Columns: d s a m_1 ... m_s  (degree s of the primitive polynomial, its inner coefficients a, initial direction numbers m)"]
    for i in range(1, 1023):
        d = i + 1
        pl = int(poly[i])
        s = pl.bit_length() - 1
        a = (pl >> 1) & ((1 << (s - 1)) - 1) if s > 1 else 0
        lines.append(" ".join(str(v) for v in [d, s, a] + [int(m) for m in vinit[i][:s]]))
    SOBOL_DATA.parent.mkdir(parents=True, exist_ok=True)
    SOBOL_DATA.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SOBOL_DATA}")
    rows = []
    for dim in (8, 1023):
        pts = qmc.Sobol(d=dim, scramble=False, bits=32).random(40)
        for n in range(40):
            rows.append({"dim": dim, "n": n, "u": [float(v) for v in pts[n][: (8 if dim == 8 else 1023)]] if dim == 8 or n < 4 else [float(v) for v in pts[n][-20:]]})
    emit(TABLES / "sobol.jsonl", rows)


M64 = (1 << 64) - 1
M32 = (1 << 32) - 1


def rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


def splitmix(state):
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


def philox(ctr, key):
    c0, c1, c2, c3 = ctr
    k0, k1 = key
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & M32, p1 & M32, ((p0 >> 32) ^ c3 ^ k1) & M32, p0 & M32
        k0 = (k0 + 0x9E3779B9) & M32
        k1 = (k1 + 0xBB67AE85) & M32
    return [c0, c1, c2, c3]


def rng():
    rows = []
    for ctr, key in [((0, 0, 0, 0), (0, 0)), ((M32,) * 4, (M32, M32)), ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0)), ((1, 2, 3, 4), (5, 6))]:
        rows.append({"k": "philox", "ctr": list(ctr), "key": list(key), "out": philox(ctr, key)})
    st = 0
    out = []
    for _ in range(8):
        st, z = splitmix(st)
        out.append(z)
    rows.append({"k": "splitmix", "seed": 0, "out": [str(v) for v in out]})
    st = 1234567
    out = []
    for _ in range(8):
        st, z = splitmix(st)
        out.append(z)
    rows.append({"k": "splitmix", "seed": 1234567, "out": [str(v) for v in out]})
    for seed in (1, 42):
        st = seed
        s = []
        for _ in range(4):
            st, z = splitmix(st)
            s.append(z)
        outs = []
        t = list(s)
        def step():
            r = (rotl((t[0] + t[3]) & M64, 23) + t[0]) & M64
            x = (t[1] << 17) & M64
            t[2] ^= t[0]; t[3] ^= t[1]; t[1] ^= t[2]; t[0] ^= t[3]; t[2] ^= x; t[3] = rotl(t[3], 45)
            return r
        for _ in range(8):
            outs.append(step())
        def jump(poly):
            s0 = s1 = s2 = s3 = 0
            for j in poly:
                for b in range(64):
                    if (j >> b) & 1:
                        s0 ^= t[0]; s1 ^= t[1]; s2 ^= t[2]; s3 ^= t[3]
                    step()
            t[0], t[1], t[2], t[3] = s0, s1, s2, s3
        jump([0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c])
        after = [step() for _ in range(4)]
        rows.append({"k": "xoshiro", "seed": seed, "out": [str(v) for v in outs], "afterJump": [str(v) for v in after]})
    emit(TABLES / "rng.jsonl", rows)


def s6():
    """Seeded data and the answers of numpy / scipy (and of short independent numpy iterations where no library has the estimator)."""
    import numpy as np
    from scipy import stats, optimize
    rng_ = np.random.default_rng(20261212)
    rows = []
    L = lambda a: [float(v) for v in np.asarray(a).ravel()]

    def ols_row(kind, X, y, w=None, icpt=True, lam=None):
        n, p = X.shape
        A = np.hstack([np.ones((n, 1)), X]) if icpt else X
        k = A.shape[1]
        sw = np.ones(n) if w is None else w
        Aw = A * np.sqrt(sw)[:, None]
        yw = y * np.sqrt(sw)
        if lam is None:
            beta = np.linalg.lstsq(Aw, yw, rcond=None)[0]
            df = n - k
            sse = float(np.sum(sw * (y - A @ beta) ** 2))
            cov = np.linalg.inv(Aw.T @ Aw) * sse / df
            se = np.sqrt(np.diag(cov))
            t = beta / se
            pv = 2 * stats.t.sf(np.abs(t), df)
            ybar = np.sum(sw * y) / np.sum(sw) if icpt else 0.0
            sst = float(np.sum(sw * (y - ybar) ** 2))
            r2 = 1 - sse / sst
            adj = 1 - (1 - r2) * ((n - 1) if icpt else n) / df
            return {"k": kind, "icpt": int(icpt), "n": n, "p": p, "x": L(X), "y": L(y), "beta": L(beta), "se": L(se), "t": L(t), "pv": L(pv), "r2": r2, "adj": adj, "s2": sse / df, **({} if w is None else {"w": L(w)})}
        xm = X.mean(0) if icpt else np.zeros(p)
        ym = y.mean() if icpt else 0.0
        Xc, yc = X - xm, y - ym
        b = np.linalg.solve(Xc.T @ Xc + lam * np.eye(p), Xc.T @ yc)
        b0 = ym - xm @ b
        return {"k": kind, "icpt": int(icpt), "n": n, "p": p, "x": L(X), "y": L(y), "lam": lam,
                "beta": L(np.concatenate([[b0], b]) if icpt else b)}

    X = rng_.normal(size=(60, 3)); X[:, 2] += 0.5 * X[:, 0]
    y = 1.5 + X @ np.array([2.0, -1.0, 0.5]) + rng_.normal(scale=0.7, size=60)
    rows.append(ols_row("ols", X, y))
    rows.append(ols_row("ols", X, y, icpt=False))
    w = rng_.uniform(0.2, 3.0, size=60)
    rows.append(ols_row("wls", X, y, w=w))
    rows.append(ols_row("ridge", X, y, lam=2.5))
    rows.append(ols_row("ridge", X, y, lam=2.5, icpt=False))
    # Huber regression: the same iteration as the Java code (scale = median |r| / 0.6745 each time), run to convergence
    yo = y.copy(); yo[:5] += 15.0; yo[5:8] -= 12.0
    A = np.hstack([np.ones((60, 1)), X])
    beta = np.linalg.lstsq(A, yo, rcond=None)[0]
    c = 1.345
    for _ in range(500):
        r = yo - A @ beta
        s_ = np.median(np.abs(r)) / 0.6744897501960817
        wt = np.where(np.abs(r) <= c * s_, 1.0, c * s_ / np.abs(r))
        nb = np.linalg.lstsq(A * np.sqrt(wt)[:, None], yo * np.sqrt(wt), rcond=None)[0]
        if np.max(np.abs(nb - beta) / (1 + np.abs(nb))) < 1e-14:
            beta = nb
            break
        beta = nb
    rows.append({"k": "huber", "n": 60, "p": 3, "x": L(X), "y": L(yo), "c": c, "beta": L(beta)})

    # PCA
    Z = rng_.normal(size=(200, 4)) @ np.array([[3, 1, 0, 0.2], [0, 2, 0.5, 0], [0, 0, 1, 0.1], [0, 0, 0, 0.05]]) + np.array([10, -5, 0, 100])
    for std in (False, True):
        D = Z - Z.mean(0)
        if std:
            D = D / Z.std(0, ddof=1)
        ev, V = np.linalg.eigh(D.T @ D / (len(Z) - 1))
        ev, V = ev[::-1], V[:, ::-1].copy()
        for j in range(V.shape[1]):
            big = np.argmax(np.abs(V[:, j]) > np.abs(V[:, j]).max() * (1 - 1e-12))
            if V[big, j] < 0:
                V[:, j] = -V[:, j]
        rows.append({"k": "pca", "std": int(std), "n": 200, "p": 4, "x": L(Z), "var": L(ev), "v": L(V)})

    # robust
    xs = np.concatenate([rng_.normal(5, 2, 97), [60.0, -40.0, 90.0]])
    rows.append({"k": "robust", "x": L(xs), "mad": float(stats.median_abs_deviation(xs)),
                 "madn": float(stats.median_abs_deviation(xs, scale="normal")), "trim": float(stats.trim_mean(xs, 0.1)),
                 "win": L(np.asarray(stats.mstats.winsorize(xs, limits=(0.1, 0.1)))), "wp": 0.1})
    cc = 1.345
    s_ = stats.median_abs_deviation(xs, scale="normal")
    huber = lambda m: float(np.sum(np.where(np.abs(xs - m) <= cc * s_, 0.5 * (xs - m) ** 2, cc * s_ * np.abs(xs - m) - 0.5 * (cc * s_) ** 2)))
    mu = optimize.minimize_scalar(huber, bracket=(4, 6), tol=1e-14).x
    rows.append({"k": "huberloc", "x": L(xs), "c": cc, "mu": float(mu)})
    tx = np.round(rng_.uniform(0, 10, 150), 1)  # ties in x on purpose
    ty = 2.0 * tx + 1.0 + rng_.normal(0, 1.0, 150); ty[:10] += 40
    sl = stats.theilslopes(ty, tx)
    rows.append({"k": "theilsen", "x": L(tx), "y": L(ty), "slope": float(sl.slope), "intercept": float(sl.intercept)})
    # t covariance: independent fixed-point iteration
    M = rng_.normal(size=(300, 3)) @ np.array([[1, 0.5, 0], [0, 1, 0.3], [0, 0, 0.7]]); M[:6] += 25
    nu = 4.0
    mu_ = M.mean(0); S = np.cov(M.T, bias=True)
    for _ in range(5000):
        d = M - mu_
        d2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(S), d)
        wt = (nu + 3) / (nu + d2)
        mn = (wt[:, None] * M).sum(0) / wt.sum()
        d = M - mn
        Sn = (wt[:, None, None] * np.einsum("ij,ik->ijk", d, d)).sum(0) / len(M)
        done = np.max(np.abs(Sn - S)) < 1e-15
        mu_, S = mn, Sn
        if done:
            break
    rows.append({"k": "tcov", "n": 300, "p": 3, "nu": nu, "x": L(M), "mean": L(mu_), "cov": L(S)})

    # time series
    e = rng_.normal(size=1200)
    ar = np.zeros(1200)
    for t in range(2, 1200):
        ar[t] = 3.0 + 0.6 * ar[t - 1] - 0.25 * ar[t - 2] + e[t]
    n = len(ar); d = ar - ar.mean()
    g = np.array([np.sum(d[k:] * d[:n - k]) / n for k in range(13)])
    rho = g / g[0]
    pacf = [1.0]
    for k in range(1, 13):
        R = np.array([[rho[abs(i - j)] for j in range(k)] for i in range(k)])
        pacf.append(float(np.linalg.solve(R, rho[1:k + 1])[-1]))
    R = np.array([[g[abs(i - j)] for j in range(3)] for i in range(3)])
    phi = np.linalg.solve(R, g[1:4])
    rows.append({"k": "series", "x": L(ar), "acf": L(rho), "pacf": pacf, "phi": L(phi), "s2": float(g[0] - phi @ g[1:4]), "mean": float(ar.mean())})
    seas = 2.0 * np.sin(2 * np.pi * np.arange(240) / 12) + rng_.normal(0, 0.5, 240)
    rows.append({"k": "period", "x": L(seas), "p": L(np.abs(np.fft.rfft(seas - seas.mean())) ** 2 / 240)})

    # GARCH(1,1): simulate, then maximise the Gaussian likelihood with scipy (different start and parametrisation)
    n = 2000
    om, al, be = 2e-6, 0.08, 0.90
    r = np.zeros(n); h = om / (1 - al - be)
    zz = rng_.normal(size=n)
    for t in range(n):
        r[t] = np.sqrt(h) * zz[t]
        h = om + al * r[t] ** 2 + be * h

    ms = float(np.mean(r ** 2))
    zs = r / np.sqrt(ms)

    def nll(th):
        o, a, b = th
        hh = 1.0; s = 0.0
        for v in zs:
            s += np.log(2 * np.pi) + np.log(hh) + v * v / hh
            hh = o + a * v * v + b * hh
        return 0.5 * s
    best = None
    for start in ([0.05, 0.05, 0.9], [0.2, 0.12, 0.7], [0.01, 0.03, 0.95]):
        res = optimize.minimize(nll, start, method="SLSQP", bounds=[(1e-9, 5.0), (1e-6, 0.5), (1e-6, 0.999)],
                                constraints=[{"type": "ineq", "fun": lambda th: 0.9999 - th[1] - th[2]}],
                                options={"ftol": 1e-15, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    best.x[0] *= ms
    best.fun += len(r) * 0.5 * np.log(ms)
    rows.append({"k": "garch", "x": L(r), "omega": float(best.x[0]), "alpha": float(best.x[1]), "beta": float(best.x[2]), "ll": float(-best.fun)})
    emit(TABLES / "s6.jsonl", rows)


def s7():
    """Seeded data and the answers of independent numpy / scipy formulations of the value-at-risk, aggregation and backtest definitions."""
    import numpy as np
    from scipy import stats, integrate
    rng_ = np.random.default_rng(20261213)
    rows = []
    L = lambda a: [float(v) for v in np.asarray(a).ravel()]

    def hist(pnl, c):
        n = len(pnl)
        s = np.sort(pnl)                      # worst first
        t = n * (1 - c)
        t = round(t) if abs(t - round(t)) <= 1e-9 * max(1, t) else t
        k = max(1, int(np.ceil(t)))
        kth = -s[k - 1]
        fl = int(np.floor(t))
        if fl < 1:
            interp = -s[0]
        else:
            f = t - fl
            interp = -((1 - f) * s[fl - 1] + f * s[min(fl, n - 1)]) if f != 0 else -s[fl - 1]
        es_k = -float(np.mean(s[:k]))
        # fractional ES as -(1/alpha) * integral of the empirical quantile function over (0, alpha)
        edges = np.arange(n + 1) / n
        alpha = 1 - c
        mass = np.clip(np.minimum(edges[1:], alpha) - edges[:-1], 0, None)
        es_f = -float(np.sum(mass * s) / alpha) if t >= 1 else -s[0]
        return kth, interp, es_k, es_f

    for n in (500, 253, 1000, 97):
        pnl = rng_.standard_t(5, n) * 1.2e5 + 3e3
        for c in (0.99, 0.975, 0.95, 0.999):
            kth, interp, es_k, es_f = hist(pnl, c)
            rows.append({"k": "var", "n": n, "c": c, "pnl": L(pnl), "kth": kth, "interp": interp, "esk": es_k, "esf": es_f})

    # weighted scenarios
    n = 300
    pnl = rng_.standard_normal(n) * 1e4
    lam = 0.98
    age = np.arange(n)[::-1]
    w = lam ** age * (1 - lam) / (1 - lam ** n)
    rnd = rng_.random(n) + 0.1
    for name, ww in (("age", w), ("random", rnd)):
        for c in (0.99, 0.95, 0.9):
            order = np.argsort(pnl, kind="stable")
            tot = ww.sum()
            mass = (1 - c) * tot
            cum = np.cumsum(ww[order])
            j = int(np.searchsorted(cum, mass * (1 - 1e-12), side="left"))
            var = -pnl[order[j]]
            before = cum[j - 1] if j > 0 else 0.0
            take = np.concatenate([ww[order][:j], [mass - before]])
            es = -float(np.sum(take * pnl[order][: j + 1]) / mass)
            rows.append({"k": "wvar", "name": name, "c": c, "pnl": L(pnl), "w": L(ww), "var": float(var), "es": es})
    rows.append({"k": "age", "n": 10, "lam": 0.9, "w": L(0.9 ** np.arange(9, -1, -1) * 0.1 / (1 - 0.9 ** 10))})

    # components
    for n, m, c in ((400, 5, 0.99), (250, 4, 0.975), (333, 6, 0.95)):
        P = rng_.standard_normal((n, m)) * np.array([1, 2, 3, 1.5, 0.5, 2.5][:m]) * 1e4
        tot = P.sum(1)
        s_order = np.argsort(tot, kind="stable")
        t = n * (1 - c)
        t = round(t) if abs(t - round(t)) <= 1e-9 * max(1, t) else t
        k = max(1, int(np.ceil(t)))
        comp_k = -P[s_order[k - 1]]
        fl = int(np.floor(t)); f = t - fl
        comp_i = -P[s_order[fl - 1]] if f == 0 else -((1 - f) * P[s_order[fl - 1]] + f * P[s_order[fl]])
        es_wk = -P[s_order[:k]].mean(0)
        comp_f = -(P[s_order[:fl]].sum(0) + f * (P[s_order[fl]] if f else 0)) / t
        rows.append({"k": "comp", "n": n, "m": m, "c": c, "p": L(P), "kth": L(comp_k), "interp": L(comp_i), "esk": L(es_wk), "esf": L(comp_f)})

    # parametric
    for c in (0.9, 0.95, 0.99, 0.999):
        for nu in (3.0, 4.5, 10.0, 60.0):
            mu, sg = 250.0, 1.7e4
            sc = sg * np.sqrt((nu - 2) / nu)
            q = stats.t.ppf(c, nu)
            tail = integrate.quad(lambda x: x * stats.t.pdf(x, nu), q, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0] / (1 - c)
            rows.append({"k": "tvar", "c": c, "nu": nu, "mu": mu, "sg": sg, "var": float(-mu + sc * q), "es": float(-mu + sc * tail)})
        z = stats.norm.ppf(c)
        mu, sg = -120.0, 9.5e3
        rows.append({"k": "nvar", "c": c, "mu": mu, "sg": sg, "var": float(-mu + sg * z), "es": float(-mu + sg * stats.norm.pdf(z) / (1 - c))})
        for S, K in ((0.0, 0.0), (-0.4, 1.5), (0.3, 0.8), (-0.8, 3.0)):
            zc = z + (z * z - 1) * S / 6 + (z ** 3 - 3 * z) * K / 24 - (2 * z ** 3 - 5 * z) * S * S / 36
            slope = 1 + z * S / 3 + (3 * z * z - 3) * K / 24 - (6 * z * z - 5) * S * S / 36
            rows.append({"k": "cf", "c": c, "mu": 0.0, "sg": 1.0, "S": S, "K": K, "var": float(-0.0 + zc), "ok": int(slope > 0)})

    # aggregation
    def corr(m):
        A = rng_.standard_normal((m, m + 3))
        C = A @ A.T
        d = np.sqrt(np.diag(C))
        return C / d[:, None] / d[None, :]
    for m in (1, 2, 5, 12):
        R = corr(m)
        w = rng_.standard_normal(m) * 100
        K = float(np.sqrt(w @ R @ w))
        rows.append({"k": "agg", "m": m, "r": L(R), "w": L(w), "K": K, "parts": L(w * (R @ w) / K)})
    sizes = (3, 4, 2)
    Rs = [corr(m) for m in sizes]
    ws = [rng_.standard_normal(m) * 50 for m in sizes]
    G = corr(3) * 0.5
    np.fill_diagonal(G, 1.0)
    for clamp in (0, 1):
        Ks = [float(np.sqrt(w @ R @ w)) for w, R in zip(ws, Rs)]
        Ss = [float(np.clip(w.sum(), -K, K)) if clamp else float(w.sum()) for w, K in zip(ws, Ks)]
        q = sum(K * K for K in Ks) + sum(G[i, j] * Ss[i] * Ss[j] for i in range(3) for j in range(3) if i != j)
        rows.append({"k": "bucket", "clamp": clamp, "sizes": [float(s) for s in sizes], "w": L(np.concatenate(ws)), "r": L(np.concatenate([R.ravel() for R in Rs])),
                     "g": L(G), "K": Ks, "S": Ss, "total": float(np.sqrt(q))})

    # traffic light: the zone of every exception count, from the binomial cdf rounded to the four digits of the table
    for n, c in ((250, 0.99), (500, 0.99), (250, 0.95), (1000, 0.975)):
        zones = []
        for x in range(0, 61):
            cum = stats.binom.cdf(x, n, 1 - c)
            zones.append(0 if cum < 0.95 else (1 if round(cum, 4) < 0.9999 else 2))
        rows.append({"k": "zone", "n": n, "c": c, "zones": [float(z) for z in zones]})
    emit(TABLES / "s7.jsonl", rows)


def s8():
    """Interpolation, least-squares, linear-program and quadratic-program tables from scipy (seeded)."""
    import numpy as np
    from scipy import interpolate, optimize
    rng_ = np.random.default_rng(20261214)
    rows = []
    L = lambda a: [float(v) for v in np.asarray(a).ravel()]

    # curves: values, slopes and integrals of every kind, inside the nodes and beyond (flat and tangent extrapolation)
    for n in (2, 3, 4, 9):
        x = np.sort(rng_.uniform(0.1, 10.0, n))
        x = x + np.arange(n) * 0.2  # keep the gaps away from zero
        y = rng_.uniform(0.5, 5.0, n)
        q = np.concatenate([np.linspace(x[0], x[-1], 23), [x[0] - 0.7, x[-1] + 1.3]])
        lo, hi = x[0] + 0.1, x[-1] - 0.05
        lin = interpolate.interp1d(x, y)
        loglin = interpolate.interp1d(x, np.log(y))
        splines = {
            "NATURAL_CUBIC": interpolate.CubicSpline(x, y, bc_type="natural") if n > 2 else None,
            "NOT_A_KNOT_CUBIC": interpolate.CubicSpline(x, y) if n > 2 else None,
            "MONOTONE_CUBIC": interpolate.PchipInterpolator(x, y) if n > 2 else None,
        }
        inside = q[:-2]
        seg = np.minimum(np.searchsorted(x, inside, side="right") - 1, n - 2)
        gap = np.diff(x)
        for kind in ("LINEAR", "LOG_LINEAR", "NATURAL_CUBIC", "NOT_A_KNOT_CUBIC", "MONOTONE_CUBIC"):
            sp = splines.get(kind)
            if kind == "LINEAR" or (sp is None and kind != "LOG_LINEAR"):  # two nodes: every cubic kind is the line
                val = lin(inside)
                slope = (np.diff(y) / gap)[seg]
                inner = np.unique(np.concatenate([[lo, hi], x[(x > lo) & (x < hi)]]))
                integ = float(np.trapezoid(lin(inner), inner))
            elif kind == "LOG_LINEAR":
                val = np.exp(loglin(inside))
                lg = np.log(y)
                sl = np.diff(lg) / gap
                slope = sl[seg] * val
                integ = 0.0
                for i in range(n - 1):
                    a0, a1 = max(lo, x[i]), min(hi, x[i + 1])
                    if a1 > a0:
                        ya, yb = np.exp(lg[i] + sl[i] * (a0 - x[i])), np.exp(lg[i] + sl[i] * (a1 - x[i]))
                        integ += (yb - ya) / sl[i] if abs(sl[i]) > 1e-14 else ya * (a1 - a0)
            else:
                val = sp(inside)
                slope = sp.derivative()(inside)
                integ = float(sp.antiderivative()(hi) - sp.antiderivative()(lo))
            rows.append({"k": "curve", "kind": kind, "x": L(x), "y": L(y), "q": L(inside), "v": L(val), "slope": L(slope),
                         "lo": float(lo), "hi": float(hi), "integral": float(integ)})

    # surfaces: bicubic not-a-knot against RectBivariateSpline, natural bicubic as spline of natural splines, bilinear
    for nx, ny in ((4, 5), (6, 7), (3, 4)):
        x = np.cumsum(rng_.uniform(0.5, 2.0, nx))
        y = np.cumsum(rng_.uniform(0.5, 2.0, ny))
        z = rng_.uniform(-2, 2, (nx, ny))
        px = rng_.uniform(x[0], x[-1], 12)
        py = rng_.uniform(y[0], y[-1], 12)
        kx, ky = min(3, nx - 1), min(3, ny - 1)
        rb = interpolate.RectBivariateSpline(x, y, z, kx=kx, ky=ky, s=0)
        rows.append({"k": "surf", "kind": "NOT_A_KNOT_CUBIC", "x": L(x), "y": L(y), "z": L(z), "px": L(px), "py": L(py), "v": L(rb.ev(px, py)),
                     "dx": L(rb.ev(px, py, dx=1)), "dy": L(rb.ev(px, py, dy=1))})
        lin = interpolate.RegularGridInterpolator((x, y), z)
        rows.append({"k": "surf", "kind": "LINEAR", "x": L(x), "y": L(y), "z": L(z), "px": L(px), "py": L(py), "v": L(lin(np.column_stack([px, py]))),
                     "dx": [], "dy": []})
        nat = []
        for a, b in zip(px, py):
            col = [float(interpolate.CubicSpline(y, z[i], bc_type="natural")(b)) for i in range(nx)]
            nat.append(float(interpolate.CubicSpline(x, col, bc_type="natural")(a)))
        rows.append({"k": "surf", "kind": "NATURAL_CUBIC", "x": L(x), "y": L(y), "z": L(z), "px": L(px), "py": L(py), "v": nat, "dx": [], "dy": []})

    # least squares: exponential decay with noise and a rational model, from scipy least_squares (method lm)
    for name, model, truth, x0 in (
            ("exp", lambda p, t: p[0] * np.exp(-p[1] * t) + p[2], (2.5, 1.3, 0.5), (1.0, 1.0, 0.0)),
            ("rat", lambda p, t: p[0] * t / (p[1] + t), (3.0, 0.7), (1.0, 1.0))):
        t = np.linspace(0.1, 4, 40)
        y = model(truth, t) + rng_.normal(0, 0.02, t.size)
        sol = optimize.least_squares(lambda p: model(p, t) - y, x0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
        rows.append({"k": "lsq", "model": name, "t": L(t), "y": L(y), "start": list(x0), "p": L(sol.x), "cost": float(sol.cost)})

    # linear programs: random feasible bounded problems, objective from HiGHS
    made = 0
    while made < 6:
        n, mu, me = int(rng_.integers(3, 8)), int(rng_.integers(2, 6)), int(rng_.integers(0, 2))
        A = rng_.uniform(0, 3, (mu, n))
        b = A @ rng_.uniform(0.2, 2, n) + rng_.uniform(0.1, 1, mu)
        c = rng_.uniform(-2, 1, n)
        Ae = rng_.uniform(0, 2, (me, n)) if me else None
        be = Ae @ rng_.uniform(0.1, 1.0, n) if me else None
        res = optimize.linprog(c, A_ub=A, b_ub=b, A_eq=Ae, b_eq=be, bounds=(0, None), method="highs")
        if res.status != 0:
            continue
        made += 1
        rows.append({"k": "lp", "n": n, "c": L(c), "a": L(A), "b": L(b), "mu": mu, "me": me, "ae": L(Ae) if me else [], "be": L(be) if me else [], "value": float(res.fun)})

    # quadratic programs: long-only minimum variance with a target return and a budget
    for n in (3, 5, 8):
        F = rng_.normal(0, 1, (n, n))
        H = F @ F.T / n + 0.05 * np.eye(n)
        mu_ = rng_.uniform(0.01, 0.1, n)
        target = float(np.quantile(mu_, 0.6))
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, {"type": "ineq", "fun": lambda w: mu_ @ w - target}]
        res = optimize.minimize(lambda w: 0.5 * w @ H @ w, np.full(n, 1 / n), jac=lambda w: H @ w, bounds=[(0, None)] * n, constraints=cons,
                                method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
        rows.append({"k": "qp", "n": n, "h": L(H), "mu": L(mu_), "target": target, "value": float(res.fun), "w": L(res.x)})
    emit(TABLES / "s8.jsonl", rows)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"tables": tables, "sobol": sobol, "rng": rng, "s6": s6, "s7": s7, "s8": s8}.get(cmd, lambda: print(__doc__))()
