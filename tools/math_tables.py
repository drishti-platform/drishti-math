#!/usr/bin/env python3
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
# Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
"""Writes the reference tables the tests of the special functions, distributions and generators compare against.

  python tools/math_tables.py tables   JSONL tables from mpmath at 40 digits (java/math-core/src/test/resources/tables/)
  python tools/math_tables.py sobol    the Joe-Kuo direction numbers (first 1024 dimensions) from the data file of scipy,
                                       and the known-answer points of scipy.stats.qmc.Sobol (unscrambled)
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
SOBOL_DATA = ROOT / "java/math-core/src/main/resources/com/ash/drishtiplatform/math/sim/sobol-joe-kuo.txt"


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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"tables": tables, "sobol": sobol, "rng": rng}.get(cmd, lambda: print(__doc__))()
