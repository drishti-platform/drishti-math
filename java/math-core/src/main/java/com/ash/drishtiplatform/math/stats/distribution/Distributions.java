/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.distribution;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.special.Special;

/**
 * Factories of the distributions: normal, Student's t, chi-squared, F, gamma, beta, lognormal, exponential, Weibull, generalised extreme
 * value (GEV), generalised Pareto (GPD), binomial and Poisson. The functions of each are in {@link Distribution}; the formulae, the
 * algorithms and the accuracy are in the statistics guide. A parameter outside its domain is refused in words.
 */
public final class Distributions {
    private static final double EULER = 0.5772156649015329;

    private Distributions() {
    }

    private static void positive(String what, double v) {
        if (!(v > 0) || Double.isInfinite(v)) {
            throw new MathException(what + " must be positive and finite: " + v);
        }
    }

    private static void finite(String what, double v) {
        if (Double.isNaN(v) || Double.isInfinite(v)) {
            throw new MathException(what + " must be a finite number: " + v);
        }
    }

    private static String fmt(String n, double... p) {
        StringBuilder b = new StringBuilder(n).append('(');
        for (int i = 0; i < p.length; i++) {
            b.append(i > 0 ? ", " : "").append(p[i]);
        }
        return b.append(')').toString();
    }

    /** Normal distribution with mean {@code mu} and standard deviation {@code sigma}. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(1) per function call, O(1) memory",
            accuracy = "cdf relative 3e-15 in both tails, quantile relative 2e-15, tested against mpmath")
    public static Distribution normal(double mu, double sigma) {
        finite("mu", mu);
        positive("sigma", sigma);
        return new Normal(mu, sigma);
    }

    /** Student's t distribution with {@code nu} degrees of freedom (real, positive). */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(nu)) per cdf call, a few cdf calls per quantile",
            accuracy = "cdf and pdf relative 1e-12 for nu from 1 to 400 (worst measured 1.2e-13), quantile relative 1e-11 (worst measured 7e-15); tested against mpmath")
    public static Distribution studentT(double nu) {
        positive("nu", nu);
        return new StudentT(nu);
    }

    /** Chi-squared distribution with {@code k} degrees of freedom (real, positive): the gamma distribution with shape k/2 and scale 2. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(k)) per cdf call",
            accuracy = "as the gamma distribution")
    public static Distribution chiSquared(double k) {
        positive("k", k);
        return new Gamma(k / 2, 2, "chiSquared(" + k + ")");
    }

    /** F distribution with {@code d1} and {@code d2} degrees of freedom (real, positive). */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(max(d1, d2))) per cdf call",
            accuracy = "cdf and pdf relative 1e-12 (worst measured 7e-15), quantile relative 1e-11 (worst measured 8e-15); tested against mpmath")
    public static Distribution fDist(double d1, double d2) {
        positive("d1", d1);
        positive("d2", d2);
        return new FDist(d1, d2);
    }

    /** Gamma distribution with shape {@code shape} and scale {@code scale} (mean shape times scale). */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(shape)) per cdf call",
            accuracy = "cdf and pdf relative 1e-12 for shape from 0.5 to 400 (worst measured 5e-14), quantile relative 1e-11 (worst measured 5e-15); tested against mpmath")
    public static Distribution gamma(double shape, double scale) {
        positive("shape", shape);
        positive("scale", scale);
        return new Gamma(shape, scale, fmt("gamma", shape, scale));
    }

    /** Beta distribution on (0, 1) with shapes {@code a} and {@code b}. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(max(a, b))) per cdf call",
            accuracy = "cdf and pdf relative 1e-12 for shapes from 0.5 to 70 (worst measured 1.4e-14), quantile relative 1e-11; the tables stop at 70, the cdf grid of Special.regularizedBeta goes to 1e3")
    public static Distribution beta(double a, double b) {
        positive("a", a);
        positive("b", b);
        return new Beta(a, b);
    }

    /** Lognormal distribution: exp(X) for X normal with mean {@code mu} and standard deviation {@code sigma}. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(1) per call", accuracy = "as the normal distribution on the log scale")
    public static Distribution lognormal(double mu, double sigma) {
        finite("mu", mu);
        positive("sigma", sigma);
        return new LogNormal(mu, sigma);
    }

    /** Exponential distribution with rate {@code rate} (mean 1 / rate). */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(1) per call", accuracy = "relative 1e-15 (log1p and expm1 forms)")
    public static Distribution exponential(double rate) {
        positive("rate", rate);
        return new Exponential(rate);
    }

    /** Weibull distribution with shape {@code shape} and scale {@code scale}. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(1) per call", accuracy = "relative 1e-14 (log1p and expm1 forms)")
    public static Distribution weibull(double shape, double scale) {
        positive("shape", shape);
        positive("scale", scale);
        return new Weibull(shape, scale);
    }

    /** Generalised extreme value distribution (location {@code mu}, scale {@code sigma}, shape {@code xi}; xi = 0 is the Gumbel distribution). */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(1) per call", accuracy = "cdf, pdf and quantile relative 1e-12 (worst measured 1e-15); tested against mpmath")
    public static Distribution gev(double mu, double sigma, double xi) {
        finite("mu", mu);
        positive("sigma", sigma);
        finite("xi", xi);
        return new Gev(mu, sigma, xi);
    }

    /** Generalised Pareto distribution of the excesses over {@code mu} (scale {@code sigma}, shape {@code xi}; xi = 0 is the exponential distribution). */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(1) per call", accuracy = "cdf, pdf and quantile relative 1e-12 (worst measured 4e-16); tested against mpmath")
    public static Distribution gpd(double mu, double sigma, double xi) {
        finite("mu", mu);
        positive("sigma", sigma);
        finite("xi", xi);
        return new Gpd(mu, sigma, xi);
    }

    /** Binomial distribution: the number of successes in {@code n} trials of probability {@code p}. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(n)) per cdf call, a few cdf calls per quantile",
            accuracy = "mass relative 1e-12 (saddle-point form, worst measured 1.3e-13), cdf relative 1e-12 (through the incomplete beta, worst measured 1.6e-14); quantile exact; tested against mpmath")
    public static Distribution binomial(int n, double p) {
        if (n < 0) {
            throw new MathException("the number of trials must not be negative: " + n);
        }
        if (!(p >= 0 && p <= 1)) {
            throw new MathException("the probability must lie in [0, 1]: " + p);
        }
        return new Binomial(n, p);
    }

    /** Poisson distribution with mean {@code lambda}. */
    @MathFunction(family = "Distributions", since = "0.1.0", complexity = "O(sqrt(lambda)) per cdf call, a few cdf calls per quantile",
            accuracy = "mass relative 1e-12 (saddle-point form, worst measured 3.5e-14), cdf relative 1e-12 (through the incomplete gamma); quantile exact; tested against mpmath")
    public static Distribution poisson(double lambda) {
        positive("lambda", lambda);
        return new Poisson(lambda);
    }

    // ----------------------------------------------------------------------------------------------------------------------------------

    private abstract static class Base implements Distribution {
        private final String name;

        Base(String name) {
            this.name = name;
        }

        @Override
        public String name() {
            return name;
        }

        @Override
        public boolean isDiscrete() {
            return false;
        }

        /** Checks p and handles the ends; returns NaN when the caller must go on. */
        static boolean badP(double p) {
            return p != p || p < 0 || p > 1;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static final class Normal extends Base {
        private final double mu;
        private final double sigma;

        Normal(double mu, double sigma) {
            super(fmt("normal", mu, sigma));
            this.mu = mu;
            this.sigma = sigma;
        }

        @Override
        public double pdf(double x) {
            double z = (x - mu) / sigma;
            return Math.exp(-0.5 * z * z) / (Special.SQRT_2PI * sigma);
        }

        @Override
        public double logPdf(double x) {
            double z = (x - mu) / sigma;
            return -0.5 * z * z - Special.LN_SQRT_2PI - Math.log(sigma);
        }

        @Override
        public double cdf(double x) {
            return Special.normalCdf((x - mu) / sigma);
        }

        @Override
        public double survival(double x) {
            return Special.normalCdf((mu - x) / sigma);
        }

        @Override
        public double quantile(double p) {
            return badP(p) ? Double.NaN : mu + sigma * Special.normalQuantile(p);
        }

        @Override
        public double mean() {
            return mu;
        }

        @Override
        public double variance() {
            return sigma * sigma;
        }
    }

    private static final class StudentT extends Base {
        private final double nu;
        private final double lognorm;

        StudentT(double nu) {
            super(fmt("studentT", nu));
            this.nu = nu;
            this.lognorm = Special.lnGamma((nu + 1) / 2) - Special.lnGamma(nu / 2) - 0.5 * Math.log(nu * Math.PI);
        }

        @Override
        public double pdf(double x) {
            return Math.exp(logPdf(x));
        }

        @Override
        public double logPdf(double x) {
            return lognorm - (nu + 1) / 2 * Math.log1p(x * x / nu);
        }

        private double tail(double t) { // P(T > t) for t >= 0
            return 0.5 * Special.regularizedBeta(nu / (nu + t * t), nu / 2, 0.5);
        }

        @Override
        public double cdf(double x) {
            if (x != x) {
                return x;
            }
            return x < 0 ? tail(-x) : 1 - tail(x);
        }

        @Override
        public double survival(double x) {
            return x < 0 ? 1 - tail(-x) : tail(x);
        }

        @Override
        public double quantile(double p) {
            if (badP(p)) {
                return Double.NaN;
            }
            if (p == 0 || p == 1) {
                return p == 0 ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
            }
            if (p == 0.5) {
                return 0;
            }
            double q = Math.min(p, 1 - p);
            double t;
            if (nu == 1) {
                t = 1 / Math.tan(Math.PI * q);
            } else if (nu == 2) {
                t = Math.sqrt(1 / (2 * q * (1 - q)) - 2);
            } else {
                double z = -Special.normalQuantile(q);
                double x0 = nu > 2 ? z * Math.sqrt(nu / (nu - 2)) + 0.1 : z + 1;
                t = Special.solve(x -> tail(x) - q, x -> -Math.exp(logPdf(x)), false, x0, 0, Double.POSITIVE_INFINITY, q);
            }
            return p < 0.5 ? -t : t;
        }

        @Override
        public double mean() {
            return nu > 1 ? 0 : Double.NaN;
        }

        @Override
        public double variance() {
            return nu > 2 ? nu / (nu - 2) : (nu > 1 ? Double.POSITIVE_INFINITY : Double.NaN);
        }
    }

    private static final class Gamma extends Base {
        private final double k;
        private final double theta;

        Gamma(double k, double theta, String name) {
            super(name);
            this.k = k;
            this.theta = theta;
        }

        @Override
        public double pdf(double x) {
            return x < 0 ? 0 : Special.gammaPdf(k, x / theta) / theta;
        }

        @Override
        public double cdf(double x) {
            return x <= 0 ? 0 : Special.regularizedGammaP(k, x / theta);
        }

        @Override
        public double survival(double x) {
            return x <= 0 ? 1 : Special.regularizedGammaQ(k, x / theta);
        }

        @Override
        public double quantile(double p) {
            return badP(p) ? Double.NaN : theta * Special.inverseRegularizedGammaP(k, p);
        }

        @Override
        public double mean() {
            return k * theta;
        }

        @Override
        public double variance() {
            return k * theta * theta;
        }
    }

    private static final class Beta extends Base {
        private final double a;
        private final double b;

        Beta(double a, double b) {
            super(fmt("beta", a, b));
            this.a = a;
            this.b = b;
        }

        @Override
        public double pdf(double x) {
            return Special.betaPdf(a, b, x);
        }

        @Override
        public double cdf(double x) {
            return x <= 0 ? 0 : (x >= 1 ? 1 : Special.regularizedBeta(x, a, b));
        }

        @Override
        public double survival(double x) {
            return x <= 0 ? 1 : (x >= 1 ? 0 : Special.regularizedBetaUpper(x, a, b));
        }

        @Override
        public double quantile(double p) {
            return badP(p) ? Double.NaN : Special.inverseRegularizedBeta(p, a, b);
        }

        @Override
        public double mean() {
            return a / (a + b);
        }

        @Override
        public double variance() {
            return a * b / ((a + b) * (a + b) * (a + b + 1));
        }
    }

    private static final class FDist extends Base {
        private final double d1;
        private final double d2;

        FDist(double d1, double d2) {
            super(fmt("fDist", d1, d2));
            this.d1 = d1;
            this.d2 = d2;
        }

        @Override
        public double pdf(double x) {
            if (x <= 0) {
                return x == 0 && d1 < 2 ? Double.POSITIVE_INFINITY : (x == 0 && d1 == 2 ? 1 : 0);
            }
            double s = d1 * x + d2;
            return Special.betaPdf(d1 / 2, d2 / 2, d1 * x / s) * d1 * d2 / (s * s);
        }

        @Override
        public double cdf(double x) {
            return x <= 0 ? 0 : Special.regularizedBeta(d1 * x / (d1 * x + d2), d1 / 2, d2 / 2);
        }

        @Override
        public double survival(double x) {
            return x <= 0 ? 1 : Special.regularizedBeta(d2 / (d1 * x + d2), d2 / 2, d1 / 2);
        }

        @Override
        public double quantile(double p) {
            if (badP(p)) {
                return Double.NaN;
            }
            if (p == 0 || p == 1) {
                return p == 0 ? 0 : Double.POSITIVE_INFINITY;
            }
            if (p <= 0.5) {
                double y = Special.inverseRegularizedBeta(p, d1 / 2, d2 / 2);
                return d2 * y / (d1 * (1 - y));
            }
            double y = Special.inverseRegularizedBeta(1 - p, d2 / 2, d1 / 2);
            return d2 * (1 - y) / (d1 * y);
        }

        @Override
        public double mean() {
            return d2 > 2 ? d2 / (d2 - 2) : (d2 > 1 ? Double.POSITIVE_INFINITY : Double.NaN);
        }

        @Override
        public double variance() {
            return d2 > 4 ? 2 * d2 * d2 * (d1 + d2 - 2) / (d1 * (d2 - 2) * (d2 - 2) * (d2 - 4)) : (d2 > 2 ? Double.POSITIVE_INFINITY : Double.NaN);
        }
    }

    private static final class LogNormal extends Base {
        private final double mu;
        private final double sigma;

        LogNormal(double mu, double sigma) {
            super(fmt("lognormal", mu, sigma));
            this.mu = mu;
            this.sigma = sigma;
        }

        @Override
        public double pdf(double x) {
            if (x <= 0) {
                return 0;
            }
            double z = (Math.log(x) - mu) / sigma;
            return Math.exp(-0.5 * z * z) / (Special.SQRT_2PI * sigma * x);
        }

        @Override
        public double cdf(double x) {
            return x <= 0 ? 0 : Special.normalCdf((Math.log(x) - mu) / sigma);
        }

        @Override
        public double survival(double x) {
            return x <= 0 ? 1 : Special.normalCdf((mu - Math.log(x)) / sigma);
        }

        @Override
        public double quantile(double p) {
            return badP(p) ? Double.NaN : Math.exp(mu + sigma * Special.normalQuantile(p));
        }

        @Override
        public double mean() {
            return Math.exp(mu + sigma * sigma / 2);
        }

        @Override
        public double variance() {
            return Math.expm1(sigma * sigma) * Math.exp(2 * mu + sigma * sigma);
        }
    }

    private static final class Exponential extends Base {
        private final double rate;

        Exponential(double rate) {
            super(fmt("exponential", rate));
            this.rate = rate;
        }

        @Override
        public double pdf(double x) {
            return x < 0 ? 0 : rate * Math.exp(-rate * x);
        }

        @Override
        public double cdf(double x) {
            return x <= 0 ? 0 : -Math.expm1(-rate * x);
        }

        @Override
        public double survival(double x) {
            return x <= 0 ? 1 : Math.exp(-rate * x);
        }

        @Override
        public double quantile(double p) {
            return badP(p) ? Double.NaN : -Math.log1p(-p) / rate;
        }

        @Override
        public double mean() {
            return 1 / rate;
        }

        @Override
        public double variance() {
            return 1 / (rate * rate);
        }
    }

    private static final class Weibull extends Base {
        private final double k;
        private final double lambda;

        Weibull(double k, double lambda) {
            super(fmt("weibull", k, lambda));
            this.k = k;
            this.lambda = lambda;
        }

        @Override
        public double pdf(double x) {
            if (x < 0) {
                return 0;
            }
            double z = x / lambda;
            return x == 0 ? (k < 1 ? Double.POSITIVE_INFINITY : (k == 1 ? 1 / lambda : 0)) : k / lambda * Math.pow(z, k - 1) * Math.exp(-Math.pow(z, k));
        }

        @Override
        public double cdf(double x) {
            return x <= 0 ? 0 : -Math.expm1(-Math.pow(x / lambda, k));
        }

        @Override
        public double survival(double x) {
            return x <= 0 ? 1 : Math.exp(-Math.pow(x / lambda, k));
        }

        @Override
        public double quantile(double p) {
            return badP(p) ? Double.NaN : lambda * Math.pow(-Math.log1p(-p), 1 / k);
        }

        @Override
        public double mean() {
            return lambda * Special.gamma(1 + 1 / k);
        }

        @Override
        public double variance() {
            double g1 = Special.gamma(1 + 1 / k);
            return lambda * lambda * (Special.gamma(1 + 2 / k) - g1 * g1);
        }
    }

    private static final class Gev extends Base {
        private final double mu;
        private final double sigma;
        private final double xi;

        Gev(double mu, double sigma, double xi) {
            super(fmt("gev", mu, sigma, xi));
            this.mu = mu;
            this.sigma = sigma;
            this.xi = xi;
        }

        /** -log of the cdf: t^(-1/xi) with t = 1 + xi z, or exp(-z); infinity or 0 outside the support. */
        private double h(double x) {
            double z = (x - mu) / sigma;
            if (xi == 0) {
                return Math.exp(-z);
            }
            double t = 1 + xi * z;
            if (t <= 0) {
                return xi > 0 ? Double.POSITIVE_INFINITY : 0;
            }
            return Math.exp(-Math.log(t) / xi);
        }

        @Override
        public double pdf(double x) {
            double z = (x - mu) / sigma;
            double hx = h(x);
            if (hx == 0 || Double.isInfinite(hx)) {
                return 0;
            }
            double t = xi == 0 ? 1 : 1 + xi * z;
            return hx * Math.exp(-hx) / (sigma * t);
        }

        @Override
        public double cdf(double x) {
            return Math.exp(-h(x));
        }

        @Override
        public double survival(double x) {
            return -Math.expm1(-h(x));
        }

        @Override
        public double quantile(double p) {
            if (badP(p)) {
                return Double.NaN;
            }
            if (p == 0) {
                return xi > 0 ? mu - sigma / xi : Double.NEGATIVE_INFINITY;
            }
            if (p == 1) {
                return xi < 0 ? mu - sigma / xi : Double.POSITIVE_INFINITY;
            }
            double l = -Math.log(p);
            return xi == 0 ? mu - sigma * Math.log(l) : mu + sigma * Math.expm1(-xi * Math.log(l)) / xi;
        }

        @Override
        public double mean() {
            if (xi >= 1) {
                return Double.POSITIVE_INFINITY;
            }
            return xi == 0 ? mu + sigma * EULER : mu + sigma * (Special.gamma(1 - xi) - 1) / xi;
        }

        @Override
        public double variance() {
            if (xi >= 0.5) {
                return Double.POSITIVE_INFINITY;
            }
            if (xi == 0) {
                return sigma * sigma * Math.PI * Math.PI / 6;
            }
            double g1 = Special.gamma(1 - xi);
            return sigma * sigma * (Special.gamma(1 - 2 * xi) - g1 * g1) / (xi * xi);
        }
    }

    private static final class Gpd extends Base {
        private final double mu;
        private final double sigma;
        private final double xi;

        Gpd(double mu, double sigma, double xi) {
            super(fmt("gpd", mu, sigma, xi));
            this.mu = mu;
            this.sigma = sigma;
            this.xi = xi;
        }

        /** -log of the survival function, or infinity beyond the upper end of the support. */
        private double h(double x) {
            double z = (x - mu) / sigma;
            if (z <= 0) {
                return 0;
            }
            if (xi == 0) {
                return z;
            }
            double t = xi * z;
            return t <= -1 ? Double.POSITIVE_INFINITY : Math.log1p(t) / xi;
        }

        @Override
        public double pdf(double x) {
            double z = (x - mu) / sigma;
            if (z < 0 || (xi < 0 && z > -1 / xi)) {
                return 0;
            }
            return xi == 0 ? Math.exp(-z) / sigma : Math.exp(-(1 / xi + 1) * Math.log1p(xi * z)) / sigma;
        }

        @Override
        public double cdf(double x) {
            return -Math.expm1(-h(x));
        }

        @Override
        public double survival(double x) {
            return Math.exp(-h(x));
        }

        @Override
        public double quantile(double p) {
            if (badP(p)) {
                return Double.NaN;
            }
            if (p == 1) {
                return xi < 0 ? mu - sigma / xi : Double.POSITIVE_INFINITY;
            }
            double l = Math.log1p(-p); // log of the survival probability
            return xi == 0 ? mu - sigma * l : mu + sigma * Math.expm1(-xi * l) / xi;
        }

        @Override
        public double mean() {
            return xi >= 1 ? Double.POSITIVE_INFINITY : mu + sigma / (1 - xi);
        }

        @Override
        public double variance() {
            return xi >= 0.5 ? Double.POSITIVE_INFINITY : sigma * sigma / ((1 - xi) * (1 - xi) * (1 - 2 * xi));
        }
    }

    /** A distribution on 0, 1, 2, ...: the quantile is a search on the cdf from the normal approximation. */
    private abstract static class Discrete extends Base {
        Discrete(String name) {
            super(name);
        }

        abstract double top(); // largest value (n, or infinity)

        @Override
        public boolean isDiscrete() {
            return true;
        }

        @Override
        public double quantile(double p) {
            if (badP(p)) {
                return Double.NaN;
            }
            if (p == 0) {
                return 0;
            }
            if (p == 1) {
                return top();
            }
            double sd = Math.sqrt(variance());
            double k = Math.rint(mean() + sd * Special.normalQuantile(p));
            k = Math.min(Math.max(k, 0), top());
            if (cdf(k) >= p) {
                while (k > 0 && cdf(k - 1) >= p) {
                    k--;
                }
            } else {
                while (k < top() && cdf(k) < p) {
                    k++;
                }
            }
            return k;
        }
    }

    private static final class Binomial extends Discrete {
        private final int n;
        private final double p;

        Binomial(int n, double p) {
            super(fmt("binomial", n, p));
            this.n = n;
            this.p = p;
        }

        @Override
        double top() {
            return n;
        }

        @Override
        public double pdf(double x) {
            if (x < 0 || x > n || x != Math.rint(x)) {
                return 0;
            }
            if (p == 0) {
                return x == 0 ? 1 : 0;
            }
            if (p == 1) {
                return x == n ? 1 : 0;
            }
            double q = 1 - p;
            if (x == 0) {
                return Math.exp(n * Math.log1p(-p));
            }
            if (x == n) {
                return Math.exp(n * Math.log(p));
            }
            double lc = Special.stirlerr(n) - Special.stirlerr(x) - Special.stirlerr(n - x) - Special.bd0(x, n * p) - Special.bd0(n - x, n * q);
            return Math.exp(lc) * Math.sqrt(n / (2 * Math.PI * x * (n - x)));
        }

        @Override
        public double cdf(double x) {
            double k = Math.floor(x);
            if (k < 0) {
                return 0;
            }
            if (k >= n || p == 0) {
                return 1;
            }
            return p == 1 ? 0 : Special.regularizedBetaUpper(p, k + 1, n - k);
        }

        @Override
        public double survival(double x) {
            double k = Math.floor(x);
            if (k < 0) {
                return 1;
            }
            if (k >= n || p == 0) {
                return 0;
            }
            return p == 1 ? 1 : Special.regularizedBeta(p, k + 1, n - k);
        }

        @Override
        public double mean() {
            return n * p;
        }

        @Override
        public double variance() {
            return n * p * (1 - p);
        }
    }

    private static final class Poisson extends Discrete {
        private final double lambda;

        Poisson(double lambda) {
            super(fmt("poisson", lambda));
            this.lambda = lambda;
        }

        @Override
        double top() {
            return Double.POSITIVE_INFINITY;
        }

        @Override
        public double pdf(double x) {
            return x < 0 || x != Math.rint(x) ? 0 : Special.dpoisRaw(x, lambda);
        }

        @Override
        public double cdf(double x) {
            double k = Math.floor(x);
            return k < 0 ? 0 : Special.regularizedGammaQ(k + 1, lambda);
        }

        @Override
        public double survival(double x) {
            double k = Math.floor(x);
            return k < 0 ? 1 : Special.regularizedGammaP(k + 1, lambda);
        }

        @Override
        public double mean() {
            return lambda;
        }

        @Override
        public double variance() {
            return lambda;
        }
    }
}
