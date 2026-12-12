<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->

# ParametricVar

## `double normalVar(double mean, double sigma, double c)`

The normal value-at-risk `-mean + sigma z(c)`, with `z` the standard normal quantile.

- since: 0.1.0
- complexity: O(1) time and memory
- accuracy: relative 1e-13, the accuracy of the normal quantile; checked against scipy.stats.norm and Commons Math

## `double normalExpectedShortfall(double mean, double sigma, double c)`

The normal expected shortfall `-mean + sigma phi(z(c)) / (1 - c)`.

- since: 0.1.0
- complexity: O(1) time and memory
- accuracy: relative 1e-13; checked against the closed form with scipy.stats.norm

## `double studentTVar(double mean, double sigma, double nu, double c)`

The value-at-risk of a Student t distribution with `nu` degrees of freedom scaled so that its standard deviation is `sigma`: `-mean + sigma sqrt((nu - 2) / nu) t(c; nu)`. As `nu` grows it tends to `normalVar`.

- since: 0.1.0
- complexity: O(1) time and memory (a few incomplete-beta evaluations for the quantile)
- accuracy: relative 1e-12, the accuracy of the Student quantile; checked against scipy.stats.t and Commons Math

## `double studentTExpectedShortfall(double mean, double sigma, double nu, double c)`

The expected shortfall of the scaled Student t: `-mean + s f(q) (nu + q^2) / ((nu - 1)(1 - c))` for `q = t(c; nu)`, `s = sigma sqrt((nu - 2)/nu)`.

- since: 0.1.0
- complexity: O(1) time and memory
- accuracy: relative 1e-12; checked against numerical integration of the tail with scipy.stats.t

## `double cornishFisherVar(double mean, double sigma, double skewness, double excessKurtosis, double c)`

The Cornish-Fisher value-at-risk: the normal quantile `z` corrected for skewness `S` and excess kurtosis `K`, `z + (z^2 - 1) S / 6 + (z^3 - 3z) K / 24 - (2 z^3 - 5 z) S^2 / 36`, then `-mean + sigma z_cf`. The expansion is only usable while it is increasing in `z`; where the derivative at `z` is not positive (heavy skewness or kurtosis) the call is refused in words.

- since: 0.1.0
- complexity: O(1) time and memory
- accuracy: the polynomial is evaluated exactly to rounding; checked against the formula in numpy with scipy.stats.norm quantiles

## `double normalPortfolioVar(Vec exposures, Mat cov, double c)`

The normal value-at-risk of a portfolio of exposures `w` with covariance `cov` of the risk factors, mean zero: `z(c) sqrt(w' cov w)`.

- since: 0.1.0
- complexity: O(m^2) time, O(m) memory for m exposures
- accuracy: relative 1e-13; checked against numpy on a seeded covariance matrix

## `double[] componentNormalVar(Vec exposures, Mat cov, double c)`

The component value-at-risk of each exposure under the normal model: `z(c) w_i (cov w)_i / sqrt(w' cov w)`. The components add up to `normalPortfolioVar` and each is the derivative of it with respect to scaling that exposure (Euler allocation).

- since: 0.1.0
- complexity: O(m^2) time, O(m) memory
- accuracy: sum equals normalPortfolioVar to 1e-13 relative (tested)
