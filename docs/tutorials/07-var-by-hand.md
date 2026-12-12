---
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved. Drishti Math. Proprietary: see LICENSE.
title: "Tutorial 7: value-at-risk by hand and by the library"
needs: math-core 0.1.0
runs-as-test: java/math-examples (VarByHand), checked by DocsExamplesTest
---

<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Tutorial 7: value-at-risk by hand and by the library

Every block of code on this page is a region of `java/math-examples/.../VarByHand.java`, and the output block at the end is exactly what that class
prints; the module's tests compare the page with the code. `out` is the page's output writer. Run it yourself:

```
java/mvnw -f java/pom.xml -pl math-examples -am test
```

The maths, algorithms, accuracy and cost of every function used here are in [the quant guide](../guide/QUANT.md); the signatures are in the
[reference](../reference/README.md). The sign convention is the guide's: the input is profit and loss (loss negative), the results are losses
(a positive number is money at risk).

## 1. Twenty scenarios, by hand

Take the twenty profit and loss figures -10, -9, ..., 9. At 90 percent the tail holds `20 x (1 - 0.9) = 2` scenarios: the value-at-risk is the
2nd worst loss, 9, and the expected shortfall the mean of the two worst losses, (10 + 9) / 2 = 9.5. At 87.5 percent the tail is 2.5 scenarios, not a whole
number, and the rules differ. *Kth-worst* takes the 3rd worst loss (8). *Interpolated* goes half-way from the 2nd (9) to the 3rd (8): 8.5. The
expected shortfall either averages the 3 worst losses ((10 + 9 + 8) / 3 = 9) or the tail of mass exactly 2.5 scenarios, the two worst and half of the third,
(10 + 9 + 0.5 x 8) / 2.5 = 9.2. These are options of the same two functions (`VarRule`, `TailRule`), not different functions.

<!-- include: VarByHand#hand -->
```java
double[] twenty = new double[20];
for (int i = 0; i < 20; i++) {
    twenty[i] = (i * 7 % 20) - 10.0; // the profit and loss -10, -9, ..., 9 in a scrambled order
}
Vec small = Vec.of(twenty);
out.printf("90%%: tail of %.1f scenarios, VaR %.1f, ES %.2f%n", 20 * (1 - 0.9), Var.valueAtRisk(small, 0.9, VarRule.KTH_WORST),
        Var.expectedShortfall(small, 0.9, TailRule.FRACTIONAL));
out.printf("87.5%%: tail of 2.5 scenarios, VaR kth-worst %.1f, interpolated %.1f, ES worst-k %.4f, fractional %.4f%n",
        Var.valueAtRisk(small, 0.875, VarRule.KTH_WORST), Var.valueAtRisk(small, 0.875, VarRule.INTERPOLATED),
        Var.expectedShortfall(small, 0.875, TailRule.WORST_K), Var.expectedShortfall(small, 0.875, TailRule.FRACTIONAL));
```

## 2. A book of five positions over 509 scenarios

The positions move with one market factor plus their own noise; position 3 is a hedge (it moves against the market). The portfolio profit and loss of
a scenario is the row sum. At 99 percent the tail is `509 x 0.01 = 5.09` scenarios, so the kth-worst rule takes the 6th worst loss and the interpolated rule a
point just beyond the 5th (a weighted mean of the 5th and 6th worst); the expected shortfall of the exact tail averages the 5 worst and 0.09 of the 6th.

<!-- include: VarByHand#book -->
```java
int scenarios = 509;
int positions = 5;
double[] size = {40_000, 25_000, 15_000, 30_000, 10_000}; // the daily standard deviation of each position
Distribution normal = Distributions.normal(0, 1);
Philox4x32 gen = new Philox4x32(2026, 7);
double[] book = new double[scenarios * positions];
for (int s = 0; s < scenarios; s++) {
    double market = normal.sample(gen);
    for (int j = 0; j < positions; j++) {
        double beta = j == 3 ? -0.5 : 0.8; // position 3 is a hedge
        book[s * positions + j] = size[j] * (beta * market + 0.6 * normal.sample(gen));
    }
}
Mat pnl = Mat.rowMajor(book, scenarios, positions);
double[] total = new double[scenarios];
for (int s = 0; s < scenarios; s++) {
    total[s] = Reduce.sum(pnl.row(s));
}
Vec portfolio = Vec.of(total);
double var = Var.valueAtRisk(portfolio, 0.99, VarRule.INTERPOLATED);
double es = Var.expectedShortfall(portfolio, 0.99, TailRule.FRACTIONAL);
out.printf("%d scenarios: tail %.2f, 99%% VaR %.0f (kth-worst %.0f), 99%% ES %.0f%n", scenarios, scenarios * 0.01, var,
        Var.valueAtRisk(portfolio, 0.99, VarRule.KTH_WORST), es);
```

## 3. Where the risk comes from

The component VaR of a position is its own loss in the scenario that sets the portfolio value-at-risk (or the blend of the two, for the interpolated rule); the five
components add up to the portfolio figure, and each is the rate at which the measure grows if that position is scaled up (Euler allocation). The component ES is the
average loss of the position over the tail scenarios. The hedge has a negative component: it reduces the risk. The incremental VaR of the hedge asks the
other question: how much does the VaR change when the position is added to the rest of the book (`VaR(book) - VaR(book without it)`); here it removes about 16,000.

<!-- include: VarByHand#components -->
```java
double[] comp = Var.componentVar(pnl, 0.99, VarRule.INTERPOLATED);
double[] compEs = Var.componentExpectedShortfall(pnl, 0.99, TailRule.FRACTIONAL);
out.printf("component VaR %.0f %.0f %.0f %.0f %.0f, sum %.0f%n", comp[0], comp[1], comp[2], comp[3], comp[4], Reduce.sum(Vec.of(comp)));
out.printf("component ES  %.0f %.0f %.0f %.0f %.0f, sum %.0f%n", compEs[0], compEs[1], compEs[2], compEs[3], compEs[4], Reduce.sum(Vec.of(compEs)));
double without3 = Var.incrementalVar(Vec.of(minus(total, pnl.col(3))), pnl.col(3), 0.99, VarRule.INTERPOLATED);
out.printf("the hedge (position 3) changes the VaR by %.0f%n", without3);
```

## 4. Weighted and filtered scenarios

Recent scenarios can count more: `ageWeights` gives weights that decay by a factor per day, and `weightedValueAtRisk` and `weightedExpectedShortfall` read the
weighted order statistics (equal weights give the plain figures). The other remedy is to rescale old P&L to today's volatility: `volatilityScaled` multiplies each
scenario by the ratio of today's volatility to that of its own day, here from an EWMA of the portfolio itself (`Series.ewmaVariance`; the forecast of day `i` is `h[i]`).
The market is more volatile at the end of the sample than on average, so both figures are higher than the plain historical one.

<!-- include: VarByHand#weighted -->
```java
double[] age = Var.ageWeights(scenarios, 0.99);
out.printf("age-weighted (decay 0.99) VaR %.0f, ES %.0f%n", Var.weightedValueAtRisk(portfolio, Vec.of(age), 0.99),
        Var.weightedExpectedShortfall(portfolio, Vec.of(age), 0.99));
double[] h = Series.ewmaVariance(portfolio, 0.94, Double.NaN); // h[i] forecasts day i, h[n] is today's
double[] sigma = new double[scenarios];
for (int i = 0; i < scenarios; i++) {
    sigma[i] = Math.sqrt(h[i]);
}
double[] filtered = Var.volatilityScaled(portfolio, Vec.of(sigma), Math.sqrt(h[scenarios]));
out.printf("filtered (EWMA 0.94, volatility today %.0f against %.0f on average) VaR %.0f%n", Math.sqrt(h[scenarios]),
        Moments.mean(Vec.of(sigma)), Var.valueAtRisk(Vec.of(filtered), 0.99, VarRule.INTERPOLATED));
```

## 5. Normal, Student and Cornish-Fisher

The same mean and standard deviation give a normal value-at-risk; a Student t with 5 degrees of freedom scaled to the same standard deviation has the
heavier tail and a much larger expected shortfall; the Cornish-Fisher expansion corrects the normal quantile for the measured skewness and kurtosis (small here, so the
figure is close to the normal one).

<!-- include: VarByHand#parametric -->
```java
double mean = Moments.mean(portfolio);
double sd = Moments.stdDev(portfolio, 1);
out.printf("normal VaR %.0f, ES %.0f; Student t(5) VaR %.0f, ES %.0f%n", ParametricVar.normalVar(mean, sd, 0.99),
        ParametricVar.normalExpectedShortfall(mean, sd, 0.99), ParametricVar.studentTVar(mean, sd, 5, 0.99),
        ParametricVar.studentTExpectedShortfall(mean, sd, 5, 0.99));
double skew = Moments.skewness(portfolio, Bias.SAMPLE);
double kurt = Moments.excessKurtosis(portfolio, Bias.SAMPLE);
out.printf("Cornish-Fisher with skewness %.2f and excess kurtosis %.2f: VaR %.0f%n", skew, kurt, ParametricVar.cornishFisherVar(mean, sd, skew, kurt, 0.99));
```

## 6. A backtest

A 99 percent VaR should be exceeded on about 1 day in 100. Here 250 further days are drawn from a heavier-tailed, 70 percent more volatile world than the history; the
backtest counts the days the loss beat the forecast, places the count in the traffic-light zone (green below the 95th percentile of the binomial count, red from the 99.99th)
and runs Kupiec's coverage test and Christoffersen's conditional coverage test. 11 exceptions where 2.5 are expected is red and rejected at any usual level.

<!-- include: VarByHand#backtest -->
```java
int days = 250;
Distribution fat = Distributions.studentT(4); // the world is heavier-tailed and more volatile than the model
Philox4x32 live = new Philox4x32(2026, 8);
double[] daily = new double[days];
double[] forecast = new double[days];
for (int d = 0; d < days; d++) {
    daily[d] = 1.7 * sd * Math.sqrt(0.5) * fat.sample(live); // t(4) has variance 2; the market is 70% more volatile than the history
    forecast[d] = var;
}
BacktestResult bt = Backtest.run(Vec.of(daily), Vec.of(forecast), 0.99);
out.printf("%d exceptions in %d days (expected %.1f): zone %s, Kupiec LR %.3f (p %.4f), conditional coverage p %.4f%n", bt.exceptions(), bt.trials(),
        bt.expected(), bt.zone(), bt.coverage().statistic(), bt.coverage().pValue(), bt.conditionalCoverage().pValue());
```

## 7. Aggregating by correlation

Three standalone risk numbers 100, 80 and 60 with correlations 0.5, 0.2 and 0.4 combine as `sqrt(w' R w)`, not as 240; the diversification benefit is the fraction of the 240 that the
correlations remove, and the Euler shares (which add up to the aggregate) say which input carries it.

<!-- include: VarByHand#aggregate -->
```java
Vec standalone = Vec.of(100, 80, 60);
Mat rho = Mat.ofRows(new double[] {1, 0.5, 0.2}, new double[] {0.5, 1, 0.4}, new double[] {0.2, 0.4, 1});
double total3 = Aggregate.aggregate(standalone, rho);
double[] share = Aggregate.contributions(standalone, rho);
out.printf("aggregate %.3f, benefit %.1f%%, shares %.3f %.3f %.3f%n", total3, 100 * Aggregate.diversificationBenefit(standalone, total3),
        share[0], share[1], share[2]);
```

## The whole output

<!-- output: VarByHand -->
```text
90%: tail of 2.0 scenarios, VaR 9.0, ES 9.50
87.5%: tail of 2.5 scenarios, VaR kth-worst 8.0, interpolated 8.5, ES worst-k 9.0000, fractional 9.2000
509 scenarios: tail 5.09, 99% VaR 160507 (kth-worst 153487), 99% ES 183585
component VaR 102690 62670 5601 -19920 9466, sum 160507
component ES  97409 62750 28063 -23711 19074, sum 183585
the hedge (position 3) changes the VaR by -16161
age-weighted (decay 0.99) VaR 209637, ES 211510
filtered (EWMA 0.94, volatility today 76574 against 64571 on average) VaR 183210
normal VaR 151930, ES 174198; Student t(5) VaR 170337, ES 225692
Cornish-Fisher with skewness -0.06 and excess kurtosis 0.06: VaR 149624
11 exceptions in 250 days (expected 2.5): zone RED, Kupiec LR 15.891 (p 0.0001), conditional coverage p 0.0002
aggregate 185.041, benefit 22.9%, shares 82.144 66.580 36.316
```
