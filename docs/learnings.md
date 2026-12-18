# Engineering & Product Learnings

> These notes capture lessons from building an educational statistical stress test.
> They are engineering guidance, not a forecast or investment advice.

## 1. Start with the decision, not the chart

The first report offered a large allocation grid, heatmaps, and Pareto fronts. They were
computationally feasible, but they did not answer the reader's actual question: **how do a
few understandable strategies behave over time, including bad paths?**

The focused report therefore compares three fixed allocations using wealth paths, quantile
bands, contributed-capital references, and real outlier scenarios. The large grid was not
"wrong"; it was not the best answer to the question.

Before adding a metric, table, or chart, ask:

1. **Who is the reader, and what decision should this output support?**
2. **What exactly do we want to see, and why would that change a conclusion?**
3. **What can mislead the reader even if the calculation is correct?**
4. **What does "better" mean here: higher, lower, or closer to a reference?**
5. **When is the metric undefined, and should the output say `N/A`?**
6. **Can this output be deleted without losing a decision-relevant insight?**

Every visible output should have a one-sentence answer to: **"This shows X so that the
reader can compare Y; better means Z."**

## 2. KISS means the smallest explicit solution to the current question

KISS is not simply "the fewest lines", "the newest library", or "the simplest first
draft". In this project it means:

- explicit scope and metric semantics;
- no output that nobody needs;
- complexity spent on correctness and understanding, not on variation for its own sake;
- modules introduced when responsibilities become clear, not speculatively;
- deletion when requirements change.

A useful distinction emerged between **capability** and **default output**. Withdrawal
mechanics remain implemented and tested, while the baseline report intentionally omits
that case. Keeping a capability does not require showing it everywhere.

Likewise, a large negative diff can be a successful simplification. Removing report-only
grid and Pareto code improved focus without weakening the portfolio engine.

## 3. Define metric semantics before implementation

Correct arithmetic can still produce a misleading metric. The following contracts were
important:

| Metric | Intended question | Main trap | Project rule |
| :--- | :--- | :--- | :--- |
| Raw-wealth max drawdown | How large was the loss in the investor's wealth path? | Deposits mask losses; withdrawals create apparent losses. | Label it cash-flow-affected and include start capital as the initial peak. |
| TWR CAGR | What return did the strategy generate independently of cash-flow timing? | Neutral post-ruin factors artificially change the result. | Report `N/A` for withdrawals rather than a misleading number. |
| Wealth multiple | How much wealth was created per unit contributed? | An unclear or inconsistent denominator. | Divide by start capital plus elapsed quarterly flows; use `N/A` when undefined. |
| q10 / q90 | What does the tail look like? | "q90" sounds uniformly good or bad. | State direction explicitly: higher wealth is better; higher drawdown is worse. |
| Inflow-only share | How often did new money avoid risky-asset sales? | A flag is meaningful only in a specific mode and flow regime. | Report it only for hard rebalancing with positive inflow. |
| Risk-sale volume | How much rebalancing required selling? | Cash sales hide the risky-asset effect; totals can dominate the message. | Show stocks and bonds separately, excluding cash; identify median cumulative volume per path. |
| Mean log wealth | What is the Kelly-style growth measure? | `ln(0)` is undefined. | Use positive-wealth paths only and disclose that filter. |

**General rule:** an undefined metric is `N/A`, not zero. Always document its denominator,
path filter, time horizon, and direction.

## 4. Time ordering is part of the formula

The portfolio engine makes the quarterly sequence explicit:

```text
previous post-flow holdings
  -> market growth
  -> pre-flow wealth and TWR factor
  -> quarter-end cash flow
  -> allocation / rebalancing / ruin rule
  -> post-flow wealth and audit state
```

Buy-and-hold allocates positive flows by target weights but withdraws proportionally from
drifted holdings. Hard rebalancing restores target weights after the flow. Ruin is
permanent and cannot create negative holdings.

These rules were verified with small, hand-calculated multi-quarter examples before
looking at Monte Carlo distributions. Deterministic examples expose timing and sign errors
much faster than a large simulation.

See [`src/portfolio/engine.py`](../src/portfolio/engine.py) and
[`tests/test_portfolio_engine.py`](../tests/test_portfolio_engine.py).

## 5. Label approximations as approximations

The static Kelly/Merton reference uses stationary, config-derived moments, including
between-regime variance. Cash is treated as risk-free at its mean return for this
baseline, while the portfolio engine still simulates cash returns.

That is useful as a learning reference, but it is **not** a regime-dynamic optimum, a
rolling-estimation strategy, or investment advice. A config-derived baseline also differs
from an in-sample empirical optimum; the distinction should remain visible. For two risky
weights, enumerating active constraints was simpler than adding an optimization dependency.

See [`adr/decisions.md`](adr/decisions.md) and
[`src/portfolio/kelly.py`](../src/portfolio/kelly.py).

## 6. Design comparisons for human inference

A correct chart can still invite the wrong conclusion. The focused report therefore uses:

- **One seeded market tensor for every strategy**, so differences come from strategy rules.
- **Identical Y scales for both modes of an allocation**, preventing visual exaggeration.
- **A dashed contributed-capital line**, distinguishing investment growth from deposits.
- **Median plus q10–q90 and q25–q75 bands**, because the median alone hides tail risk.
- **Real q05 and q95 scenario paths**, making abstract percentiles concrete.
- **A small overlay**, instead of many competing charts, for direct strategy comparison.
- **`plotly_white`, explicit margins and heights, formatted hovers, direct labels, and
  colorblind-conscious palettes**, reducing avoidable reading effort.

Scenario calibration matters too. If nearly every path is ruined, strategies stop being
distinguishable and the chart answers a different question than intended.

See [`src/portfolio/report_plots.py`](../src/portfolio/report_plots.py).

## 7. Use progressive disclosure and precise language

"Make it compact" did not mean simply reducing font sizes. It meant changing the information
hierarchy:

- **Visible by default:** setup, final comparison, and decision-relevant time series.
- **Collapsed:** full config, reading guide, intermediate years, and static reference material.

Terminology also matters. A **market scenario** is one simulated path; a **cash-flow case**
is a configuration such as lump sum or savings. Using both terms interchangeably made the
report harder to understand.

Numbers are part of the interface:

| Content | Presentation |
| :--- | :--- |
| Wealth and sale volumes | Integer with thousands separators |
| Returns, drawdowns, rates, and weights | One decimal with `%` |
| Multiples | Two decimals with `x` |
| Undefined values | `N/A` |

## 8. Build a fast feedback and regression loop

Reproducibility is a design constraint: seeds, horizons, cash flows, and strategy weights
live in TOML rather than being buried in report code. This makes scope changes reviewable
and runs repeatable.

A small scenario count and shorter horizon in
[`configs/portfolio_baseline.toml`](../configs/portfolio_baseline.toml), together with
`just report`, reduced the feedback loop from minutes to seconds. Fast iteration changed
both the code and the product decisions. Fast report settings are for iteration, not a
replacement for the market generator's broader historical-plausibility validation.

The safety net has several layers:

- hand-calculated engine paths and edge cases (`V = 0`, `q10 = 0`, initial-peak drawdown);
- numerical references for moments and constrained optimization;
- deterministic seeds and reproducibility checks;
- artifact checks for required rows, plots, finite values, `N/A` handling, and atomic writes;
- normalized HTML comparisons during refactoring, ignoring only random Plotly UUIDs.

Test requirement invariants, not incidental cosmetics. "Exactly six strategy rows" is a
requirement; a particular RGB value usually is not.

## 9. Treat scope changes as design information

The decoupled market → portfolio → evaluation → report structure allowed the report to
change radically without rewriting the engine. That was a better outcome than defending
the original plan.

Two feedback messages were especially useful:

- **"Make it clearer and more compact"** meant better hierarchy and explanations, not just
  smaller output.
- **"Focus on three strategies over time"** meant deleting analyses, not adding another
  visualization beside them.

General helpers may remain as independently tested utilities, but report code should not
keep unused features alive indefinitely.

## 10. What to do earlier next time

1. Prototype the reader-facing output before building a large analysis sweep.
2. Write the metric contract before implementing the metric.
3. Create the fast config and short report command on day one.
4. Ask what each chart is for, and delete charts without a clear answer.
5. Refactor only after responsibilities are visible, then compare rendered artifacts.

### Pre-implementation checklist

- [ ] Which reader decision does this support?
- [ ] Is the metric defined for every path and cash-flow regime?
- [ ] Are denominator, horizon, and direction explicit?
- [ ] Can deposits, withdrawals, or ruin distort the interpretation?
- [ ] Are comparisons using identical paths and scales?
- [ ] Is the default view focused, with details progressive?
- [ ] Can a small deterministic test falsify the implementation?
- [ ] Can this output be removed without losing insight?
