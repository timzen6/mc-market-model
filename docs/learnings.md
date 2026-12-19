# Learnings

## 1. Start with the question, not the chart (KISS clarified)
- **No output without a clear question:** Before adding a metric or chart, answer: *What do we want to see, why does it change a conclusion, and what does "better" mean?* (Example: replaced the 231-point grid and heatmaps with 3 concrete strategies over time.)
- **Capability ≠ default output:** Implementing and testing a feature (e.g., withdrawals) does not mean it has to appear in the default report.
- **Delete ruthlessly:** When the focus sharpens, remove unused report code — a large negative diff is an improvement, not a loss.

## 2. Catch metric traps before implementation
- **Undefined means `N/A`, not `0`:** Applies e.g. to `Multiple` and `TWR CAGR` in withdrawal cases (neutral post-ruin factors would artificially drag down CAGR).
- **Flag cash-flow effects:** Always label `Raw Max Drawdown` as *cash-flow-affected* (deposits mask crashes, withdrawals inflate them) and include start capital as the initial peak.
- **Make direction and filters explicit:** For `q10`/`q90`, state whether higher or lower is better; for `E[ln(V)]`, disclose that `V = 0` paths are excluded; keep `cash` out of risky sale volumes.

## 3. Keep design simple and iterate fast
- **Deterministic first, Monte Carlo second:** Timing, sign, and rebalancing bugs show up immediately in 3–5 hand-calculated quarters — not in 10,000 random paths.
- **Fast dev loop:** Use a small config (`100` paths, shorter horizon) for layout and concept iterations; run `10,000` paths only for final validation.
- **Label approximations clearly:** The static Kelly guesser is a one-period baseline for orientation, not a dynamic optimum.
