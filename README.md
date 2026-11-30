# CRR Pricing Platform

**Option pricing with binomial trees, self-financing replication, and optimised hedging under market frictions**
(Bayesian optimisation, deep hedging, GJR-GARCH).

![Python](https://img.shields.io/badge/python-3.10%2B-1f3b73) ![Tests](https://img.shields.io/badge/tests-30%20passing-2e8b57) ![License](https://img.shields.io/badge/license-MIT-c9a227) ![Streamlit](https://img.shields.io/badge/app-Streamlit-c0392b)

Built as part of PI² project no. 185 *"A CRR pricing platform"* — ESILV engineering school, MSc in Financial Engineering (year 1).
[Version française](README.fr.md)

---

## At a glance

| | Result |
|---|---|
| **Pricing engine** | 4 lattices (Cox-Ross-Rubinstein, Jarrow-Rudd, Tian, Leisen-Reimer), European / American, dividends, Greeks, implied volatility |
| **Accuracy** | reproduces the hand calculation to the cent; Leisen-Reimer within **€5 × 10⁻⁷** of Black-Scholes at N = 1,001, **€1 × 10⁻⁷** with Richardson extrapolation |
| **Replication in the tree** | exact replication on every path (error ≈ 10⁻¹⁴), calls and puts, with dividends |
| **Hedging in a realistic market** | Heston + 0.5 % transaction costs: 95 % CVaR of **€8.81** for the plain CRR delta hedge |
| **Optimisation** | optimised no-transaction band: **−18.7 %** CVaR; Bayesian optimisation reaches the optimum **20 times out of 20 in 12 evaluations**, versus 15 out of 20 in 32 evaluations for PSO |
| **Deep hedging** | no-transaction band network (numpy, hand-written backpropagation): **−22.3 %** CVaR, edge preserved in unseen markets (jumps, GJR-GARCH) |
| **Volatility** | GARCH vs GJR-GARCH by maximum likelihood, likelihood-ratio test, forecast σ fed into the pricer |
| **Software** | Python package, 30 `pytest` tests in CI, 6-tab Streamlit app, 2 executed notebooks, 13-page LaTeX report |

![Strategy comparison](figures/en/11_strategy_comparison.png)

**Documents:** [technical report (EN)](docs/technical_report.pdf) · [plain-language overview (EN)](docs/overview.pdf) ·
[rapport technique (FR)](docs/rapport_technique.pdf) · [synthèse (FR)](docs/synthese_vulgarisee.pdf)

---

## Quick start

```bash
git clone https://github.com/dppersoff-bot/crr-pricing-platform && cd crr-pricing-platform
pip install -r requirements.txt

pytest                            # 30 tests, ~10 s
streamlit run app.py              # app on http://localhost:8501
python scripts/run_study_en.py    # regenerates every result and figure (~8 min; --quick: ~2 min)
```

Using the package:

```python
import sys; sys.path.insert(0, "src")
from crr_platform import Contract, price, greeks, build_tree, hedge_table, implied_vol

c = Contract()                      # case study: European call S0 = 100, K = 95, T = 1, u = 1.25, d = 0.80
price(c, N=2)                       # 16.4728  (hand calculation)
price(c, N=1001, method="LR")       # 16.8269  (= Black-Scholes within 5e-7)
greeks(c)                           # price, delta, gamma, theta, vega, rho
price(Contract(S0=50, K=50, r=0.1, sigma=0.4, T=5/12, kind="put", style="american"), 500)   # 4.283 (Hull)
hedge_table(build_tree(c, 4))       # path-by-path replication
implied_vol(17.50, c)               # 0.3342
```

---

## What the project does

### 1. Pricing engine and verification

The CRR tree splits the maturity into N periods; each period the price is multiplied by $u = e^{\sigma\sqrt{\Delta t}}$ or $d = 1/u$.
The price is obtained by rolling the tree back with the risk-neutral probability $p = (e^{(r-q)\Delta t} - d)/(u-d)$:

$$V_{i,j} = e^{-r\Delta t}\left[p\,V_{i+1,j+1} + (1-p)\,V_{i+1,j}\right]$$

The engine reproduces the hand-computed tree exactly (exact fractions, automated test) and enforces the no-arbitrage
condition $d < e^{(r-q)\Delta t} < u$.

<img src="figures/en/01_tree_N2.png" width="560">

### 2. Self-financing replication

The seller holds $\Delta = e^{-q\Delta t}(V_{u} - V_{d})/(S_{u} - S_{d})$ shares and funds every rebalancing through the
bank account. The `replication` module replays all $2^N$ paths: the portfolio equals the option at every node and pays
exactly the amount owed at maturity.

![Replication](figures/en/02_replication.png)

### 3. Convergence to Black-Scholes and accelerated lattices

CRR, Jarrow-Rudd and Tian converge in $1/N$ with oscillations; **Leisen-Reimer** (Peizer-Pratt inversion) converges in
$1/N^2$ without oscillation, and Richardson extrapolation gains another two orders of magnitude.

![Convergence](figures/en/03_convergence_methods.png)

### 4. Extensions: Greeks, implied volatility, American options

Greeks read from the tree (matching Black-Scholes to 10⁻⁴), implied volatility with Brent's method, American options
with the early-exercise boundary (Hull's benchmark example reproduced).

![American put](figures/en/05_american_put.png)

### 5. Hedging in a realistic market

Perfect replication assumes constant volatility, continuous rebalancing and no trading costs. We simulate markets that
break these assumptions — **Heston** (stochastic volatility, ρ = −0.7), **Bates** (Heston + jumps), **GJR-GARCH** —
with weekly rebalancing and 0.5 % costs, and measure the **95 % CVaR** of the seller's P&L (average loss in the worst
5 % of scenarios).

| | no costs | 0.5 % costs |
|---|---|---|
| 95 % CVaR | €6.58 | €8.81 |
| Probability of a loss | 41 % | 69 % |

Rebalancing more often reduces model error but increases costs: with 0.5 % costs, weekly rebalancing is optimal.

<img src="figures/en/07_frequency_costs.png" width="620">

### 6. Optimisation: PSO versus Bayesian optimisation

The strategy keeps the CRR logic with two settings: the hedging volatility $\sigma_h$ (Leland, 1985) and a
**no-transaction band** of half-width $h$ (Whalley & Wilmott, 1997). The CVaR, estimated by Monte Carlo, is minimised
with three black-box optimisers on an **equal budget (60 evaluations, 20 seeds)**:

| | Reaches the optimum | Evaluations needed | Out-of-sample CVaR | Std across seeds |
|---|---|---|---|---|
| Random search | 35 % | 28 | €7.207 | €0.060 |
| PSO (last year's method) | 75 % | 32 | €7.171 | €0.026 |
| **Bayesian optimisation** (GP + EI) | **100 %** | **12** | **€7.161** | **€0.001** |

![Optimiser benchmark](figures/en/09_optimiser_benchmark.png)

The optimal setting ($\sigma_h \approx 43\,\%$, narrow band) hedges harder than the market σ: with negative
correlation, volatility spikes during crashes.

### 7. Deep hedging

A perceptron (4 → 32 → 32 → 3) places a band around the CRR delta at each date from the market state (time,
moneyness, delta, recent volatility) and directly minimises the CVaR (Rockafellar-Uryasev formulation). The gradient
is computed by backpropagation through the 52 dates, in numpy, and checked against finite differences.

| Strategy (Heston, 50,000 test paths) | 95 % CVaR | Gain | Costs paid |
|---|---|---|---|
| CRR delta | €8.81 | — | €1.66 |
| Leland (σ = 34.3 %) | €8.27 | −6.2 % | €1.63 |
| Optimised band (PSO) | €7.15 | −18.8 % | €1.24 |
| Optimised band (Bayesian) | €7.16 | −18.7 % | €1.27 |
| **Deep hedging** | **€6.85** | **−22.3 %** | **€1.20** |

![Deep hedging](figures/en/10_deep_hedging.png)

### 8. Robustness

The strategies are frozen and tested in markets they have never seen. They keep their edge in markets with frictions;
in the idealised Black-Scholes world, however, the network does worse than the CRR delta (€6.13 versus €5.51): it has
learned a protection against Heston's leverage effect that is useless when volatility is constant. This is the main
limitation of deep hedging and is discussed in the report.

![Robustness](figures/en/12_robustness.png)

### 9. Volatility: GARCH versus GJR-GARCH

Maximum-likelihood estimation, likelihood-ratio test ($H_0 : \gamma = 0$), variance forecast over the option's life,
and injection of the forecast σ into the pricer (one click in the app, from a CSV of prices).

![GJR-GARCH](figures/en/13_gjr_garch.png)

---

## Application

`streamlit run app.py` — six tabs (interface in French):

1. **Price and tree**: drawn tree (early exercise highlighted), price versus S₀ and σ, CSV export of the nodes
2. **Replication**: path-by-path replay, replication check
3. **Convergence**: the four lattices versus Black-Scholes
4. **Greeks and implied volatility**
5. **Real world**: market choice (Heston, Bates, GJR-GARCH, Black-Scholes), costs, frequency; manual tuning,
   Bayesian / PSO optimisation, deep hedging (pre-trained model or on-demand training), comparison
6. **GARCH volatility**: upload a price history, model selection, forecast σ injected into the platform

Free deployment: [share.streamlit.io](https://share.streamlit.io) → *Create app* → this repository, main file `app.py`.

---

## Repository layout

```
crr-pricing-platform/
├── app.py                        Streamlit application
├── src/crr_platform/
│   ├── lattice.py                CRR / JR / Tian / LR trees, American options, Greeks, implied vol
│   ├── replication.py            path-by-path self-financing replication
│   ├── convergence.py            convergence, odd-even averaging, Richardson
│   ├── black_scholes.py          closed forms and Greeks
│   ├── market.py                 Heston, Bates, GJR-GARCH, P&L with costs, CVaR
│   ├── hedging.py                band strategy, Leland, objective function
│   ├── optimize.py               grid, PSO, Bayesian optimisation
│   ├── deep_hedging.py           no-transaction band network (numpy)
│   ├── garch.py                  GARCH / GJR-GARCH, forecasting, CSV reader
│   └── plotting.py               figure style
├── tests/                        30 pytest tests
├── notebooks/                    2 executed notebooks (French)
├── scripts/
│   ├── run_study_en.py           full reproducible study, English figures → figures/en, results/en
│   └── run_study.py              same study, French figures → figures, results
├── figures/en/                   English figures
├── results/en/                   result tables, summary.json, pre-trained model
├── data/sample_prices.csv        demonstration series (simulated)
└── docs/
    ├── technical_report.pdf      full technical report (EN, 13 pages)
    ├── overview.pdf              plain-language overview (EN, 7 pages)
    ├── rapport_technique.pdf     rapport technique (FR)
    └── synthese_vulgarisee.pdf   synthèse vulgarisée (FR)
```

---

## Limitations and next steps

- **Model risk**: hedging results rely on simulated markets; next step: a hedging backtest on the real history of the
  anonymised data.
- **Deep hedging**: train on a mixture of markets to reduce the overfitting observed under Black-Scholes; feed the
  filtered GJR-GARCH variance into the network.
- **Calibration**: calibrate Heston / SABR to an implied volatility surface, a 4-5 parameter problem where a global
  optimiser (Bayesian, PSO, CMA-ES) is truly needed.

## References

Cox, Ross & Rubinstein (1979) · Jarrow & Rudd (1983) · Tian (1993) · Leisen & Reimer (1996) · Black & Scholes (1973) ·
Heston (1993) · Leland (1985) · Whalley & Wilmott (1997) · Rockafellar & Uryasev (2000) · Kennedy & Eberhart (1995) ·
Jones, Schonlau & Welch (1998) · Buehler, Gonon, Teichmann & Wood (2019) · Imaki et al. (2021) ·
Glosten, Jagannathan & Runkle (1993) · Lord, Koekkoek & van Dijk (2010). Full list in `docs/technical_report.pdf`.

## Authors

**Dorian PAYET** and **William GUERRIN GARNIER** — ESILV, MSc in Financial Engineering.

MIT License.
