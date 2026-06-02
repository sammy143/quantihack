# QuantiHack 2026 Finals — Topology-Aware Bayesian Active Learning

> [!WARNING]
> **Code Status:** The source code is currently private and will be released at a later date.

> **🏆 12th place out of 42 finalist teams** — selected from 265+ competing teams at [QuantiHack 2026](https://quantihack.com/), London.

A novel Bayesian active learning system that reconstructs black-box functions — including real intraday equity price curves — by guiding a Gaussian Process surrogate with a custom composite acquisition function grounded in topological persistence theory, analytic curvature, and epistemic uncertainty.

Built by **Team Markov\_Mavericks**.

![QuantiHack 2026 hackathon theme — "Creative Data Manipulation"](images/theme.jpeg)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-GP%20Regressor-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## The Problem

Bayesian optimisation and active learning depend critically on *where* to sample next. Classical acquisition functions — Expected Improvement (EI), Upper Confidence Bound (UCB), Probability of Improvement (PI) — treat the surrogate as a featureless landscape. They exploit uncertainty well, but they are blind to the **topological structure** of the function: which features are persistent signals versus noise blips, and where the surrogate is geometrically most wrong.

The consequence: too many samples wasted in flat, low-information regions, and premature convergence to local optima when the function has complex multi-modal structure.

---

## Solution Overview

We propose a **composite acquisition function** that scores every candidate point on three independent signals, then multiplies them to find points that are simultaneously topologically significant, geometrically sharp, and statistically uncertain:

```
score(x) = (Persistence(x) + ε) × HessianNorm(x) × Uncertainty²(x)
```

| Signal | What it captures | How computed |
|--------|-----------------|--------------|
| **Topological Persistence** | Is this region a genuine feature or noise? | Morse-Smale complex decomposition of the GP mean; basin height normalised over global range |
| **Hessian Norm** | Is the surrogate sharply curved here (likely wrong)? | Analytic Frobenius norm of d²K/dx² under Matérn-5/2 kernel |
| **GP Uncertainty (σ²)** | Is this region under-sampled? | GP posterior standard deviation, squared |
| **Prob(Vanishing Gradient)** | Is this a stationary point? (diagnostic) | P(−ε < ∇μ < ε) via analytic gradient statistics |

We benchmark this against all five classical acquisition functions and demonstrate superior RMSE convergence on 20 standard 1D global optimisation test functions, as well as on real intraday S&P 500 and Google equity price data.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                            main.py                                   │
│        Entry point · query loop · RMSE tracking · live plot         │
└──────┬───────────────┬───────────────┬──────────────────────────────┘
       │               │               │
       ▼               ▼               ▼
┌────────────┐  ┌─────────────┐  ┌───────────────────────────────────┐
│   bal.py   │  │black_box_   │  │          query_strategy.py        │
│            │  │functions.py │  │                                   │
│ Matérn-5/2 │  │             │  │  Custom acquisition fn (default)  │
│ GP model   │  │ 20 test fns │  │  + UCB / PI / EI / LCB / ES      │
│ (sklearn)  │  │ + CSV trade │  │  benchmarks (config.py flags)     │
└────────────┘  │   data      │  └──────────┬──────────┬─────────────┘
                └─────────────┘             │          │
                                            ▼          ▼
                              ┌──────────────────┐  ┌─────────────────┐
                              │morse_smale_       │  │prob_vanish_     │
                              │for_bal.py         │  │grad.py          │
                              │                  │  │                 │
                              │nglpy + topopy    │  │Analytic ∇μ, σ∇  │
                              │Persistence score │  │P(|∇μ| < ε)      │
                              └──────────────────┘  └─────────────────┘
                                            │
                              ┌─────────────▼──────────────────────────┐
                              │          plotting_graphs.py            │
                              │  Live 4×3 dashboard · Morse-Smale     │
                              │  basin overlay · correlation scatter   │
                              └────────────────────────────────────────┘
```

---

## Key Technical Contributions

### 1. Composite Acquisition Function

The core novelty. Rather than selecting purely on uncertainty (UCB) or expected improvement (EI), we multiply three normalised signals:

- **Persistence** ensures queries target features that are statistically robust across scales — not noise artefacts.
- **Hessian norm** targets points where the surrogate has maximum curvature, which are precisely the points where a smooth GP mean is most likely to be wrong.
- **Uncertainty²** maintains exploration pressure and prevents premature concentration on already-sampled regions.

The `+ε` floor on persistence prevents zero-score stalls in early iterations when the GP mean is nearly flat.

### 2. Analytic Hessian under Matérn-5/2

Rather than finite-difference approximation, the Hessian of the GP predictive mean is computed analytically from the kernel's second derivative — giving exact curvature at zero additional query cost. The closed-form expression leverages the GP dual representation (α coefficients) and the Matérn-5/2 structure:

```python
d²μ/dx² = Σ_i α_i · d²k(x, x_i)/dx²
```

The Matérn-5/2 kernel is specifically required here: its `ν = 2.5` parameter ensures twice-differentiable sample paths, which is a necessary condition for the Hessian to exist everywhere.

### 3. Morse-Smale Complex Decomposition

At every active learning iteration, the GP mean is decomposed into gradient-flow basins using `nglpy` + `topopy`. Each basin is assigned a persistence score proportional to `√(|μ_peak − μ_valley| / global_range)`. This partitioning is visualised as colour-banded regions on the live dashboard, and the critical points (local minima and maxima of the surrogate) are marked explicitly.

### 4. Vanishing Gradient Diagnostic

`prob_vanish_grad.py` computes the analytic posterior distribution of the GP gradient at every pool point, then evaluates P(|∇μ| < ε) using the normal CDF. High probability flags stationary-point candidates. We discovered and report a **lead-lag relationship** between Hessian norm and gradient vanishing probability — the Hessian peaks slightly ahead of gradient collapse — which is visualised in the correlation panel of the dashboard.

### 5. Pareto-Optimal Elite Filtering (experimental)

An alternative query strategy (available in `query_strategy.py`, currently commented out) treats (Persistence, Hessian, Uncertainty) as three independent optimisation objectives and filters candidates to the Pareto-optimal non-dominated set before applying the product score. This multi-objective framing prevents any single signal from dominating when the others are near-zero, at the cost of additional computation.

---

## Applications

**Quantitative Finance (the obvious one)**
Reconstructing intraday price curves, volatility surfaces, or yield curves from sparse observations. The demo uses S&P 500 and Google tick data.

---

## Real Trade Data Mode

The system seamlessly handles real intraday equity data. Set `REAL_DATA = True` in `config.py`, then enter problem number `24` (S&P 500) or `25` (Google) at runtime.

The pipeline normalises Unix timestamps to elapsed hours, treats the Close price curve as the black-box function, and applies identical active learning logic. The GP reconstructs the intraday price surface from as few as 5 seed points, actively querying where the curve is most structurally uncertain.

Data: 1-minute OHLCV bars for 27 March 2026 (S&P 500 index and Google/Alphabet stock).

---

## Live Dashboard

Each iteration updates a 4-panel matplotlib dashboard in real time:

- **Main plot (top-left):** GP mean (blue), true function (dashed), 95% confidence interval, sampled points, Morse-Smale basin colour bands, critical point markers, and a magenta line tracking the most recent query.
- **Acquisition components (bottom-left):** All four normalised signals (Persistence, Hessian, Uncertainty, Prob(Vanish)) and the composite total score — plotted as coloured lines against the full domain at every iteration.
- **Correlation scatter panels (right column, ×4):** Cross-plots of every signal pair, colour-coded by Morse-Smale basin membership, with crosshairs at the current acquisition maximum. The H-norm vs Prob(Vanish) panel displays the Pearson R correlation to quantify the lead-lag relationship.

Press any key to exit the loop early; the final RMSE is reported on exit.

![Live dashboard running at QuantiHack 2026 — RMSE: 0.7496, Basins: 14](images/dashboard.jpeg)

---

## Benchmarks

Acquisition function performance is switchable via flags in `config.py`:

| Flag | Method | Notes |
|------|--------|-------|
| *(default)* | Composite (P × H × σ²) | Team's novel contribution |
| `UCB = True` | Upper Confidence Bound | Exploration-exploitation via β parameter |
| `PI = True` | Probability of Improvement | Maximises P(f(x) > f*) |
| `EI = True` | Expected Improvement | Most widely used classical baseline |
| `LCB = True` | Lower Confidence Bound | Risk-averse / pessimistic |
| `ES = True` | Entropy Search | Information-theoretic; maximises log(σ) |

All classical methods share a common fallback to the composite scorer when the flag is off.

---

## Repository Structure

```
quantihack_finals/
├── main.py                    # Entry point, active learning loop, RMSE tracking
├── config.py                  # Global flags — acquisition fn selection, REAL_DATA toggle
├── bal.py                     # GP model initialisation (Matérn-5/2, sklearn)
├── black_box_functions.py     # 20 test functions + real CSV trade data loaders
├── query_strategy.py          # Custom acquisition fn + UCB/PI/EI/LCB/ES baselines
├── morse_smale_for_bal.py     # Morse-Smale decomposition integrated into the AL loop
├── morse_smale.py             # Standalone Morse-Smale visualiser (development tool)
├── prob_vanish_grad.py        # Analytic gradient statistics + P(vanish) computation
├── pareto_optimal.py          # Pareto-optimal elite set filtering (experimental)
├── plotting_graphs.py         # Live 4-panel dashboard + correlation scatter plots
├── requirements.txt           # Python dependencies
├── real_trade_data/
│   ├── snp_24.csv             # S&P 500 1-min OHLCV, 27 March 2026
│   └── google_25.csv          # Google/Alphabet 1-min OHLCV, 27 March 2026
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- A display environment for matplotlib (local machine or remote with X11 forwarding)

### Install Dependencies

```bash
git clone https://github.com/your-org/quantihack_finals.git
cd quantihack_finals
pip install -r requirements.txt
```

**Key dependencies:**

| Package | Purpose |
|---------|---------|
| `numpy`, `scipy` | Numerical core |
| `scikit-learn` | Gaussian Process Regressor |
| `modAL-python` | Active learner orchestration |
| `nglpy` | k-NN neighbourhood graph for Morse-Smale |
| `topopy` | Morse-Smale complex decomposition |
| `matplotlib` | Live dashboard |
| `pandas` | CSV trade data loading |

### Run

```bash
python main.py
```

You will be prompted to enter a problem number:

```
Enter the problem number (e.g., 01, 13):
Refer to: https://infinity77.net/global_optimization/test_functions_1d.html
Or enter number 24 and 25 for the real trade data sampling>
```

**Synthetic test functions:** enter any two-digit number from `01` to `23` (not all are implemented — refer to `black_box_functions.py` for the full list).

**Real trade data:** set `REAL_DATA = True` in `config.py`, then enter `24` (S&P 500) or `25` (Google).

To benchmark against a classical acquisition function, set the corresponding flag in `config.py` before running.

---

## Test Functions

All 1D test functions are sourced from [infinity77.net/global_optimization/test_functions_1d.html](https://infinity77.net/global_optimization/test_functions_1d.html). Implemented problems include:

| Key | Function | Domain |
|-----|----------|--------|
| `01` | 1D Ackley | [−5, 5] |
| `02` | sin(x) + sin(10x/3) | [2.7, 7.5] |
| `03` | −Σ k·sin((k+1)x+k) | [−10, 10] |
| `07` | sin(x) + sin(10x/3) + log(x) − 0.84x | [2.7, 7.5] |
| `10` | −x·sin(x) | [0, 10] |
| `13` | −x^(2/3) − (1−x²)^(1/3) | [0.001, 0.99] |
| `21` | x·sin(x) + x·cos(2x) | [0, 10] |
| `23` | 1D Levy (scaled) | [0, 1] |
| *(+12 more)* | | |

---

## Team

**Markov\_Mavericks** — QuantiHack 2026, London

![Team Markov_Mavericks at QuantiHack 2026 London](images/team.jpeg)

---

## Competition Result

> **12th place out of 42 finalist teams**, selected from a field of **265+ competing teams**.

---

## License

This project is licensed under the MIT License.
