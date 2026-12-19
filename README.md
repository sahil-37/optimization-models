# Optimization models: hazardous-waste routing and portfolio allocation

**Two classic decision models, solved and stress-tested.** A linear program that cuts a hazardous-waste shipping contract's cost by 10.5%, and a Markowitz mean-variance model that finds the lowest-risk way to earn an 11% return on $10,000.

Built in Excel Solver for ALY6050 *Enterprise Analytics* (Northeastern University, 2023), then rebuilt in Python with tests that reproduce every Excel number, plus sensitivity analysis the original didn't have.

📄 **[Original report (PDF)](original/Optimization_Report.pdf)** · 📊 **[Original Excel Solver workbook](original/Optimization.xlsx)** · 🧮 **[Result tables](results/)**

![Direct vs transshipment routing](figures/routing_plans.png)

---

## In 30 seconds

| Question | Answer | Method |
|---|---|---|
| Cheapest way to ship 233 barrels a week from 6 plants to 3 disposal sites? | **$2,988 a week** shipping direct | Transportation LP |
| How much does routing through other plants save? | **$314 a week (10.5%)**, down to **$2,674** | Transshipment LP |
| Where would extra disposal capacity pay off? | **Orangeburg: $4/barrel a week**, Florence $1, Macon $0 (17 barrels spare) | LP dual values |
| Lowest-risk portfolio that earns 11%? | **2.7% volatility**, with foreign stocks (27%) and put options (25%) as the largest holdings | Markowitz QP |
| What does each extra point of return cost in risk? | Going from a 10% to a 13.5% target raises volatility **2.6×** (variance 6.8×) | Efficient frontier |
| How much work are the put options doing? | Without them, the 11% portfolio's volatility rises from 2.7% to **4.6% (+71%)** | Constrained re-solve |

---

## What changed in the rebuild

The 2023 version was an Excel Solver workbook and a written report. Revisiting it, I:

1. **Re-implemented both models in Python** (SciPy's HiGHS for the LPs, SLSQP for the QP) and wrote [20 tests](tests/test_models.py) that pin the Python results to the Excel ones: both shipping costs, all six portfolio weights, and all eight frontier points, matching to at least five significant figures.
2. **Found that the shipping LP has many optimal plans.** HiGHS returns a $2,674 plan different from Excel's, with 407 barrel-legs of handling against Excel's 331. For hazardous waste, less handling is better, so I added tie-breaks that keep cost at $2,674: first minimize total handling (331 barrel-legs), then use as few relay plants as possible. Minimum handling alone still leaves one free choice (Pineville's 17 barrels for Macon can go via Morganton or via Morrisville, both $14). The relay rule settles it, giving a unique plan that matches the one Excel reported.
3. **Mapped which routes are fixed and which are flexible.** Across all $2,674 plans, only two routes never change. Everything else can be traded off at no cost ([table](results/part1_route_flexibility.csv)).
4. **Read the capacity constraints' dual values**, which say where expanding a site is worth paying for.
5. **Restated risk in volatility, not just variance.** The original said risk "increases almost 7 times" from 10% to 13.5%. That is true of variance, but in standard deviation (the unit returns are quoted in) it is 2.6×.
6. **Tested the hedge.** I re-solved without put options to measure how much of the low risk comes from their −0.56 correlation with foreign stocks.

---

## Part I: Routing hazardous waste

**The case.** Rockhill Shipping & Transport is bidding on a contract to carry hazardous waste for Chimotoxic. Six plants generate 233 barrels a week. Three disposal sites can take 65, 80 and 105 barrels. Shipping costs $7–22 a barrel direct, but any plant or site can also be used as a relay stop, with its own leg costs.

**Formulation.** With $x_{ij}$ = barrels per week shipped from node $i$ to node $j$ and $c_{ij}$ the cost per barrel:

$$
\min \sum_{i \ne j} c_{ij}\,x_{ij}
\quad\text{s.t.}\quad
\underbrace{\sum_j x_{pj} - \sum_i x_{ip} = s_p}_{\text{each plant ships out what it makes}}
\qquad
\underbrace{\sum_i x_{ik} - \sum_j x_{kj} \le u_k}_{\text{each site within capacity}}
\qquad x \ge 0
$$

The direct model is the same, restricted to plant-to-site arcs.

**Results.**

| | Direct | With transshipment |
|---|---|---|
| Weekly cost | $2,988 | **$2,674** |
| Barrel-legs handled | 233 | 331 |
| Orangeburg / Florence / Macon load | 65 / 80 / 88 | 65 / 80 / 88 |

Both plans fill Orangeburg and Florence and leave Macon at 88 barrels. **The saving comes entirely from cheaper routes, not from moving waste to a different site.** Morganton becomes a hub: Denver's 45 barrels and 17 of Pineville's are consolidated there for $3–4 a barrel, then sent on to Florence and Macon. Pineville's other 36 barrels go to Orangeburg via Rockhill (3 + 7 = $10, against $17 direct).

**Where extra capacity pays.** The dual values on the site constraints:

| Site | Capacity | Used | Weekly saving per extra barrel of capacity |
|---|---|---|---|
| Orangeburg | 65 | 65 | **$4** |
| Florence | 80 | 80 | $1 |
| Macon | 105 | 88 | $0 (17 barrels spare) |

If Chimotoxic or Rockhill can negotiate more room anywhere, it should be Orangeburg.

**Robustness.** Only two routes appear, at the same volume, in every minimum-cost plan: **Pineville → Rockhill (36)** and **Rockhill → Orangeburg (65)**. Statesville's 38 barrels, for example, can go straight to Florence or through Denver or Morganton at the same total cost. That gives a dispatcher room to adapt week to week without leaving the optimum.

---

## Part II: Allocating $10,000 across six assets

**The case.** An investor splits $10,000 across bonds, high-tech stocks, foreign stocks, call options, put options and gold. Expected returns (7–14%) and a covariance matrix are given. The goal is the lowest-risk mix that still earns at least 11%.

**Formulation.** With $w$ the share in each asset, $\mu$ expected returns and $\Sigma$ the covariance matrix:

$$
\min_w \; w^\top \Sigma\, w
\quad\text{s.t.}\quad
\mathbf{1}^\top w = 1,\qquad
\mu^\top w \ge 0.11,\qquad
w \ge 0
$$

**The 11% portfolio.**

| Asset | Share | Amount | Share of portfolio risk |
|---|---|---|---|
| Foreign stocks | 27.1% | $2,708 | 27% |
| Put options | 25.4% | $2,545 | 41% |
| Bonds | 19.0% | $1,898 | 3% |
| Gold | 12.8% | $1,283 | 7% |
| High-tech stocks | 10.9% | $1,086 | 13% |
| Call options | 4.8% | $479 | 8% |
| **Portfolio** | | **$10,000** | **variance 0.000736, volatility 2.7%** |

That is less volatile than any single asset, bonds included (3.2%), at a return 4 points higher than bonds.

![Efficient frontier](figures/efficient_frontier.png)

**The frontier** (blue) traces the minimum risk for every target from the global minimum-variance portfolio (9.2% return, 2.1% volatility) up to 14%. The hollow circles are the eight Excel Solver results from 2023, and they sit on the curve. Risk climbs slowly at first and then sharply: past about 12.5%, the only way to add return is to load up on options.

**The put-option hedge** (orange, dashed). Puts are negatively correlated with foreign stocks (−0.56) and with high-tech stocks. Remove them and the whole frontier shifts right: the 11% target then costs 4.6% volatility, not 2.7%. Puts carry 41% of the optimal portfolio's risk on their own, but they cancel more risk elsewhere than they add.

![Weights along the frontier](figures/frontier_weights.png)

**How the mix shifts.** At low targets the portfolio is half bonds. As the target rises, bonds are replaced first by foreign stocks and puts, then gold drops out (around 12.7%), and the top of the frontier is almost entirely call and put options.

---

## Caveats

- The inputs are textbook values (Evans, *Statistics, Data Analysis and Decision Modeling*), not market or carrier data. The models are the point, not the numbers.
- Calls and puts are treated as assets with a fixed expected return and variance. Real option returns are skewed and path-dependent, which mean-variance analysis doesn't capture.
- Site-to-plant leg costs are taken as the reverse of plant-to-site costs, as in the original workbook. They are never used in an optimal plan.
- The LP dual values hold only for small changes; a large capacity change can switch which routes are used.

---

## Run it

```bash
pip install -r requirements.txt
python run_all.py     # solves both models, writes results/ and figures/
pytest -q             # 20 tests, including parity with the 2023 Excel results
```

```
src/optimization/
  data.py             case inputs + the Excel results used as test targets
  transshipment.py    direct and transshipment LPs, tie-breaks (handling, relay plants), route flexibility
  portfolio.py        Markowitz QP, efficient frontier, risk contributions
  figures.py          README charts
run_all.py            end-to-end run
tests/                regression tests against the Excel workbook
results/              CSV/JSON outputs
figures/              PNG charts
original/             2023 Excel Solver workbook and report (PDF, DOCX)
```

---

*Sahil Sood · ALY6050 Enterprise Analytics, Northeastern University (2023) · rebuilt 2026*
