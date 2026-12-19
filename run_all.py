"""Solve both models, write result tables to results/ and figures to figures/.

    python run_all.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from optimization import data, figures, portfolio, transshipment  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PUTS = data.ASSETS.index("Put options")


def part1() -> dict:
    direct = transshipment.solve_direct()
    trans = transshipment.solve_transshipment()
    flex = transshipment.route_flexibility()

    direct.flows.to_csv(RESULTS / "part1_direct_plan.csv", index=False)
    trans.flows.to_csv(RESULTS / "part1_transshipment_plan.csv", index=False)
    flex.to_csv(RESULTS / "part1_route_flexibility.csv", index=False)
    pd.DataFrame(
        {
            "capacity": data.CAPACITY,
            "load_direct": direct.site_load.values,
            "load_transshipment": trans.site_load.values,
            "value_per_extra_bbl_direct": direct.capacity_value.values,
            "value_per_extra_bbl_transshipment": trans.capacity_value.values,
        },
        index=pd.Index(data.SITES, name="site"),
    ).to_csv(RESULTS / "part1_site_capacity.csv")

    figures.routing_maps(direct, trans, FIGURES / "routing_plans.png")

    return {
        "direct_cost": direct.cost,
        "transshipment_cost": trans.cost,
        "weekly_saving": direct.cost - trans.cost,
        "saving_pct": (direct.cost - trans.cost) / direct.cost,
        "barrel_legs_direct": float(direct.flows.barrels.sum()),
        "barrel_legs_transshipment": float(trans.flows.barrels.sum()),
        "capacity_value_transshipment": trans.capacity_value.to_dict(),
        "routes_fixed_in_every_optimal_plan": flex.loc[flex.fixed & (flex.max_barrels > 0),
                                                       ["origin", "destination", "max_barrels"]]
        .to_dict("records"),
    }


def part2() -> dict:
    gmv = portfolio.min_variance()
    at11 = portfolio.min_variance(0.11)
    at11_no_puts = portfolio.min_variance(0.11, exclude=[PUTS])

    targets = np.round(np.arange(0.100, 0.1351, 0.005), 3)
    portfolio.frontier(targets).round(6).to_csv(RESULTS / "part2_frontier_table.csv", index=False)

    alloc = pd.DataFrame(
        {
            "weight": at11.weights,
            "dollars": at11.weights * data.BUDGET,
            "risk_share": portfolio.risk_contributions(at11.weights).values,
            "weight_without_puts": at11_no_puts.weights,
        },
        index=pd.Index(data.ASSETS, name="asset"),
    )
    alloc.round(4).to_csv(RESULTS / "part2_allocation_11pct.csv")

    fine = np.linspace(gmv.expected_return, 0.1399, 120)
    front = portfolio.frontier(fine)
    fine_np = np.linspace(portfolio.min_variance(exclude=[PUTS]).expected_return, 0.1399, 120)
    front_np = portfolio.frontier(fine_np, exclude=[PUTS])
    figures.frontier_chart(front, front_np, (at11.volatility, at11.expected_return),
                           FIGURES / "efficient_frontier.png")
    figures.weights_chart(front, FIGURES / "frontier_weights.png")

    lo, hi = portfolio.min_variance(0.10), portfolio.min_variance(0.135)
    return {
        "weights_at_11pct": dict(zip(data.ASSETS, at11.weights.round(4))),
        "variance_at_11pct": at11.variance,
        "volatility_at_11pct": at11.volatility,
        "volatility_at_11pct_without_puts": at11_no_puts.volatility,
        "global_min_variance": {"return": gmv.expected_return, "volatility": gmv.volatility},
        "variance_ratio_13.5_vs_10": hi.variance / lo.variance,
        "volatility_ratio_13.5_vs_10": hi.volatility / lo.volatility,
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    summary = {"part1_transport": part1(), "part2_portfolio": part2()}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
