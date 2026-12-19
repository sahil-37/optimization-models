"""Part I: minimum-cost waste routing, as linear programs solved with HiGHS.

Two models:

* **Direct** (transportation problem): every barrel goes straight from its plant
  to a disposal site.
* **Transshipment**: any plant or site may also act as an intermediate stop.

Both minimise total weekly shipping cost subject to shipping out all waste each
plant generates and respecting each site's weekly capacity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from . import data


@dataclass
class RoutingResult:
    cost: float
    flows: pd.DataFrame  # columns: origin, destination, barrels, cost_per_bbl, cost
    site_load: pd.Series  # barrels retained at each site
    capacity_value: pd.Series  # $/week saved per extra barrel of site capacity
    supply_cost: pd.Series  # marginal $/week of one extra barrel generated at a plant


def _flows_frame(arcs, x, cost_of) -> pd.DataFrame:
    rows = [
        (data.NODES[i], data.NODES[j], x[k], cost_of(i, j), x[k] * cost_of(i, j))
        for k, (i, j) in enumerate(arcs)
        if x[k] > 1e-4
    ]
    df = pd.DataFrame(rows, columns=["origin", "destination", "barrels", "cost_per_bbl", "cost"])
    df["barrels"] = df["barrels"].round(6)
    return df


def solve_direct() -> RoutingResult:
    """Plant -> site only."""
    n_p, n_s = len(data.PLANTS), len(data.SITES)
    arcs = [(i, n_p + j) for i in range(n_p) for j in range(n_s)]
    c = data.PLANT_TO_SITE.ravel()

    a_eq = np.zeros((n_p, len(arcs)))  # each plant ships all its waste
    a_ub = np.zeros((n_s, len(arcs)))  # each site within capacity
    for k, (i, j) in enumerate(arcs):
        a_eq[i, k] = 1
        a_ub[j - n_p, k] = 1

    res = linprog(c, A_ub=a_ub, b_ub=data.CAPACITY, A_eq=a_eq, b_eq=data.SUPPLY, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)

    flows = _flows_frame(arcs, res.x, lambda i, j: data.PLANT_TO_SITE[i, j - n_p])
    load = flows.groupby("destination")["barrels"].sum().reindex(data.SITES, fill_value=0.0)
    return RoutingResult(
        cost=float(res.fun),
        flows=flows,
        site_load=load,
        capacity_value=pd.Series(-res.ineqlin.marginals, index=data.SITES),
        supply_cost=pd.Series(res.eqlin.marginals, index=data.PLANTS),
    )


def _transshipment_lp():
    """Build the transshipment LP over every ordered pair of distinct nodes."""
    m = data.full_cost_matrix()
    n_p = len(data.PLANTS)
    n = len(data.NODES)
    arcs = [(i, j) for i in range(n) for j in range(n) if i != j]
    c = np.array([m[i, j] for i, j in arcs])

    # Plants: outflow - inflow = waste generated  (all waste leaves the plant network)
    # Sites:  inflow - outflow <= capacity        (net barrels retained at the site)
    a_eq = np.zeros((n_p, len(arcs)))
    a_ub = np.zeros((n - n_p, len(arcs)))
    for k, (i, j) in enumerate(arcs):
        if i < n_p:
            a_eq[i, k] += 1
        else:
            a_ub[i - n_p, k] -= 1
        if j < n_p:
            a_eq[j, k] -= 1
        else:
            a_ub[j - n_p, k] += 1
    return arcs, c, a_eq, a_ub, m


def solve_transshipment(fewest_handoffs: bool = True) -> RoutingResult:
    """Minimum-cost routing with intermediate stops.

    The LP has many optimal plans. With ``fewest_handoffs`` (default) two more
    stages break the tie, each keeping the earlier objectives at their optimum:

    1. an LP that minimises total barrel-legs (least handling of hazardous waste);
    2. a small MILP that minimises the number of plants used as relay stops.

    The result is unique, and matches the plan Excel Solver reported in 2023.
    Capacity values (duals) always come from the first, pure-cost LP.
    """
    arcs, c, a_eq, a_ub, m = _transshipment_lp()
    res = linprog(c, A_ub=a_ub, b_ub=data.CAPACITY, A_eq=a_eq, b_eq=data.SUPPLY, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    duals_cap, duals_sup = -res.ineqlin.marginals, res.eqlin.marginals

    x = res.x
    if fewest_handoffs:
        stage1 = linprog(
            np.ones(len(arcs)),
            A_ub=np.vstack([a_ub, c]),
            b_ub=np.append(data.CAPACITY, res.fun + 1e-6),
            A_eq=a_eq,
            b_eq=data.SUPPLY,
            method="highs",
        )
        if stage1.status != 0:
            raise RuntimeError(stage1.message)
        x = _fewest_relays(arcs, c, a_eq, a_ub, res.fun, stage1.fun)
    x = np.where(x < 1e-4, 0.0, np.round(x, 6))
    flows = _flows_frame(arcs, x, lambda i, j: m[i, j])
    inflow = flows.groupby("destination")["barrels"].sum()
    outflow = flows.groupby("origin")["barrels"].sum()
    load = (inflow.reindex(data.SITES, fill_value=0) - outflow.reindex(data.SITES, fill_value=0))
    return RoutingResult(
        cost=float(c @ x),
        flows=flows,
        site_load=load,
        capacity_value=pd.Series(duals_cap, index=data.SITES),
        supply_cost=pd.Series(duals_sup, index=data.PLANTS),
    )


def _fewest_relays(arcs, c, a_eq, a_ub, best_cost, best_legs) -> np.ndarray:
    """MILP: among plans at minimum cost and minimum handling, use the fewest relay plants.

    Variables are the arc flows x plus one binary y_p per plant, with
    inflow_p <= M * y_p, where M is total weekly waste.
    """
    n_arcs, n_p = len(arcs), len(data.PLANTS)
    big_m = data.SUPPLY.sum()

    link = np.zeros((n_p, n_arcs + n_p))
    for k, (_, j) in enumerate(arcs):
        if j < n_p:
            link[j, k] = 1
    link[np.arange(n_p), n_arcs + np.arange(n_p)] = -big_m

    pad = np.zeros((1, n_p))
    constraints = [
        LinearConstraint(np.hstack([a_eq, np.zeros((n_p, n_p))]), data.SUPPLY, data.SUPPLY),
        LinearConstraint(np.hstack([a_ub, np.zeros((len(a_ub), n_p))]), -np.inf, data.CAPACITY),
        LinearConstraint(np.hstack([c[None, :], pad]), -np.inf, best_cost + 1e-6),
        LinearConstraint(np.hstack([np.ones((1, n_arcs)), pad]), -np.inf, best_legs + 1e-6),
        LinearConstraint(link, -np.inf, 0),
    ]
    objective = np.concatenate([np.zeros(n_arcs), np.ones(n_p)])
    res = milp(
        objective,
        constraints=constraints,
        integrality=np.concatenate([np.zeros(n_arcs), np.ones(n_p)]),
        bounds=Bounds(0, np.concatenate([np.full(n_arcs, np.inf), np.ones(n_p)])),
    )
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x[:n_arcs]


def excel_transshipment_flows() -> pd.DataFrame:
    """The optimal routing Excel Solver reported in 2023 (workbook rows 55-63)."""
    m = data.full_cost_matrix()
    idx = {name: k for k, name in enumerate(data.NODES)}
    plan = [
        ("Denver", "Morganton", 45),
        ("Pineville", "Morganton", 17),
        ("Pineville", "Rockhill", 36),
        ("Morganton", "Florence", 42),
        ("Morganton", "Macon", 46),
        ("Morrisville", "Macon", 42),
        ("Rockhill", "Orangeburg", 65),
        ("Statesville", "Florence", 38),
    ]
    rows = [(o, d, float(b), m[idx[o], idx[d]], b * m[idx[o], idx[d]]) for o, d, b in plan]
    return pd.DataFrame(rows, columns=["origin", "destination", "barrels", "cost_per_bbl", "cost"])


def route_flexibility(tol: float = 1e-6) -> pd.DataFrame:
    """Range of barrels each route can carry across *all* minimum-cost plans.

    The transshipment LP has many optimal solutions. For every route we fix total
    cost at its optimum and solve two more LPs, minimising and then maximising the
    flow on that route. Routes with min == max are the same in every optimal plan;
    the rest can be traded off at no cost.
    """
    arcs, c, a_eq, a_ub, _ = _transshipment_lp()
    base = linprog(c, A_ub=a_ub, b_ub=data.CAPACITY, A_eq=a_eq, b_eq=data.SUPPLY, method="highs")
    a_ub2 = np.vstack([a_ub, c])
    b_ub2 = np.append(data.CAPACITY, base.fun + tol)

    rows = []
    for k, (i, j) in enumerate(arcs):
        obj = np.zeros(len(arcs))
        obj[k] = 1
        lo = linprog(obj, A_ub=a_ub2, b_ub=b_ub2, A_eq=a_eq, b_eq=data.SUPPLY, method="highs").fun
        hi = -linprog(-obj, A_ub=a_ub2, b_ub=b_ub2, A_eq=a_eq, b_eq=data.SUPPLY, method="highs").fun
        if hi > 1e-4:
            rows.append((data.NODES[i], data.NODES[j], round(lo, 4), round(hi, 4)))
    df = pd.DataFrame(rows, columns=["origin", "destination", "min_barrels", "max_barrels"])
    df["fixed"] = (df["max_barrels"] - df["min_barrels"]).abs() < 1e-4
    return df.sort_values(["fixed", "max_barrels"], ascending=[False, False]).reset_index(drop=True)
