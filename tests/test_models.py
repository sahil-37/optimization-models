"""Regression tests: the Python models must reproduce the 2023 Excel Solver results."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from optimization import data, portfolio, transshipment  # noqa: E402

# ---------------------------------------------------------------- Part I


@pytest.fixture(scope="module")
def direct():
    return transshipment.solve_direct()


@pytest.fixture(scope="module")
def trans():
    return transshipment.solve_transshipment()


def test_direct_cost_matches_excel(direct):
    assert direct.cost == pytest.approx(data.EXCEL_DIRECT_COST)


def test_transshipment_cost_matches_excel(trans):
    assert trans.cost == pytest.approx(data.EXCEL_TRANSSHIPMENT_COST)


@pytest.mark.parametrize("plan", ["direct", "trans"])
def test_every_barrel_reaches_a_site_within_capacity(plan, request):
    res = request.getfixturevalue(plan)
    assert res.site_load.sum() == pytest.approx(data.SUPPLY.sum())
    assert (res.site_load.values <= data.CAPACITY + 1e-6).all()


def test_plant_flow_conservation(trans):
    f = trans.flows
    for i, p in enumerate(data.PLANTS):
        out = f.loc[f.origin == p, "barrels"].sum()
        inn = f.loc[f.destination == p, "barrels"].sum()
        assert out - inn == pytest.approx(data.SUPPLY[i])


def test_excel_plan_is_feasible_and_optimal():
    xl = transshipment.excel_transshipment_flows()
    assert xl["cost"].sum() == pytest.approx(data.EXCEL_TRANSSHIPMENT_COST)


def test_fewest_handoffs_tiebreak_recovers_excel_plan(trans):
    xl = transshipment.excel_transshipment_flows()
    key = lambda df: sorted(zip(df.origin, df.destination, df.barrels.round(6)))  # noqa: E731
    assert key(trans.flows) == key(xl)


def test_capacity_values(trans):
    assert trans.capacity_value.to_dict() == pytest.approx(
        {"Orangeburg": 4.0, "Florence": 1.0, "Macon": 0.0}
    )


# ---------------------------------------------------------------- Part II


def test_covariance_is_positive_definite():
    assert np.linalg.eigvalsh(data.COVARIANCE).min() > 0


def test_11pct_portfolio_matches_excel():
    p = portfolio.min_variance(0.11)
    np.testing.assert_allclose(p.weights, data.EXCEL_WEIGHTS_AT_11PCT, atol=1e-5)
    assert p.variance == pytest.approx(0.000735635, rel=1e-6)
    assert p.weights.sum() == pytest.approx(1.0)
    assert p.expected_return >= 0.11 - 1e-9


@pytest.mark.parametrize("target,excel_var", sorted(data.EXCEL_FRONTIER.items()))
def test_frontier_matches_excel(target, excel_var):
    assert portfolio.min_variance(target).variance == pytest.approx(excel_var, rel=1e-5)


def test_risk_contributions_sum_to_one():
    w = portfolio.min_variance(0.11).weights
    assert portfolio.risk_contributions(w).sum() == pytest.approx(1.0)


def test_removing_puts_raises_risk():
    puts = data.ASSETS.index("Put options")
    with_puts = portfolio.min_variance(0.11).volatility
    without = portfolio.min_variance(0.11, exclude=[puts]).volatility
    assert without > with_puts * 1.5
