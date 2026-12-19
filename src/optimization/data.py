"""Case inputs, transcribed from the original workbook (original/Optimization.xlsx).

Part I  - Rockhill Shipping & Transport / Chimotoxic hazardous-waste contract.
Part II - Six-asset investment allocation (Markowitz).

Both cases come from Evans, *Statistics, Data Analysis and Decision Modeling*.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Part I: waste transport
# ---------------------------------------------------------------------------

PLANTS = ["Denver", "Morganton", "Morrisville", "Pineville", "Rockhill", "Statesville"]
SITES = ["Orangeburg", "Florence", "Macon"]
NODES = PLANTS + SITES

# Barrels of waste generated per week at each plant.
SUPPLY = np.array([45, 26, 42, 53, 29, 38], dtype=float)

# Barrels per week each disposal site can accept.
CAPACITY = np.array([65, 80, 105], dtype=float)

# $/barrel, plant -> site (workbook Table 1).
PLANT_TO_SITE = np.array(
    [
        [12, 15, 17],
        [14, 9, 10],
        [13, 20, 11],
        [17, 16, 19],
        [7, 14, 12],
        [22, 16, 18],
    ],
    dtype=float,
)

# $/barrel, plant -> plant (workbook Table 2). Diagonal is unused.
PLANT_TO_PLANT = np.array(
    [
        [0, 3, 4, 9, 5, 4],
        [6, 0, 7, 6, 9, 4],
        [5, 7, 0, 3, 4, 9],
        [5, 4, 3, 0, 3, 11],
        [5, 9, 5, 3, 0, 14],
        [4, 7, 11, 12, 8, 0],
    ],
    dtype=float,
)

# $/barrel, site -> site (workbook Table 3). Diagonal is unused.
SITE_TO_SITE = np.array(
    [
        [0, 12, 10],
        [12, 0, 15],
        [10, 15, 0],
    ],
    dtype=float,
)


def full_cost_matrix() -> np.ndarray:
    """9x9 $/barrel matrix over all nodes (plants then sites).

    Site -> plant costs are taken as the transpose of plant -> site, as in the
    original workbook.
    """
    n_p, n_s = len(PLANTS), len(SITES)
    m = np.zeros((n_p + n_s, n_p + n_s))
    m[:n_p, :n_p] = PLANT_TO_PLANT
    m[:n_p, n_p:] = PLANT_TO_SITE
    m[n_p:, :n_p] = PLANT_TO_SITE.T
    m[n_p:, n_p:] = SITE_TO_SITE
    return m


# ---------------------------------------------------------------------------
# Part II: portfolio
# ---------------------------------------------------------------------------

ASSETS = ["Bonds", "High-tech stocks", "Foreign stocks", "Call options", "Put options", "Gold"]

BUDGET = 10_000  # dollars

# Expected annual returns.
EXPECTED_RETURN = np.array([0.07, 0.12, 0.11, 0.14, 0.14, 0.09])

# Covariance matrix of annual returns (workbook Part 2, Table 1).
COVARIANCE = np.array(
    [
        [0.00100, 0.00030, -0.00030, 0.00035, -0.00035, 0.00040],
        [0.00030, 0.00900, 0.00040, 0.00160, -0.00160, 0.00060],
        [-0.00030, 0.00040, 0.00800, 0.00150, -0.00550, -0.00070],
        [0.00035, 0.00160, 0.00150, 0.01200, -0.00050, 0.00080],
        [-0.00035, -0.00160, -0.00550, -0.00050, 0.01200, -0.00080],
        [0.00040, 0.00060, -0.00070, 0.00080, -0.00080, 0.00500],
    ]
)

# ---------------------------------------------------------------------------
# Results recorded in the 2023 Excel Solver workbook, used as regression targets.
# ---------------------------------------------------------------------------

EXCEL_DIRECT_COST = 2988.0
EXCEL_TRANSSHIPMENT_COST = 2674.0
EXCEL_WEIGHTS_AT_11PCT = np.array(
    [
        0.1898058899708323,
        0.10863042359909493,
        0.27082788308892786,
        0.04794274694050919,
        0.25447020736277354,
        0.12832284903786206,
    ]
)
EXCEL_FRONTIER = {  # target return -> minimised variance
    0.100: 0.0005139065243374781,
    0.105: 0.0006032727015266914,
    0.110: 0.000735635485364649,
    0.115: 0.0009109948458962938,
    0.120: 0.0011293513992254,
    0.125: 0.0014634977223571424,
    0.130: 0.0020979200762332724,
    0.135: 0.0034962482661452373,
}
