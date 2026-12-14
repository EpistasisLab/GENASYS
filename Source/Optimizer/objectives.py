"""The names of NSGA-II's second objective, the one minimized alongside performance.

Kept apart from evolver.py so that runner.py and the reporting code can name the
objective without importing the EA (and with it every agent factory).
"""

# USD, each agent priced at its own model's usd rates from model_config.json.
OBJECTIVE_USD_COST = "usd_cost"

# Active-Parameter-Weighted Tokens: each agent's tokens weighted by its model's apwt rates
# (Experiment/updates.md section 6). With each rate set to the model's active parameters in
# billions and per_tokens 1, the value is raw B-parameter·tokens.
OBJECTIVE_APWT = "apwt"

VALID_OBJECTIVES = (OBJECTIVE_USD_COST, OBJECTIVE_APWT)

# --- display ---------------------------------------------------------------------------
# How the two objectives are named and printed in plots, the console and the CSVs.

# Objective 1, the score NSGA-II maximizes.
PERFORMANCE_LABEL = "ROC-AUC"

# ROC-AUC of a coin flip; drawn as a reference line on every front plot.
PERFORMANCE_NO_SKILL = 0.5

OBJECTIVE_2_LABELS = {
    OBJECTIVE_USD_COST: "Cost (USD)",
    OBJECTIVE_APWT: "APWT (B-parameter·tokens)",
}


def format_objective_2(value: float, objective_2: str, decimals: int) -> str:
    """``$0.37`` for cost (``decimals`` places), ``31,000`` for APWT."""
    assert objective_2 in VALID_OBJECTIVES, f"Unknown objective_2: {objective_2}."
    if objective_2 == OBJECTIVE_USD_COST:
        return f"${value:,.{decimals}f}"
    return f"{value:,.0f}"
