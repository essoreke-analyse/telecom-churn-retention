"""From scores to decisions: expected gain, profit curve and campaign policies."""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn.data import PROJECT_ROOT, load_config, load_raw
from churn.features import build_features, duplicate_groups, split_xy
from churn.tune import nested_cv


def expected_gain(proba, value, success_rate: float, cost: float) -> np.ndarray:
    """Expected net gain of contacting a customer, known BEFORE the outcome."""
    return np.asarray(proba) * success_rate * np.asarray(value) - cost


def realized_profit(y, value, success_rate: float, cost: float) -> np.ndarray:
    """Profit per contacted customer once the truth is known.

    A real churner is saved with probability `success_rate` (worth `value`);
    every contacted customer costs `cost`, churner or not.
    """
    return np.asarray(y) * success_rate * np.asarray(value) - cost


def profit_curve(y, value, order, success_rate: float, cost: float) -> np.ndarray:
    """Cumulative profit when contacting the first k customers of `order`.

    Returns an array of length n + 1 (index k = number of customers contacted).
    """
    per_customer = realized_profit(y, value, success_rate, cost)[order]
    return np.concatenate([[0.0], np.cumsum(per_customer)])


def evaluate_policy(y, value, contacted, success_rate: float, cost: float) -> dict:
    """Summarise a campaign defined by a boolean mask of contacted customers."""
    y = np.asarray(y)
    contacted = np.asarray(contacted, dtype=bool)
    profit = realized_profit(y, value, success_rate, cost)[contacted].sum()
    return {
        "contacted": int(contacted.sum()),
        "share_contacted": float(contacted.mean()),
        "churners_reached": int(y[contacted].sum()),
        "recall": float(y[contacted].sum() / y.sum()),
        "profit": float(profit),
    }


def policy_table(y, value, proba, success_rate: float, cost: float) -> pd.DataFrame:
    """Compare the three ways of choosing who to contact."""
    y, value, proba = map(np.asarray, (y, value, proba))
    order = np.argsort(-proba, kind="stable")
    curve = profit_curve(y, value, order, success_rate, cost)
    k_best = int(np.argmax(curve))

    best_mask = np.zeros(len(y), dtype=bool)
    best_mask[order[:k_best]] = True
    gain_mask = expected_gain(proba, value, success_rate, cost) > 0

    rows = {
        "contact everyone": evaluate_policy(y, value, np.ones(len(y), bool), success_rate, cost),
        "top-k by probability (k chosen with hindsight)": evaluate_policy(y, value, best_mask, success_rate, cost),
        "expected-gain rule (applicable)": evaluate_policy(y, value, gain_mask, success_rate, cost),
    }
    return pd.DataFrame(rows).T


def success_rates_by_status(is_inactive, active_rate: float, inactive_rate: float) -> np.ndarray:
    """Per-customer success rate: an offer is less likely to win back a customer already inactive.

    `expected_gain`, `realized_profit` and `evaluate_policy` accept this array in place of a scalar.
    """
    return np.where(np.asarray(is_inactive, dtype=bool), inactive_rate, active_rate)


def profit_by_status(y, value, contacted, is_inactive, success_rate, cost) -> dict:
    """Split the realised profit of a campaign between active and already-inactive customers."""
    contacted = np.asarray(contacted, dtype=bool)
    inactive = np.asarray(is_inactive, dtype=bool)
    per_customer = realized_profit(y, value, success_rate, cost)
    return {
        "share_inactive_contacted": float(inactive[contacted].mean()) if contacted.any() else 0.0,
        "profit_from_inactive": float(per_customer[contacted & inactive].sum()),
        "profit_from_active": float(per_customer[contacted & ~inactive].sum()),
    }


def sensitivity(y, value, proba, success_rates, costs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Profit and share contacted of the expected-gain rule over an assumptions grid."""
    y, value, proba = map(np.asarray, (y, value, proba))
    profit = pd.DataFrame(index=costs, columns=success_rates, dtype=float)
    share = profit.copy()
    for c in costs:
        for s in success_rates:
            mask = expected_gain(proba, value, s, c) > 0
            res = evaluate_policy(y, value, mask, s, c)
            profit.loc[c, s] = res["profit"]
            share.loc[c, s] = res["share_contacted"]
    profit.index.name = share.index.name = "offer_cost"
    profit.columns.name = share.columns.name = "success_rate"
    return profit, share


def plot_profit_curve(y, value, proba, success_rate, cost, title, path) -> None:
    """Profit curve by churn probability, with the two policies of `policy_table` marked.

    - the curve ranks customers by probability only, and its maximum is chosen with
      hindsight (red dashed line): a benchmark, not an applicable rule;
    - the expected-gain rule (green point) also uses customer value, so it does not
      follow this ranking and is not on the curve; it can be computed before the campaign.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, value, proba = map(np.asarray, (y, value, proba))
    n = len(y)
    order = np.argsort(-proba, kind="stable")
    curve = profit_curve(y, value, order, success_rate, cost)
    k_best = int(np.argmax(curve))
    rule = evaluate_policy(y, value, expected_gain(proba, value, success_rate, cost) > 0,
                           success_rate, cost)
    rule_x = rule["share_contacted"] * 100

    def gain(x: float) -> str:  # +13 054 : signe et espace comme séparateur de milliers
        return f"{x:+,.0f}".replace(",", "\u202f")

    plt.figure(figsize=(8, 5.6))
    plt.plot(np.arange(len(curve)) / n * 100, curve,
             label="Classement par probabilité de départ")
    plt.axhline(0, color="grey", linewidth=0.8)
    plt.axvline(k_best / n * 100, color="red", linestyle="--",
                label=f"Meilleur seuil choisi après coup : {k_best / n:.0%} des clients "
                      f"(gain {gain(curve[k_best])})")
    plt.scatter([rule_x], [rule["profit"]], s=90, color="green", zorder=5,
                label=f"Règle du gain attendu, applicable : {rule['share_contacted']:.0%} des clients "
                      f"(gain {gain(rule['profit'])})")
    plt.annotate(f"Tout le monde contacté : {gain(curve[-1])}",
                 xy=(100, curve[-1]), xytext=(62, curve[-1]),
                 va="center", fontsize=9, color="dimgray",
                 arrowprops=dict(arrowstyle="->", color="dimgray"))
    plt.xlabel("% de clients contactés")
    plt.ylabel("Gain net (unités de customer_value)")
    plt.title(title)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    cfg = load_config()
    seed = cfg["project"]["seed"]
    biz = cfg["business"]
    s, c = biz["success_rate"], biz["offer_cost"]

    df = build_features(load_raw())
    X, y = split_xy(df)
    groups = duplicate_groups(df).to_numpy()
    value = X["customer_value"].to_numpy()
    y_np = y.to_numpy()

    versions = {
        "full": X,
        "early_warning": X.drop(columns=["complains", "is_inactive"]),
    }
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    for vname, Xv in versions.items():
        print(f"\n##### Version: {vname} (out-of-fold scores, tuned gradient boosting) #####")
        _, oof, _ = nested_cv("hist_gradient_boosting", Xv, y, groups, seed=seed)

        print(f"\nAssumptions: offer cost = {c}, success rate = {s:.0%}")
        print(policy_table(y_np, value, oof, s, c).round(3).to_string())

        profit, share = sensitivity(y_np, value, oof, biz["sensitivity"]["success_rates"],
                                    biz["sensitivity"]["offer_costs"])
        print("\nProfit of the expected-gain rule (rows: offer cost, columns: success rate)")
        print(profit.round(0).to_string())
        print("\nShare of customers contacted")
        print(share.round(3).to_string())

        everyone = [evaluate_policy(y_np, value, np.ones(len(y_np), bool), sr, oc)["profit"]
                    for oc in biz["sensitivity"]["offer_costs"]
                    for sr in biz["sensitivity"]["success_rates"]]
        print("\nProfit of contacting everyone, same grid (flattened, row by row):")
        print(np.round(everyone, 0))

        inactive = df["is_inactive"].to_numpy() == 1
        rule = expected_gain(oof, value, s, c) > 0
        split = profit_by_status(y_np, value, rule, inactive, s, c)
        print(f"\nExpected-gain rule: {split['share_inactive_contacted']:.0%} of contacted customers are already inactive; "
              f"profit from inactive = {split['profit_from_inactive']:.0f}, from active = {split['profit_from_active']:.0f}")

        s_in = biz["scenario_inactive"]["inactive_success_rate"]
        rates = success_rates_by_status(inactive, s, s_in)
        naive = evaluate_policy(y_np, value, rule, rates, c)
        aware_mask = expected_gain(oof, value, rates, c) > 0
        aware = evaluate_policy(y_np, value, aware_mask, rates, c)
        print(f"Scenario: offer works for {s_in:.0%} of inactive customers (vs {s:.0%} for active ones)")
        print(f"  same contact list as above : profit {naive['profit']:.0f} ({naive['share_contacted']:.1%} contacted)")
        print(f"  rule using the lower rate  : profit {aware['profit']:.0f} ({aware['share_contacted']:.1%} contacted)")

        plot_profit_curve(y_np, value, oof, s, c,
                          f"Courbe de profit (modèle {'complet' if vname == 'full' else 'alerte précoce'})",
                          fig_dir / f"profit_curve_{vname}.png")


if __name__ == "__main__":
    main()