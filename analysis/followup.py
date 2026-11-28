"""Analyses of the follow-up plans, specified in README.md before the runs.

- more_seeds: confirmatory test, on seeds 5–19 only, that within mixed conditions the
  update-100 state slope ranks runs reaching the validation criterion above runs that
  do not, while the update-100 validation loss does not. The prespecified interval
  resamples conditions; seed and crossed intervals are reported as sensitivity checks,
  with the paired slope-minus-loss difference and the concordance of each condition.
- long_budget: how many of the conditions below the 5000-update ceiling reach the
  criterion within 20 000 updates.
- chrono_mismatch: success and time to solve with chrono horizon T/4 and 4T against
  the matched horizon T and conventional initialisation.
- fixed_bias, gru_keep: success and time to solve with a common bias at log(T/2) and, for
  the GRU, an update-gate bias of -1, against conventional and chrono initialisation.
- lr_3e-4, lr_3e-3: success and time to solve of conventional and chrono initialisation
  at the two other learning rates, with the main grid as 1e-3.
"""

import os

import pandas as pd

from . import figures, prediction, reach
from .data import CONDITION, censored_time, load, load_runs


def confirmatory(root, rng):
    runs, history, curves = load(os.path.join(root, "more_seeds"))
    summaries = reach.summarise(curves)
    data = prediction.landmark_frame(runs, history, summaries)
    data["negative_log_landmark_loss"] = -data["log_landmark_loss"]
    rows = {}
    for predictor in (prediction.PRIMARY, "negative_log_landmark_loss"):
        rows[predictor] = prediction.within_condition_auc(data, predictor, rng)
    rows["slope minus loss"] = prediction.paired_difference(
        data, prediction.PRIMARY, "negative_log_landmark_loss", rng
    )
    per_condition = prediction.per_condition_auc(data, prediction.PRIMARY)
    solved = data.groupby(CONDITION)["solved"].agg(["sum", "size"]).reset_index()
    return pd.DataFrame(rows).T, solved, data, per_condition


def long_budget(root):
    long = load_runs(os.path.join(root, "long_budget"))
    main = load_runs(os.path.join(root, "main"))
    long["solved_by_5000"] = long["solved_at"].le(5000)
    table = long.groupby(CONDITION).agg(
        runs=("solved", "size"),
        solved_by_5000=("solved_by_5000", "sum"),
        solved_by_20000=("solved", "sum"),
        median_solved_at=("solved_at", "median"),
    )
    reference = main.groupby(CONDITION)["solved"].sum().rename("main_grid_solved")
    return table.join(reference).reset_index()


def chrono_mismatch(root):
    mismatch = load_runs(os.path.join(root, "chrono_mismatch"))
    main = load_runs(os.path.join(root, "main"))
    runs = pd.concat([mismatch, main[main["regulariser"] == "none"]], ignore_index=True)
    runs["time"] = censored_time(runs)
    table = runs.groupby(["task", "length", "arch", "init"]).agg(
        runs=("solved", "size"),
        solved=("solved", "sum"),
        restricted_mean_time=("time", "mean"),
    )
    order = {"conventional": 0, "chrono-short": 1, "chrono": 2, "chrono-long": 3}
    table = table.reset_index().assign(order=lambda t: t["init"].map(order))
    return table.sort_values(["task", "length", "arch", "order"]).drop(columns="order")


def outcome_counts(runs, by):
    runs = runs.assign(time=censored_time(runs))
    table = runs.groupby(by).agg(
        runs=("solved", "size"),
        solved=("solved", "sum"),
        solved_on_test=("solved_on_test", "sum"),
        restricted_mean_time=("time", "mean"),
    )
    return table.reset_index()


def init_baselines(root):
    main = load_runs(os.path.join(root, "main"))
    plans = [load_runs(os.path.join(root, plan)) for plan in ("fixed_bias", "gru_keep") if available(root, plan)]
    runs = pd.concat([main[main["regulariser"] == "none"], *plans], ignore_index=True)
    table = outcome_counts(runs, ["task", "length", "arch", "init"])
    order = {"conventional": 0, "gru-keep": 1, "fixed-bias": 2, "chrono": 3}
    table = table.assign(order=lambda t: t["init"].map(order))
    return table.sort_values(["task", "length", "arch", "order"]).drop(columns="order")


def learning_rates(root):
    main = load_runs(os.path.join(root, "main"))
    frames = [main[main["regulariser"] == "none"].assign(learning_rate=1e-3)]
    for plan in ("lr_3e-4", "lr_3e-3"):
        if available(root, plan):
            frames.append(load_runs(os.path.join(root, plan)).assign(learning_rate=float(plan[3:])))
    table = outcome_counts(pd.concat(frames, ignore_index=True), ["task", "length", "arch", "learning_rate", "init"])
    return table.sort_values(["task", "length", "arch", "learning_rate", "init"], ascending=[True, True, True, True, False])


def at_least_as_many(table, by, better, worse):
    solved = table.pivot_table(index=by, columns="init", values="solved")
    solved = solved.dropna(subset=[better, worse])
    return int((solved[better] >= solved[worse]).sum()), len(solved)


def available(root, plan):
    return os.path.exists(os.path.join(root, plan, "runs.csv"))


def run_all(root, out, rng):
    if available(root, "more_seeds"):
        auc, solved, data, per_condition = confirmatory(root, rng)
        per_condition.to_csv(os.path.join(out, "confirmatory_per_condition.csv"), index=False)
        mixed = data.groupby(CONDITION)["solved"].transform(lambda s: 0 < s.sum() < len(s))
        figures.within_condition(data[mixed], os.path.join(out, "within_condition_seeds_5_19.pdf"))
        auc.to_csv(os.path.join(out, "confirmatory_within_condition.csv"))
        solved.to_csv(os.path.join(out, "more_seeds_solved.csv"), index=False)
        print("confirmatory within-condition concordance, seeds 5-19")
        print(auc.round(3).to_string())
    if available(root, "long_budget"):
        table = long_budget(root)
        table.to_csv(os.path.join(out, "long_budget.csv"), index=False)
        print(table.to_string(index=False))
    if available(root, "chrono_mismatch"):
        table = chrono_mismatch(root)
        table.to_csv(os.path.join(out, "chrono_mismatch.csv"), index=False)
        print(table.round(0).to_string(index=False))
    if available(root, "fixed_bias"):
        table = init_baselines(root)
        table.to_csv(os.path.join(out, "init_baselines.csv"), index=False)
        print(table.round(0).to_string(index=False))
        held, total = at_least_as_many(table, ["task", "length", "arch"], "fixed-bias", "conventional")
        print(f"H1 fixed-bias solved >= conventional in {held} of {total} conditions")
    if available(root, "lr_3e-4") and available(root, "lr_3e-3"):
        table = learning_rates(root)
        table.to_csv(os.path.join(out, "learning_rates.csv"), index=False)
        print(table.round({"restricted_mean_time": 0}).to_string(index=False))
        new_rates = table[table["learning_rate"] != 1e-3]
        held, total = at_least_as_many(new_rates, ["task", "length", "arch", "learning_rate"], "chrono", "conventional")
        print(f"H2 chrono solved >= conventional in {held} of {total} conditions at the two new rates")
