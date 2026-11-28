import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

REGULARISERS = [
    "none",
    "recurrent_dropout",
    "variational_dropout",
    "update_dropout",
    "zoneout_cell",
    "zoneout_hidden",
    "zoneout_both",
]
LINE_STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (1, 3))]
PANELS = [(a, i) for a in ("lstm", "gru") for i in ("conventional", "chrono")]

plt.rcParams.update(
    {"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
     "savefig.bbox": "tight"}
)

TEXT_WIDTH = 5.15


def outcomes(table, path):
    tasks = list(table["task"].unique())
    fig, axes = plt.subplots(len(tasks), 1, figsize=(TEXT_WIDTH, 3.1 * len(tasks)), squeeze=False)
    for ax, task in zip(axes[:, 0], tasks):
        t = table[table["task"] == task]
        lengths = sorted(t["length"].unique())
        columns = [(a, i, l) for a, i in PANELS for l in lengths]
        grid = np.full((len(REGULARISERS), len(columns)), np.nan)
        for _, row in t.iterrows():
            r = REGULARISERS.index(row["regulariser"])
            c = columns.index((row["arch"], row["init"], row["length"]))
            grid[r, c] = row["solved"] / row["runs"]
            ax.text(
                c,
                r,
                f"{int(row['solved'])}/{int(row['runs'])}\n{int(round(row['restricted_mean_time'], -2))}",
                ha="center",
                va="center",
                linespacing=1.05,
                color="white" if grid[r, c] > 0.6 else "black",
            )
        ax.imshow(grid, cmap="Greens", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(REGULARISERS)), [r.replace("_", " ") for r in REGULARISERS])
        ax.set_xticks(range(len(columns)), [str(l) for _, _, l in columns])
        ax.tick_params(length=0)
        for group, (arch, init) in enumerate(PANELS):
            ax.text(
                group * len(lengths) + (len(lengths) - 1) / 2,
                -0.65,
                f"{arch.upper()} {'conv.' if init == 'conventional' else 'chrono'}",
                ha="center",
                va="bottom",
            )
        for boundary in range(len(lengths), len(columns), len(lengths)):
            ax.axvline(boundary - 0.5, color="white", lw=2)
        ax.set_title(task, loc="left", pad=14, fontweight="bold")
        ax.set_xlabel("sequence length T")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def curves(frame, path, task, length, update, mode="eval"):
    c = frame[
        (frame["task"] == task)
        & (frame["length"] == length)
        & (frame["update"] == update)
        & (frame["mode"] == mode)
    ]
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, (arch, init) in zip(axes.flat, PANELS):
        g = c[(c["arch"] == arch) & (c["init"] == init)]
        for regulariser in REGULARISERS:
            r = g[g["regulariser"] == regulariser]
            if r.empty:
                continue
            mean = r.groupby("lag")["state_log_mean"].mean() / np.log(10)
            ax.plot(
                mean.index,
                mean.to_numpy(),
                label=regulariser.replace("_", " "),
                color=f"C{REGULARISERS.index(regulariser)}",
                ls=LINE_STYLES[REGULARISERS.index(regulariser)],
                lw=1.2,
            )
        ax.set_title(f"{arch.upper()}, {init}")
    for ax in axes[:, 0]:
        ax.set_ylabel("log10 input sensitivity")
    for ax in axes[-1]:
        ax.set_xlabel("lag k")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, dpi=300)
    plt.close(fig)


def slope_vs_time(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, task in zip(axes, ("adding", "recall")):
        d = data[data["task"] == task]
        for init, marker in (("conventional", "o"), ("chrono", "^")):
            for solved, face in ((True, None), (False, "none")):
                g = d[(d["init"] == init) & (d["solved"] == solved)]
                time = g["solved_at"].fillna(g["max_updates"])
                ax.scatter(
                    g["state_slope"],
                    time,
                    marker=marker,
                    s=14,
                    facecolors=face,
                    edgecolors="C0" if init == "conventional" else "C1",
                    label=f"{init}, {'solved' if solved else 'not solved'}",
                )
        ax.set_title(task)
        ax.set_xlabel("input-sensitivity slope s per step at update 100")
    axes[0].set_ylabel("updates to solve (budget if not solved)")
    axes[0].legend(fontsize=7)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def prediction(predictions, path):
    y = predictions["solved"].to_numpy(int)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for column, label in (("baseline", "baseline"), ("full", "baseline + gradient slope")):
        fpr, tpr, _ = roc_curve(y, predictions[column])
        axes[0].plot(fpr, tpr, label=label)
        observed, predicted = calibration_curve(y, predictions[column], n_bins=10, strategy="quantile")
        axes[1].plot(predicted, observed, marker="o", ms=3, label=label)
    axes[0].plot([0, 1], [0, 1], color="grey", lw=0.8)
    axes[1].plot([0, 1], [0, 1], color="grey", lw=0.8)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC, held-out conditions")
    axes[1].set(xlabel="predicted probability", ylabel="observed frequency", title="Calibration")
    axes[0].legend(fontsize=7)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def within_condition(data, path):
    """Update-100 slope of every run in the conditions with mixed outcomes; filled
    markers reached the criterion."""
    data = data.copy()
    data["label"] = (
        data["task"]
        + " T="
        + data["length"].astype(str)
        + ", "
        + data["arch"].str.upper()
        + ", "
        + data["regulariser"].str.replace("_", " ")
    )
    labels = sorted(data["label"].unique())
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.3 * len(labels) + 1.0), layout="constrained")
    for row, label in enumerate(labels):
        g = data[data["label"] == label]
        jitter = (np.arange(len(g)) % 3 - 1) * 0.12
        solved = g["solved"].to_numpy()
        ax.scatter(g["state_slope"][solved], row + jitter[solved], s=16, color="C2", label="reached criterion" if row == 0 else None)
        ax.scatter(
            g["state_slope"][~solved],
            row + jitter[~solved],
            s=16,
            facecolors="none",
            edgecolors="C3",
            label="did not" if row == 0 else None,
        )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("slope s per step at update 100 (evaluation mode)")
    fig.legend(loc="outside upper center", ncol=2, frameon=False)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path)
    plt.close(fig)
