from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import hashlib

CSV = Path("selection_stability.csv")
OUT = Path("selection_stability_scatter.png")

df = pd.read_csv(CSV)

required = {
    "architecture",
    "seed",
    "best_val_prauc",
    "epoch_selected",
    "test_prauc",
    "test_rocauc",
}

missing = required - set(df.columns)

if missing:
    raise RuntimeError(f"Missing columns: {sorted(missing)}")

if len(df) != 20:
    raise RuntimeError(f"Expected 20 rows, found {len(df)}")


fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    constrained_layout=True
)

for ax, arch, title in [
    (axes[0], "lstm", "Specialized LSTM"),
    (axes[1], "transformer", "Homogeneous Transformer"),
]:

    d = (
        df[df["architecture"] == arch]
        .sort_values("seed")
        .copy()
    )

    if len(d) != 10:
        raise RuntimeError(
            f"{arch}: expected 10 rows, found {len(d)}"
        )

    x = d["best_val_prauc"].to_numpy()
    y = d["test_prauc"].to_numpy()

    pear = pearsonr(x, y)
    spear = spearmanr(x, y)

    # Ordinary points
    ordinary = d[d["seed"] != 48]

    ax.scatter(
        ordinary["best_val_prauc"],
        ordinary["test_prauc"],
        s=55,
        alpha=0.85
    )

    # Seed 48 highlighted by marker shape only
    seed48 = d[d["seed"] == 48]

    ax.scatter(
        seed48["best_val_prauc"],
        seed48["test_prauc"],
        s=110,
        marker="X",
        linewidths=1.5
    )

    # Seed labels
    for _, r in d.iterrows():

        offset = (5, 5)

        if int(r["seed"]) == 48:
            offset = (7, -12)

        ax.annotate(
            str(int(r["seed"])),
            (
                r["best_val_prauc"],
                r["test_prauc"]
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title(title)
    ax.set_xlabel("Best validation PR-AUC")
    ax.set_ylabel("Test PR-AUC")

    ax.grid(
        True,
        alpha=0.25
    )

    text = (
        f"n = 10\n"
        f"Pearson r = {pear.statistic:.3f}\n"
        f"Spearman rho = {spear.statistic:.3f}"
    )

    ax.text(
        0.04,
        0.96,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={
            "boxstyle": "round",
            "alpha": 0.15
        }
    )


fig.suptitle(
    "Historical Checkpoint-Selection Stability: "
    "Validation PR-AUC vs Test PR-AUC",
    fontsize=13
)

fig.savefig(
    OUT,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)
    return h.hexdigest()


print("=" * 78)
print("E4 GATE 8 — STABILITY SCATTER")
print("=" * 78)

print("Output:", OUT)
print("SHA256:", sha256(OUT))
print("Rows:", len(df))

print("\nSeed 48:")
print(
    df[df["seed"] == 48][
        [
            "architecture",
            "best_val_prauc",
            "test_prauc",
            "epoch_selected",
        ]
    ].to_string(index=False)
)

print("\nPlot generation: PASS")
