import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from model_utils import ROOT

# load experimental results
targeted = pd.read_csv(
    ROOT / "data" / "targeted_ablation_results.csv"
)

random_results = pd.read_csv(
    ROOT / "data" / "random_ablation_results.csv"
)

categories = ["siren", "dog", "rain", "chainsaw"]

# create a directory for our figures
figures = ROOT / "figures"
figures.mkdir(exist_ok=True)

# prepare targeted ablation matrix
matrix = targeted.pivot_table(
    index="condition",
    columns="category",
    values="score_drop",
    aggfunc="mean"
)

matrix = matrix.loc[
    [f"ablate_{c}" for c in categories],
    categories
]

# create the heatmap
fig, ax = plt.subplots(figsize=(7, 6))

limit = np.abs(matrix.to_numpy()).max()

image = ax.imshow(
    matrix,
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit
)

ax.set_xticks(range(4))
ax.set_xticklabels(categories)

ax.set_yticks(range(4))
ax.set_yticklabels(categories)

ax.set_xlabel("Actual sound")
ax.set_ylabel("Ablated channel group")
ax.set_title("Sound-Selective Channel Ablation")

for i in range(4):

    for j in range(4):

        value = matrix.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.4f}",
            ha="center",
            va="center",
            color="white" if abs(value) > limit * 0.6
            else "black"
        )

fig.colorbar(image, ax=ax, label="Mean score drop")

fig.tight_layout()

fig.savefig(
    figures / "targeted_heatmap.png",
    dpi=300
)

plt.close(fig)

# calculate the mean drop for each random trial
random_means = random_results.groupby(
    ["trial", "category"]
)["score_drop"].mean().unstack()

# visualise targeted versus random ablation
fig, ax = plt.subplots(figsize=(8, 5))

rng = np.random.default_rng(42)

for i, category in enumerate(categories):

    values = random_means[category].to_numpy()

    jitter = rng.uniform(-0.12, 0.12, len(values))

    ax.scatter(
        i + jitter,
        values,
        color="grey",
        alpha=0.6,
        label="Random ablation" if i == 0 else None
    )

    ax.scatter(
        i,
        matrix.loc[f"ablate_{category}", category],
        color="darkorange",
        marker="D",
        s=80,
        label="Targeted ablation" if i == 0 else None
    )

ax.axhline(0, color="black", linestyle="--", linewidth=0.8)

ax.set_xticks(range(4))
ax.set_xticklabels(categories)

ax.set_ylabel("Mean classification score drop")
ax.set_title("Targeted vs Random Channel Ablation")
ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "random_comparison.png",
    dpi=300
)

plt.close(fig)

print("Both figures saved successfully.")