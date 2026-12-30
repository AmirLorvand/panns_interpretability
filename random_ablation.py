import numpy as np 
import pandas as pd 

from model_utils import ROOT 
from targeted_ablation import run_condition, categories 

# configure the random experiment 
rng = np.random.default_rng(42)

num_trials = 20
num_channels = 10
total_channels = 512

results = []

# repeat random ablation 
for trial in range(num_trials):

    channels = rng.choice(
        total_channels,
        size=num_channels,
        replace=False
    ).tolist()

    trial_results = run_condition(
        f"random_{trial + 1}",
        channels
    )

    for record in trial_results:

        record["trial"] = trial + 1
        record["channels"] = str(channels)

    results.extend(trial_results)

    print(f"Trial {trial + 1}/{num_trials} completed")

# load the previous targeted ablation results
targeted = pd.read_csv(
    ROOT / "data" / "targeted_ablation_results.csv"
)

baseline = targeted[
    targeted["condition"] == "baseline"
].set_index("filename")["score"]

# caculate random ablation score drops
results = pd.DataFrame(results)

results["baseline_score"] = (
    results["filename"].map(baseline)
)

results["score_drop"] = (
    results["baseline_score"] - results["score"]
)

# save individual results
results.to_csv(
    ROOT / "data" / "random_ablation_results.csv",
    index=False
)

# calculate average drops for each trial
random_summary = results.groupby(
    ["trial", "category"]
)["score_drop"].mean().unstack()

# compare targeted and random ablation
comparison = []

for category in categories:

    targeted_drop = targeted[
        (targeted["condition"] == f"ablate_{category}") &
        (targeted["category"] == category)
    ]["score_drop"].mean()

    random_drops = random_summary[category]

    comparison.append({
        "category": category,
        "targeted_drop": targeted_drop,
        "random_mean": random_drops.mean(),
        "random_std": random_drops.std(),
        "random_max": random_drops.max()
    })

comparison = pd.DataFrame(comparison)

comparison.to_csv(
    ROOT / "data" / "ablation_comparison.csv",
    index=False
)

print("\nTargeted vs random ablation:")
print(comparison.round(4).to_string(index=False))