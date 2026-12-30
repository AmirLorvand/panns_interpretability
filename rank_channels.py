import pandas as pd 
import numpy as np 

from model_utils import ROOT 

# load extracted activations
data = pd.read_csv(
    ROOT / "data" / "discovery_activations.csv"
)

# identify all channel columns
channels = [
    col for col in data.columns
    if col.startswith("channel_")
]

categories = ["siren", "dog", "rain", "chainsaw"]

# calculate the SD of each channel
std = data[channels].std(ddof=0)
std = std.replace(0, np.nan)

all_rankings = []

# calculate selectivity for each sound
for category in categories:

    target = data[data["category"] == category]
    others = data[data["category"] != category]

    target_mean = target[channels].mean()
    other_mean = others[channels].mean()

    selectivity = (target_mean - other_mean) / std

    # create the ranking
    ranking = pd.DataFrame({
        "target_mean": target_mean,
        "other_mean": other_mean,
        "selectivity": selectivity
    })

    ranking = ranking.dropna()

    ranking = ranking.sort_values(
        "selectivity",
        ascending=False
    )

    ranking.index.name = "channel"
    ranking = ranking.reset_index()

    ranking["channel"] = (
        ranking["channel"]
        .str.replace("channel_", "", regex=False)
        .astype(int)
    )

    ranking["category"] = category
    ranking["rank"] = range(1, len(ranking) + 1)

    all_rankings.append(ranking)

    # display the top 10 channels
    print(f"\nTop 10 channels for {category}:")

    print(ranking.head(10).round(4).to_string(index=False))

# save the complete rankings
all_rankings = pd.concat(
    all_rankings,
    ignore_index=True
)

all_rankings.to_csv(
    ROOT / "data" / "channel_rankings.csv",
    index=False
)