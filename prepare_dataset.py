from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd 

# define paths
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIO = DATA / "audio"

# read the dataset metadata
metadata = pd.read_csv(DATA / "esc50.csv")

# selected categories
categories = ["siren", "dog", "rain", "chainsaw"]

selected = metadata[metadata["category"].isin(categories)].copy()

# assign recordings to experimental sets
selected["split"] = selected["fold"].map({
    1: "discovery",
    2: "discovery",
    3: "discovery",
    4: "evaluation",
    5: "evaluation",
})

# download selected audio files
base_url = (
    "https://raw.githubusercontent.com/"
    "karolpiczak/ESC-50/master/audio/"
)

for i, filename in enumerate(selected["filename"], start=1):

    destination = AUDIO / filename

    if not destination.exists():
        urlretrieve(base_url + filename, destination)

    print(f"{i}/{len(selected)}: {filename}")

# save the selected dataset metadata
selected.to_csv(DATA / "selected_metadata.csv", index= False)

# distribution of recordings
print(pd.crosstab(
    selected["category"],
    selected["split"]
))