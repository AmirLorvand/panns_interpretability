import torch
import pandas as pd 

from model_utils import ROOT, load_model, load_audio

model = load_model()

metadata = pd.read_csv(
    ROOT / "data" / "selected_metadata.csv"
)

# Use only discovery recordings for now
metadata = metadata[
    metadata["split"] == "discovery"
]

# 3. Load AudioSet label indices
labels = pd.read_csv(
    ROOT / "data" / "audioset_labels.csv"
)

label_to_index = labels.set_index(
    "display_name"
)["index"].to_dict()

# 4. Define our target sounds
targets = {
    "siren": "Siren",
    "dog": "Bark",
    "rain": "Rain",
    "chainsaw": "Chainsaw"
}

# 5. Process the recordings
results = []

with torch.no_grad():

    for row in metadata.itertuples():

        filepath = ROOT / "data" / "audio" / row.filename

        waveform = load_audio(filepath)

        output = model(waveform)

        probabilities = output["clipwise_output"][0]

        scores = {
            category: probabilities[
                label_to_index[label]
            ].item()
            for category, label in targets.items()
        }

        results.append({
            "filename": row.filename,
            "category": row.category,
            **scores
        })

        print(row.filename, scores)

# 6. Save the results
results = pd.DataFrame(results)

results.to_csv(
    ROOT / "data" / "baseline_discovery.csv",
    index=False
)

# 7. Calculate average prediction scores
summary = results.groupby("category")[
    list(targets.keys())
].mean()

print("\nMean classification scores:")
print(summary.round(3))

results["predicted"] = results[
    list(targets.keys())
].idxmax(axis=1)

results["correct"] = (
    results["predicted"] == results["category"]
)

accuracy = results.groupby("category")["correct"].mean()

print("\nAccuracy among our four classes:")
print(accuracy)