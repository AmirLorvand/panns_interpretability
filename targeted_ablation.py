import torch 
import pandas as pd 

from model_utils import ROOT, load_model, load_audio 

# load the model and evaluation dataset
model = load_model()

metadata = pd.read_csv(
    ROOT / "data" / "selected_metadata.csv"
)

evaluation = metadata[
    metadata["split"] == "evaluation"
]

# load previously identified channel rankings
rankings = pd.read_csv(
    ROOT / "data" / "channel_rankings.csv"
)

categories = ["siren", "dog", "rain", "chainsaw"]

# map sound categories to PANNs output indicies
labels = pd.read_csv(
    ROOT / "data" / "audioset_labels.csv"
)

label_to_index = labels.set_index(
    "display_name"
)["index"].to_dict()

targets = {
    "siren": "Siren",
    "dog": "Bark",
    "rain": "Rain",
    "chainsaw": "Chainsaw"
}

indices = {
    category: label_to_index[label]
    for category, label in targets.items()
}

# load evaluation recordings into memory
clips = []

for row in evaluation.itertuples():

    waveform = load_audio(
        ROOT / "data" / "audio" / row.filename
    )

    clips.append(
        (row.filename, row.category, waveform)
    )

# define the experimental function
def run_condition(condition, channels=None):

    handle = None
    records = []

    if channels is not None:

        def ablation_hook(module, inputs, output):

            modified = output.clone()
            modified[:, channels, :, :] = 0

            return modified

        handle = model.conv_block4.register_forward_hook(
            ablation_hook
        )

    try:

        with torch.no_grad():

            for filename, category, waveform in clips:

                output = model(waveform)

                scores = output["clipwise_output"][0]

                true_class_score = scores[
                    indices[category]
                ].item()

                records.append({
                    "filename": filename,
                    "category": category,
                    "condition": condition,
                    "score": true_class_score
                })

    finally:

        if handle is not None:
            handle.remove()

    return records

if __name__ == "__main__":
    
    # run baseline
    results = run_condition("baseline")

    print("Baseline completed")

    # run targeted ablation for each sound
    for category in categories:

        channels = rankings[
            (rankings["category"] == category) &
            (rankings["rank"] <= 10)
        ]["channel"].tolist()

        results.extend(
            run_condition(
                f"ablate_{category}",
                channels
            )
        )

        print(f"{category} ablation completed")

    # compare against the original baseline
    results = pd.DataFrame(results)

    baseline = results[
        results["condition"] == "baseline"
    ].set_index("filename")["score"]

    results["baseline_score"] = (
        results["filename"].map(baseline)
    )

    results["score_drop"] = (
        results["baseline_score"] - results["score"]
    )

    # save all results
    results.to_csv(
        ROOT / "data" / "targeted_ablation_results.csv",
        index=False
    )

    # display mean score drops
    summary = results.pivot_table(
        index="condition",
        columns="category",
        values="score_drop",
        aggfunc="mean"
    )

    print("\nMean score drops:")
    print(summary.round(4))

