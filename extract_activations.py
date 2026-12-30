import torch
import pandas as pd 

from model_utils import ROOT, load_model, load_audio 

# load the model 
model = load_model()

# load discovery recordings
metadata = pd.read_csv(
    ROOT / "data" / "selected_metadata.csv"
)

metadata = metadata[metadata["split"] == "discovery"]

# define the forward hook
captured = {}

def capture_activations(module, inputs, output):
    captured["activations"] = output.detach().cpu()

# attach the hook to block 4
handle = model.conv_block4.register_forward_hook(
    capture_activations
)

# extract activations
results = []

with torch.no_grad():

    for i, row in enumerate(metadata.itertuples()):

        waveform = load_audio(
            ROOT / "data" / "audio" / row.filename
        )

        model(waveform)

        activations = captured["activations"]

        channel_means = activations.mean(
            dim=(2, 3)
        ).squeeze(0)

        if i == 0: 
            print("Activation tensor:", activations.shape)
            print("Channel means:", channel_means.shape)

        record = {
            "filename": row.filename,
            "category": row.category
        }

        for c, value in enumerate(channel_means):
            record[f"channel_{c}"] = value.item()

        results.append(record)

# remove the hook
handle.remove()

# save extracted activations
results = pd.DataFrame(results)

results.to_csv(
    ROOT / "data" / "discovery_activations.csv",
    index=False
)

print("Final dataset shape:", results.shape)
print(results.iloc[:5, :7])