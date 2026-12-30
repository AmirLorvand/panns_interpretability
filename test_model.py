import sys
from pathlib import Path
import torch

# import the original model architecture
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "panns_source"))

from models import Cnn10

# initialise the model
model = Cnn10(
    sample_rate=32000,
    window_size=1024,
    hop_size=320,
    mel_bins=64,
    fmin=50,
    fmax=14000,
    classes_num=527
)

# load pretrained model
checkpoint = torch.load(
    ROOT / "checkpoints" / "Cnn10.pth",
    map_location="cpu",
    weights_only=False
)

result = model.load_state_dict(checkpoint["model"])
print(result)

# set the model to evaulation mode
model.eval()

# create a 5 second silent audio recording
waveform = torch.zeros(1, 32000 * 5)

# forward pass
with torch.no_grad():
    output = model(waveform)

# output 
print("Input shape: ", waveform.shape)
print("Prediction shape: ", output['clipwise_output'].shape)
print("Embedding shape: ", output["embedding"].shape)


