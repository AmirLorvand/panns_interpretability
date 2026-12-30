import sys 
from pathlib import Path
import torch
import librosa 

ROOT = Path(__file__).resolve().parent 

sys.path.insert(0, str(ROOT / "panns_source"))

from models import Cnn10

def load_model():

    model = Cnn10(
        sample_rate=32000,
        window_size=1024,
        hop_size=320,
        mel_bins=64,
        fmin=50,
        fmax=14000,
        classes_num=527
    )

    checkpoint = torch.load(
        ROOT / "checkpoints" / "Cnn10.pth",
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    return model

def load_audio(filepath):

    waveform, sr = librosa.load(
        filepath,
        sr=32000,
        mono=True
    )

    waveform = torch.tensor(waveform, dtype=torch.float32)

    return waveform.unsqueeze(0)
