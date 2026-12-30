# Sound-Selective Channel Ablation in PANNs

An exploratory mechanistic interpretability study investigating how individual groups of convolutional channels contribute to sound recognition in a pretrained audio neural network.

## Overview

This project investigates whether different everyday sounds are represented by selective groups of channels within PANNs (Pretrained Audio Neural Networks), and whether these channels make a causal contribution to sound recognition.

The project uses activation analysis to identify sound-selective channels, followed by targeted and random channel ablation experiments to evaluate their functional importance.

### Research Question

How selectively do individual convolutional channels contribute to the recognition of different everyday sounds?

## Model and Dataset

- **Model:** Pretrained PANNs Cnn10
- **Dataset:** ESC-50
- **Sound categories:** Siren, dog barking, rain and chainsaw
- **Total recordings:** 160
- **Discovery set:** 96 recordings (folds 1–3)
- **Evaluation set:** 64 recordings (folds 4–5)
- **Investigated layer:** Convolutional block 4 (512 output channels)

The model remains frozen throughout the experiments. No training or fine-tuning is performed.

## Methodology

### 1. Baseline Evaluation

The original model is evaluated on the discovery set to establish its ability to distinguish the four selected sound categories.

### 2. Activation Extraction

PyTorch forward hooks are used to extract internal activations from the fourth convolutional block. Each channel's activation map is averaged across its time and frequency dimensions, producing 512 activation values per recording.

### 3. Channel Selectivity

For each sound category, channels are ranked using a standardised selectivity score, calculated as the difference between their mean activation for the target sound and their mean activation for the other sounds, divided by their standard deviation across the discovery set.

The ten highest-ranked channels are selected for each sound.

### 4. Targeted Ablation

The selected channels' activations are temporarily set to zero during inference on the held-out evaluation set.

Each intervention is tested across all four sound categories to investigate both causal contribution and sound specificity.

### 5. Random Ablation

As a control, ten randomly selected channels from the same convolutional block are ablated. This experiment is repeated 20 times using a fixed random seed for reproducibility.

## Results

The original model achieved 100% restricted four-class accuracy on the discovery set. This does not represent classification accuracy across all 527 AudioSet categories.

### Targeted vs Random Ablation

| Sound | Targeted score drop | Random mean | Random SD | Random maximum |
|---|---:|---:|---:|---:|
| Siren | 0.1662 | 0.0007 | 0.0067 | 0.0174 |
| Dog barking | 0.1364 | 0.0074 | 0.0101 | 0.0328 |
| Rain | 0.0895 | -0.0017 | 0.0173 | 0.0553 |
| Chainsaw | 0.1168 | 0.0024 | 0.0109 | 0.0307 |

The reported values represent absolute changes in mean classification scores, not changes in classification accuracy.

For all four categories, targeted ablation produced a larger mean score drop than every random ablation trial.

### Sound Specificity

![Targeted ablation heatmap](figures/targeted_heatmap.png)

Disabling sound-selective channels primarily affected recognition of their associated sounds, while the effects on other sounds remained relatively small.

### Comparison with Random Ablation

![Targeted versus random ablation](figures/random_comparison.png)

These findings provide preliminary causal evidence that certain groups of convolutional channels contribute selectively to the recognition of particular sounds.

## Reproducing the Experiments

### 1. Environment Setup

The experiments were conducted using Python 3.12 and PyTorch on an Apple Silicon Mac.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the Model and Dataset Resources

```bash
mkdir -p panns_source checkpoints data/audio
```

Download the original PANNs implementation:

```bash
curl -fL "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/pytorch/models.py" -o panns_source/models.py

curl -fL "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/pytorch/pytorch_utils.py" -o panns_source/pytorch_utils.py
```

Download the pretrained Cnn10 checkpoint:

```bash
curl -fL "https://zenodo.org/records/3987831/files/Cnn10_mAP%3D0.380.pth?download=1" -o checkpoints/Cnn10.pth
```

The official checkpoint has the following MD5 checksum:

```text
bfb1f1f9968938fa8ef4012b8471f5f6
```

The implementation uses legacy checkpoint deserialisation for compatibility. Only load the verified checkpoint obtained from the official source.

Download the dataset metadata and AudioSet class labels:

```bash
curl -fL "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv" -o data/esc50.csv

curl -fL "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv" -o data/audioset_labels.csv
```

### 3. Run the Experiments

Execute the scripts in the following order:

```bash
python test_model.py
python prepare_dataset.py
python baseline.py
python extract_activations.py
python rank_channels.py
python targeted_ablation.py
python random_ablation.py
python visualise_results.py
```

## Limitations

- The study investigates only four sound categories and one convolutional block.
- Averaging activations across time and frequency may obscure localised acoustic representations.
- The ablation experiments establish the contribution of channel groups rather than individual channels.
- Random ablation controls for the number of disabled channels and their layer, but not their activation magnitudes.
- PANNs is an audio classification model rather than a generative audio model.

This project is intended as an exploratory pilot study rather than a comprehensive investigation of audio representations.

## References and Acknowledgements

- Kong et al. (2020). *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition.* IEEE/ACM Transactions on Audio, Speech, and Language Processing.
- Piczak (2015). *ESC: Dataset for Environmental Sound Classification.* Proceedings of the ACM International Conference on Multimedia.

Original resources:

- [PANNs implementation](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [PANNs pretrained checkpoints](https://zenodo.org/records/3987831)
- [ESC-50 dataset](https://github.com/karolpiczak/ESC-50)
- [AudioSet](https://research.google.com/audioset/)

The pretrained model weights, original model implementation and audio recordings are not redistributed in this repository.
