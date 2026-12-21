"""Inference for the respiratory sound classifier.

Uses exactly the same preprocessing as training (preprocess.py) and the
normalisation values (mu, sd) saved in best_config.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from preprocess import load_audio, cut_pieces, make_logmel
from model import build_model

# Always resolve files relative to this script, not the current folder
BASE_DIR = Path(__file__).resolve().parent

# 1) Read the config (model settings, class order, mu/sd, audio settings)
with open(BASE_DIR / "best_config.json") as f:
    cfg = json.load(f)

CLASSES = cfg["classes"]              # ["Normal", "Asthma", "COPD"]
SR = cfg.get("sr", 4000)
HOP_SEC = cfg.get("hop_sec", 2.5)     # distance between two 5-second pieces

# Input limits. Training recordings were 6 s or longer, so shorter files
# would be mostly zero padding (not similar to the training data).
MIN_SECONDS = 5.0
MAX_SECONDS = 60.0


# 2) Build the model and load the trained weights
def load_model():
    model = build_model(cfg)
    state = torch.load(BASE_DIR / "cnn_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def prepare_audio(path):
    """Load a file, check it, and return the waveform (cut to MAX_SECONDS)."""
    y = load_audio(path)                      # mono, resampled to 4000 Hz
    if len(y) < MIN_SECONDS * SR:
        raise ValueError(f"The recording is too short. Please upload at least {MIN_SECONDS:.0f} seconds.")
    if float(np.sqrt(np.mean(y ** 2))) < 1e-5:
        raise ValueError("The recording seems to be silent.")
    return y[: int(MAX_SECONDS * SR)]         # only the first minute is analysed


def predict_segments(model, path):
    """Return the class probabilities of every 5-second piece, shape (n_pieces, 3)."""
    y = prepare_audio(path)
    pieces = cut_pieces(y)                                    # 5 s pieces, 2.5 s step
    mels = np.stack([make_logmel(p) for p in pieces])         # one Log-Mel image per piece
    x = (mels.astype("float32") - cfg["mu"]) / cfg["sd"]      # same normalisation as training
    x = torch.tensor(x).unsqueeze(1)                          # add the channel dimension
    with torch.no_grad():
        return torch.softmax(model(x), dim=1).numpy()


def predict_file(model, path):
    """Return (label, mean probabilities over all pieces)."""
    seg_probs = predict_segments(model, path)
    mean_probs = seg_probs.mean(axis=0)
    return CLASSES[int(mean_probs.argmax())], mean_probs


def first_mel(path):
    """Log-Mel image of the first 5 seconds, for display."""
    y = prepare_audio(path)
    return make_logmel(cut_pieces(y)[0])


if __name__ == "__main__":
    # Usage: python inference.py recording1.wav recording2.wav
    if len(sys.argv) < 2:
        print("Usage: python inference.py <file.wav> [more files...]")
        sys.exit(1)
    m = load_model()
    for f in sys.argv[1:]:
        label, p = predict_file(m, f)
        print(f, "->", label, dict(zip(CLASSES, p.round(3))))