"""Settings shared by every file: folders, classes, random seed."""
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = Path("/kaggle/input")

# Where the images are: Kaggle's input folder, or data/ on your computer
DATA_DIR = Path(os.environ.get("DATA_DIR", KAGGLE if KAGGLE.exists() else ROOT / "data"))
SPLITS_DIR = ROOT / "results" / "splits"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"
for folder in (SPLITS_DIR, FIGURES_DIR, MODELS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
LABEL = {name: i for i, name in enumerate(CLASSES)}

SEED = 42


def set_seed(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
