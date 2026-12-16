"""Step 3: classify the 35 windows of every image once, and save the results.

Run:  python src/cache.py val        (then: python src/cache.py agent)
"""
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from classifier import FULL, load_classifier
from config import ROOT, get_device
from data import load_split
from windows import WINDOWS, crop

CACHE_DIR = ROOT / "data" / "cache"
CHUNK = 100                                              # save after every 100 images


class WindowDataset(Dataset):
    """One item = the 35 crops of one image."""
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return torch.stack([FULL(crop(image, w)) for w in WINDOWS])


@torch.no_grad()
def classify_windows(model, paths, device):
    """Return the probabilities (images, 35, 6) and the features (images, 35, 512)."""
    body = torch.nn.Sequential(*list(model.children())[:-1])   # ResNet-18 without its last layer
    probs, features = [], []
    for x in DataLoader(WindowDataset(paths), batch_size=2, num_workers=2):
        f = body(x.flatten(0, 1).to(device)).flatten(1)        # 512 numbers per window
        p = model.fc(f).softmax(dim=1)                         # 6 probabilities per window
        features.append(f.cpu().view(len(x), len(WINDOWS), -1))
        probs.append(p.cpu().view(len(x), len(WINDOWS), -1))
    return torch.cat(probs).numpy(), torch.cat(features).numpy().astype(np.float16)


def build_cache(split):
    device = get_device()
    model, paths = load_classifier(device), load_split(split)["path"].tolist()
    folder = CACHE_DIR / split
    folder.mkdir(parents=True, exist_ok=True)

    starts = range(0, len(paths), CHUNK)
    todo = [s for s in starts if not (folder / f"{s:05d}.npz").exists()]
    print(f"{split}: {len(paths)} images x {len(WINDOWS)} windows | parts to do: {len(todo)} of {len(starts)}")

    t0 = time.time()
    for n, s in enumerate(todo, 1):
        probs, features = classify_windows(model, paths[s:s + CHUNK], device)
        temporary = folder / "unfinished.npz"
        np.savez(temporary, probs=probs, features=features)
        temporary.replace(folder / f"{s:05d}.npz")             # only complete parts get this name
        left = (time.time() - t0) / n * (len(todo) - n) / 60
        print(f"  part {n}/{len(todo)} saved | about {left:.0f} min left", flush=True)


def load_cache(split):
    """Return probabilities, features and labels for every image and window."""
    labels = load_split(split)["label"].to_numpy()
    files = sorted((CACHE_DIR / split).glob("[0-9]*.npz"))
    parts = [np.load(f) for f in files]
    probs = np.concatenate([p["probs"] for p in parts])
    features = np.concatenate([p["features"] for p in parts])
    assert len(probs) == len(labels), f"{split} is not finished: run python src/cache.py {split}"
    return probs, features, labels


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    build_cache(split)
    probs, features, labels = load_cache(split)
    correct = (probs[:, 0].argmax(1) == labels).sum()          # window 0 = the whole image
    print("Saved:", probs.shape, features.shape)
    print(f"Check, full images: {correct}/{len(labels)} correct = {correct / len(labels):.2%}")