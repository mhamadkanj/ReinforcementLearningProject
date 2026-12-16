"""Step 1: find the images, remove duplicates, create the splits.

Run:  python src/data.py
"""
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLASSES, DATA_DIR, LABEL, SEED, SPLITS_DIR


def find_root(split):
    """Return the folder that directly contains the 6 class folders."""
    for p in DATA_DIR.rglob("buildings"):
        if p.is_dir() and split in p.parts:
            return p.parent
    raise FileNotFoundError(f"'{split}' not found in {DATA_DIR}. See README.md, section 'Dataset'.")


def make_table(root):
    """One row per image: path, class name, label, and a fingerprint (md5)."""
    rows = []
    for name in CLASSES:
        for p in sorted((root / name).glob("*.jpg")):
            rows.append((str(p), name, LABEL[name], hashlib.md5(p.read_bytes()).hexdigest()))
    return pd.DataFrame(rows, columns=["path", "class", "label", "md5"])


def create_splits():
    """60% classifier, 25% agent, 15% validation. The test set stays separate."""
    full, test_df = make_table(find_root("seg_train")), make_table(find_root("seg_test"))
    n_before = len(full)
    full = full.drop_duplicates("md5")              # same image twice in train
    full = full[~full["md5"].isin(test_df["md5"])]  # image also present in test
    print("Duplicates removed:", n_before - len(full))

    clf_df, rest = train_test_split(full, train_size=0.60, stratify=full["label"], random_state=SEED)
    agent_df, val_df = train_test_split(rest, train_size=0.625, stratify=rest["label"], random_state=SEED)
    splits = {"classifier": clf_df, "agent": agent_df, "val": val_df, "test": test_df}

    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(splits[a]["md5"]) & set(splits[b]["md5"]), f"{a} and {b} share images"
    for name in names:
        splits[name] = splits[name].reset_index(drop=True)
        splits[name].to_csv(SPLITS_DIR / f"{name}.csv", index=False)
    return splits


def load_split(name):
    """name: 'classifier', 'agent', 'val' or 'test'."""
    return pd.read_csv(SPLITS_DIR / f"{name}.csv")


if __name__ == "__main__":
    from viz import plot_class_balance, plot_samples

    splits = create_splits()
    counts = pd.DataFrame({k: d["class"].value_counts() for k, d in splits.items()}).loc[CLASSES]
    plot_samples(splits["classifier"])
    plot_class_balance(counts)
    counts.loc["TOTAL"] = counts.sum()
    print(counts)
    print("OK: no shared images, splits saved in results/splits")
