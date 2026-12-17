"""Step 7: compare several versions of the agent, with 2 random seeds each.

Run:  python src/experiments.py        (if you stop it, run it again: it continues)
"""
import json
import subprocess
import sys

import numpy as np

from config import MODELS_DIR

VERSIONS = {
    "base": [],
    "classic_dqn": ["--classic"],
    "dropout": ["--dropout", "0.5", "--weight-decay", "0.01"],
    "small_dropout": ["--hidden", "32", "--dropout", "0.5", "--weight-decay", "0.01"],
    "stop_B": ["--stop", "B"],
    "stop_C": ["--stop", "C"],
}
SEEDS = [0, 1]
CHECKS = 15                                                      # number of checks in one training


def load(name):
    path = MODELS_DIR / f"{name}_history.json"
    history = json.loads(path.read_text()) if path.exists() else []
    return history if len(history) == CHECKS else None           # None = not finished


if __name__ == "__main__":
    for version, options in VERSIONS.items():
        for seed in SEEDS:
            name = f"{version}_{seed}"
            if load(name) is None:
                print(f"\n===== {name} =====", flush=True)
                subprocess.run([sys.executable, "src/train.py", "--name", name, "--seed", str(seed),
                                *options, *sys.argv[1:]], check=True)

    # The mean of the last 5 checks is fairer than the best check, which can be lucky
    print(f"\n{'version':15s} {'agent photos':>13s} {'validation':>11s} {'fixed':>6s} {'broken':>7s} {'steps':>6s}")
    for version in VERSIONS:
        last = [h for seed in SEEDS for h in load(f"{version}_{seed}")[-5:]]
        mean = {k: np.mean([h[k] for h in last]) for k in ("train_acc", "val_acc", "fixed", "broken", "val_steps")}
        print(f"{version:15s} {mean['train_acc']:13.2%} {mean['val_acc']:11.2%} {mean['fixed']:6.1f} "
              f"{mean['broken']:7.1f} {mean['val_steps']:6.1f}")
