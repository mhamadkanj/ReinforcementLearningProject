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
    # The other settings of the roadmap (step 7), one at a time
    "lr_1e-4": ["--lr", "1e-4"],                                 # learning rate (base: 3e-4)
    "lr_1e-3": ["--lr", "1e-3"],
    "gamma_0.95": ["--gamma", "0.95"],                           # gamma (base: 0.99)
    "max_steps_5": ["--max-steps", "5"],                         # stop rule A (base: 10 steps)
    "max_steps_20": ["--max-steps", "20"],
    "step_cost_0.01": ["--step-cost", "0.01"],                   # reward: cost of a move (base: 0.03)
    "step_cost_0.06": ["--step-cost", "0.06"],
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
    print(f"\n{'version':15s} {'agent photos':>13s} {'validation':>11s} {'fixed':>6s} {'broken':>7s} {'steps':>6s}"
          f" {'minutes':>8s}   best seed")
    for version in VERSIONS:
        histories = {seed: load(f"{version}_{seed}") for seed in SEEDS}
        last = [h for history in histories.values() for h in history[-5:]]
        mean = {k: np.mean([h[k] for h in last]) for k in ("train_acc", "val_acc", "fixed", "broken", "val_steps")}
        minutes = np.mean([history[-1].get("seconds", np.nan) for history in histories.values()]) / 60
        best = max(SEEDS, key=lambda seed: max(h["val_acc"] for h in histories[seed]))     # best check of each seed
        best_acc = max(h["val_acc"] for h in histories[best])
        print(f"{version:15s} {mean['train_acc']:13.2%} {mean['val_acc']:11.2%} {mean['fixed']:6.1f} "
              f"{mean['broken']:7.1f} {mean['val_steps']:6.1f} {minutes:8.1f}   {version}_{best} ({best_acc:.2%})")
