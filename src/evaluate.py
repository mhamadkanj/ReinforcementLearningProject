"""Step 8: final results of the chosen agent.

Practice on validation:   python src/evaluate.py --name dropout_0
Final test, ONCE:         python src/evaluate.py --name dropout_0 --split test
"""
import argparse
import json
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

import dqn
from config import CLASSES, MODELS_DIR, ROOT
from data import load_split
from env import CropEnv
from gif import make_gif, record
from viz import save
from windows import INDEX


def load_agent(name):
    weights = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu")
    agent = dqn.DQNAgent(hidden=weights["layers.1.weight"].shape[0])     # same size as in training
    agent.q.load_state_dict(weights)
    return agent


def final_windows(env, agent):
    """The window chosen by the agent for every photo, and its number of steps."""
    windows, steps = [], []
    for i in range(len(env.labels)):
        obs, info = env.reset(options={"image": i})
        done = False
        while not done:
            obs, _, done, _, info = env.step(agent.act(obs, env.valid()))
        windows.append(INDEX[info["window"]])
        steps.append(env.steps)
    return np.array(windows), np.array(steps)


class RandomAgent:
    """Plays a random action at each step, like the random agent of env.py (step 4)."""
    def __init__(self, rng):
        self.rng = rng

    def act(self, obs, valid):
        return int(self.rng.integers(len(valid)))


def chance(fixed, broken):
    """Exact McNemar test: the probability of a difference this big by luck alone."""
    n, k = fixed + broken, min(fixed, broken)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="for example dropout_0")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    settings_file = MODELS_DIR / f"{args.name}_settings.json"
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    env, agent = CropEnv(args.split, max_steps=settings.get("max_steps", 10)), load_agent(args.name)
    labels, n = env.labels, len(env.labels)
    images, predictions = np.arange(n), env.probs.argmax(2)
    chosen, steps = final_windows(env, agent)
    random_windows, random_steps = final_windows(env, RandomAgent(np.random.default_rng(0)))   # as in env.py
    rng = np.random.default_rng(0)
    answers = {
        "Random window": predictions[images, rng.integers(35, size=n)],
        "Centre 80%": predictions[:, INDEX[(8, 1, 1)]],
        "Most confident window": predictions[images, env.probs.max(2).argmax(1)],
        "Full image": predictions[:, 0],
        "Random agent": predictions[images, random_windows],
        "DQN agent": predictions[images, chosen],
    }

    print(f"{args.split}: {n} photos\n{'method':22s} {'accuracy':>9s} {'precision':>10s} {'recall':>7s} {'F1':>7s}")
    results = {}
    for method, answer in answers.items():
        p, r, f, _ = precision_recall_fscore_support(labels, answer, average="macro", zero_division=0)
        results[method] = dict(accuracy=float((answer == labels).mean()), precision=p, recall=r, f1=f)
        print(f"{method:22s} {results[method]['accuracy']:9.2%} {p:10.3f} {r:7.3f} {f:7.3f}")
    oracle = float((predictions == labels[:, None]).any(1).mean())
    print(f"{'Perfect choice (oracle)':22s} {oracle:8.2%}")

    full_ok, dqn_ok = answers["Full image"] == labels, answers["DQN agent"] == labels
    fixed, broken = int((dqn_ok & ~full_ok).sum()), int((~dqn_ok & full_ok).sum())
    p_value = chance(fixed, broken)
    print(f"\nDQN compared with the full image: {fixed} mistakes corrected, {broken} correct photos broken")
    print(f"Probability of such a difference by luck: {p_value:.1%}",
          "-> not a proven difference" if p_value >= 0.05 else
          "-> DQN is really better" if fixed > broken else "-> DQN is really worse")
    print(f"Mean number of steps: DQN {steps.mean():.1f}, random agent {random_steps.mean():.1f} | "
          f"photos kept in full by DQN: {(chosen == 0).mean():.1%}")
    history = json.loads((MODELS_DIR / f"{args.name}_history.json").read_text())
    seconds = history[-1].get("seconds")
    training_time = None if seconds is None else seconds / 60
    print("Training time:", "not saved (trained before this version)" if training_time is None
          else f"{training_time:.1f} min", "\n")
    print(classification_report(labels, answers["DQN agent"], target_names=CLASSES, digits=3, zero_division=0))

    results["summary"] = dict(oracle=oracle, fixed=fixed, broken=broken, p_value=p_value, steps=float(steps.mean()),
                              random_agent_steps=float(random_steps.mean()), training_minutes=training_time)
    out = ROOT / "results" / f"8_{args.split}_{args.name}.json"
    out.write_text(json.dumps(results, indent=2))

    # Figure: the confusion matrices of the full image and of the DQN agent
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, method in zip(axes, ["Full image", "DQN agent"]):
        cm = confusion_matrix(labels, answers[method], labels=range(6))
        ax.imshow(cm, cmap="Blues")
        for a in range(6):
            for b in range(6):
                ax.text(b, a, cm[a, b], ha="center", va="center", color="white" if cm[a, b] > cm.max() / 2 else "black")
        ax.set_xticks(range(6), CLASSES, rotation=30, ha="right")
        ax.set_yticks(range(6), CLASSES)
        ax.set(title=f"{method}: {results[method]['accuracy']:.2%}", xlabel="predicted class", ylabel="true class")
    save(fig, f"8_{args.split}_confusion.png")

    # GIF: up to 3 mistakes that the agent corrected, and 1 correct photo that it broke
    df = load_split(args.split)
    groups = {"corrected": np.flatnonzero(dqn_ok & ~full_ok)[:3], "broken": np.flatnonzero(~dqn_ok & full_ok)[:1]}
    for kind, group in groups.items():
        for k, i in enumerate(group, 1):
            def q_values(obs):
                return np.where(env.valid(), agent.q_values(obs), np.nan)     # no bar for a useless action
            frames = record(env, lambda obs: agent.act(obs, env.valid()), int(i), q_values)
            photo = Image.open(df["path"][i]).convert("RGB")
            make_gif(photo, df["class"][i], frames, f"8_{args.split}_{kind}_{k}.gif")
