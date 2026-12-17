"""Film one episode: the window on the photo, what the classifier sees, and its answer.

Run:  python src/gif.py
"""
import io

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import CLASSES, FIGURES_DIR
from data import load_split
from env import CropEnv
from windows import ACTIONS, INDEX, crop


def record(env, policy, image, q_values=None):
    """Play one image and remember every step."""
    obs, info = env.reset(options={"image": image})
    frames, action, total, done = [], "start", 0.0, False
    while True:
        frames.append(dict(window=info["window"], action=action, total=total,
                           probs=env.probs[image, INDEX[info["window"]]],
                           q=None if q_values is None else q_values(obs)))
        if done:
            return frames
        a = policy(obs)
        obs, reward, done, _, info = env.step(a)
        action, total = ACTIONS[a], total + reward


def make_gif(photo, true_class, frames, name, seconds=1.2):
    columns = 3 if frames[0]["q"] is None else 4
    w, h = photo.size
    pictures = []
    for n, f in enumerate(frames):
        fig, ax = plt.subplots(1, columns, figsize=(4 * columns, 4))
        size, x, y = f["window"]
        ax[0].imshow(photo)
        ax[0].add_patch(plt.Rectangle((x * w / 10, y * h / 10), size * w / 10 - 1, size * h / 10 - 1,
                                      fill=False, edgecolor="red", linewidth=4))
        ax[0].set_title(f"step {n}: {f['action']}")
        ax[1].imshow(crop(photo, f["window"]).resize((224, 224)))
        ax[1].set_title("what the classifier sees")
        ax[2].barh(CLASSES, f["probs"], color=["green" if c == true_class else "silver" for c in CLASSES])
        ax[2].set(xlim=(0, 1), title=f"answer: {CLASSES[f['probs'].argmax()]} (true: {true_class})")
        ax[2].invert_yaxis()
        if columns == 4:
            ax[3].barh(ACTIONS, f["q"], color=["tab:blue" if i == np.nanargmax(f["q"]) else "silver" for i in range(6)])
            ax[3].set_title("Q-value of each action")
            ax[3].invert_yaxis()
        ax[0].axis("off")
        ax[1].axis("off")
        fig.suptitle(f"total reward: {f['total']:+.2f}")
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=80)
        plt.close(fig)
        pictures.append(Image.open(buffer).convert("RGB"))
    times = [int(1000 * seconds)] * (len(pictures) - 1) + [3000]      # stay longer on the last picture
    pictures[0].save(FIGURES_DIR / name, save_all=True, append_images=pictures[1:], duration=times, loop=0)
    print("GIF saved:", name, f"({len(pictures)} pictures)")


if __name__ == "__main__":
    env, df = CropEnv("val"), load_split("val")
    wrong = np.flatnonzero(env.probs[:, 0].argmax(1) != env.labels)   # photos misclassified in full
    rng = np.random.default_rng(0)
    frames = []
    while len({f["window"] for f in frames}) < 5:                     # an episode where the window really moves
        image = int(rng.choice(wrong))
        frames = record(env, lambda obs: int(rng.integers(len(ACTIONS))), image)
    for f in frames:
        print(f"  {f['action']:7s} {f['window']}  answer: {CLASSES[f['probs'].argmax()]}")
    make_gif(Image.open(df["path"][image]).convert("RGB"), df["class"][image], frames, "4_random_agent.gif")
