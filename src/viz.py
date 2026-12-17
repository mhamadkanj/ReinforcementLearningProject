"""All the figures of the project. They are saved in results/figures."""
import matplotlib.pyplot as plt
from PIL import Image

from config import CLASSES, FIGURES_DIR, SEED


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=120)
    plt.close(fig)
    print("Figure saved:", name)


# ---------- Step 1 ----------
def plot_samples(df, n=4):
    fig, axes = plt.subplots(n, len(CLASSES), figsize=(14, 10))
    for c, name in enumerate(CLASSES):
        sample = df[df["label"] == c].sample(n, random_state=SEED)
        for r, path in enumerate(sample["path"]):
            axes[r, c].imshow(Image.open(path).convert("RGB"))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(name)
    save(fig, "1_samples.png")


def plot_class_balance(counts):
    fig, ax = plt.subplots(figsize=(10, 4))
    counts.plot.bar(ax=ax, rot=0, title="Images per class in each split")
    ax.set_ylabel("images")
    save(fig, "1_class_balance.png")


# ---------- Step 2 ----------
def plot_training_curves(history):
    epochs = [h["epoch"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, [h["loss"] for h in history], "o-")
    left.set(title="Training loss", xlabel="epoch", xticks=epochs)
    right.plot(epochs, [h["train_acc"] for h in history], "o-", label="training (full images and crops)")
    right.plot(epochs, [h["val_acc"] for h in history], "o-", label="validation (full images)")
    right.set(title="Accuracy", xlabel="epoch", xticks=epochs)
    right.legend()
    save(fig, "2_training_curves.png")


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    for r in range(len(CLASSES)):
        for c in range(len(CLASSES)):
            ax.text(c, r, cm[r, c], ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(title="Confusion matrix (validation, full images)", xlabel="predicted class", ylabel="true class")
    save(fig, "2_confusion_matrix.png")


# ---------- Step 3 ----------
def plot_windows(image, path):
    """Top: the window on the photo. Bottom: what the classifier receives."""
    from windows import crop

    w, h = image.size
    fig, axes = plt.subplots(2, len(path), figsize=(3 * len(path), 6))
    for c, (action, window) in enumerate(path):
        size, x, y = window
        axes[0, c].imshow(image)
        axes[0, c].add_patch(plt.Rectangle((x * w / 10, y * h / 10), size * w / 10 - 1, size * h / 10 - 1,
                                           fill=False, edgecolor="red", linewidth=3))
        axes[0, c].set_title(f"{c}. {action}")
        axes[1, c].imshow(crop(image, window).resize((224, 224)))
        axes[0, c].axis("off")
        axes[1, c].axis("off")
    save(fig, "3_windows.png")


def plot_headroom(scores):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names, values = list(scores), [100 * v for v in scores.values()]
    bars = ax.barh(names, values, color=["#4C78A8" if n == "Full image" else "#BBBBBB" for n in names])
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(title="Validation accuracy for each way of choosing the window", xlabel="accuracy (%)", xlim=(0, 115))
    ax.invert_yaxis()
    save(fig, "3_headroom.png")


def plot_fixed_examples(df, chosen, best, probs):
    """Top: the full photo, misclassified. Bottom: its best window, classified correctly."""
    from windows import WINDOWS, crop

    fig, axes = plt.subplots(2, len(chosen), figsize=(3.2 * len(chosen), 7), squeeze=False)
    for c, i in enumerate(chosen):
        image = Image.open(df["path"][i]).convert("RGB")
        w, h = image.size
        size, x, y = WINDOWS[best[i]]
        axes[0, c].imshow(image)
        axes[0, c].add_patch(plt.Rectangle((x * w / 10, y * h / 10), size * w / 10 - 1, size * h / 10 - 1,
                                           fill=False, edgecolor="red", linewidth=3))
        axes[1, c].imshow(crop(image, WINDOWS[best[i]]).resize((224, 224)))
        for row, window, start in ((0, 0, "full"), (1, best[i], "window")):
            p = probs[i, window]
            color = "green" if CLASSES[p.argmax()] == df["class"][i] else "red"
            axes[row, c].set_title(f"{start}: {CLASSES[p.argmax()]} {p.max():.0%}", color=color)
            axes[row, c].axis("off")
    save(fig, "3_fixed_examples.png")


# ---------- Step 6 ----------
def plot_dqn_training(history, baseline, name):
    steps = [h["step"] for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    (accuracy, reward), (changes, learning) = axes
    accuracy.plot(steps, [100 * h["train_acc"] for h in history], "o-", color="silver", label="agent photos (training)")
    accuracy.plot(steps, [100 * h["val_acc"] for h in history], "o-", label="validation")
    accuracy.axhline(100 * baseline, color="red", linestyle="--", label="full image, validation (to beat)")
    accuracy.set(title="Accuracy (%)")
    reward.plot(steps, [h["val_reward"] for h in history], "o-")
    reward.set(title="Mean reward on validation")
    changes.plot(steps, [h["fixed"] for h in history], "o-", color="green", label="mistakes corrected")
    changes.plot(steps, [h["broken"] for h in history], "o-", color="red", label="correct photos broken")
    changes.set(title="Validation photos changed by the agent")
    learning.plot(steps, [h["loss"] for h in history], "o-", label="loss")
    learning.set(title="Loss (left) and epsilon (right)")
    right = learning.twinx()
    right.plot(steps, [h["epsilon"] for h in history], "--", color="orange")
    right.set_ylim(0, 1.05)
    for ax in axes.flat:
        ax.set_xlabel("training steps")
        ax.grid(alpha=0.3)
    accuracy.legend()
    changes.legend()
    save(fig, name)
