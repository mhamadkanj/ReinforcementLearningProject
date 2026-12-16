"""Step 3: how many mistakes could a perfect choice of window fix?

Run:  python src/oracle.py
"""
import numpy as np

from cache import load_cache
from config import CLASSES, SEED
from data import load_split
from viz import plot_fixed_examples, plot_headroom
from windows import INDEX

probs, _, labels = load_cache("val")
n = len(labels)
images = np.arange(n)
predictions = probs.argmax(2)                            # predicted class of each window
right = predictions == labels[:, None]                   # True where the window gives the right class

full_right = right[:, 0]                                 # window 0 = the whole image
confident = probs.max(2).argmax(1)                       # the window where the classifier is most sure
scores = {
    "Random window": right.mean(),
    "Centre 80%": right[:, INDEX[(8, 1, 1)]].mean(),
    "Centre 60%": right[:, INDEX[(6, 2, 2)]].mean(),
    "Full image": full_right.mean(),
    "Most confident window": right[images, confident].mean(),
    "Perfect choice (oracle)": right.any(1).mean(),
}
for name, value in scores.items():
    print(f"{name:24s} {value:.2%}")

wrong = ~full_right
fixable = wrong & right.any(1)
breakable = full_right & ~right.all(1)
print(f"\nMistakes on full images        : {wrong.sum()}")
print(f"  with at least 1 good window  : {fixable.sum()}  <- DQN could fix these")
print(f"  with no good window          : {(wrong & ~fixable).sum()}")
print(f"Good windows for a fixable image: {right[fixable].sum(1).mean():.1f} of 35 on average")
print(f"Correct images a bad window would break: {breakable.sum()} of {full_right.sum()}")

print("\nFixable mistakes by type:")
for a, b in [("glacier", "mountain"), ("mountain", "glacier"), ("street", "buildings"), ("buildings", "street")]:
    pair = wrong & (labels == CLASSES.index(a)) & (predictions[:, 0] == CLASSES.index(b))
    print(f"  {a:9s} called {b:9s}: {(pair & fixable).sum()} of {pair.sum()}")

plot_headroom(scores)
true_prob = probs[images, :, labels]                     # confidence in the true class
best = (true_prob * right).argmax(1)                     # the best correct window (uses the label!)
chosen = np.random.default_rng(SEED).choice(np.flatnonzero(fixable), min(5, fixable.sum()), replace=False)
plot_fixed_examples(load_split("val"), chosen, best, probs)