# Deep Reinforcement Learning for Image Classification

A DQN agent moves and shrinks a window on an image to find the region that helps a frozen classifier (ResNet-18) the most.
ECE 2026, project proposed by Dr. Nisrine Zougagh.

## Dataset
[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
- On Kaggle: add the dataset to the notebook, nothing else to do.
- On your computer: download it and unzip it into `data/`, so that you have `data/seg_train` and `data/seg_test`.

## Install
```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

## Run
Always from the main folder `rl-image-crop`:

| Step | Command | Status |
|---|---|---|
| 1. Data and splits | `python src/data.py` | ready |
| 2. Classifier | `python src/classifier.py` | to do |
| 3. Window cache | `python src/cache.py` | to do |
| 4. Environment | `python src/env.py` | to do |
| 5-6. Train DQN | `python src/train.py` | to do |
| 8. Final results | `python src/evaluate.py` | to do |

Figures are saved in `results/figures`, models in `results/models`.
