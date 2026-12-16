# Deep Reinforcement Learning for Image Classification

A DQN agent moves and shrinks a window on an image to find the region that helps a frozen classifier (ResNet-18) the most.
ECE 2026, project proposed by Dr. Nisrine Zougagh.

## Results so far (2,103 validation images)

| Region given to the classifier | Accuracy |
|---|---|
| Random window | 88.72% |
| Centre 60% | 90.20% |
| Centre 80% | 91.77% |
| Most confident window | 92.15% |
| **Full image (the baseline to beat)** | **92.39%** |
| Perfect choice (oracle, uses the true label) | 98.05% |

A good window exists for 119 of the 160 mistakes made on full images. The DQN agent is not trained yet.

![Mistakes corrected by a well-chosen window](results/figures/3_fixed_examples.png)

## Dataset
[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
- On Kaggle: add the dataset to the notebook, nothing else to do.
- On your computer: download it and unzip it into `data/`, so that you have `data/seg_train` and `data/seg_test`.

## Install
```
git clone https://github.com/mhamadkanj/ReinforcementLearningProject.git
cd ReinforcementLearningProject
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

## Run
Always from the main folder of the project, in this order:

| Step | Command | Status |
|---|---|---|
| 1. Data and splits | `python src/data.py` | ready |
| 2. Classifier results | `python src/classifier.py --report` | ready |
| 3. Windows | `python src/windows.py` | ready |
| 3. Window cache | `python src/cache.py val`, then `python src/cache.py agent` | ready |
| 3. Can cropping help? | `python src/oracle.py` | ready |
| 4. Environment | `python src/env.py` | to do |
| 5-6. Train DQN | `python src/train.py` | to do |
| 8. Final results | `python src/evaluate.py` | to do |

The trained classifier is already in `results/models/classifier.pt`. Running `python src/classifier.py` without `--report` trains it again (about 1 hour without a GPU) and replaces it.

Figures are saved in `results/figures`, models in `results/models`.s