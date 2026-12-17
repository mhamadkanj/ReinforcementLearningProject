# Guide: understand the project and finish steps 7 and 8

This guide is for a teammate who joins now. Read parts 1 to 4 to understand, then do parts 5 to 8.

## 1. The project in one minute

An image classifier can be misled by useless parts of a photo. A glacier with big peaks behind it can be called "mountain".

We add a small agent that moves and shrinks a window on the photo, then gives only this region to the classifier.

**The question:** is the classifier more accurate on the region chosen by a DQN agent than on the full photo?

**There are two models:**

| Model | Job | Does it still learn? |
|---|---|---|
| ResNet-18 (the classifier) | Names the class: buildings, forest, glacier, mountain, sea or street | No, it is frozen |
| DQN (the agent) | Chooses where to look | Yes |

## 2. How the agent plays

One photo = one game (an episode).

| Word | In our project |
|---|---|
| State | The 512 numbers (features) that ResNet-18 computes for the current window |
| Actions | up, down, left, right, shrink, select |
| Reward for each move | Change in the classifier's confidence for the true class, minus 0.03 |
| Final reward | +1 if the answer is right, -1 if it is wrong |
| End | The agent chooses "select", or after 10 steps (see the stop rules in part 6) |

A window is `(size, x, y)`, in tenths of the photo. `(10, 0, 0)` is the full photo. There are 35 possible windows: 1 at 100%, 9 at 80% and 25 at 60%.

The true class is used only to compute the reward. The agent never sees it.

**The cache.** ResNet-18 looked once at the 35 windows of every photo, and we saved its answers. Training the agent only reads these answers, so it needs no GPU.

## 3. What is done, and what we found

| Step | File | Result |
|---|---|---|
| 1. Data | `data.py` | 18 duplicates removed. 8,409 photos for the classifier, 3,504 for the agent, 2,103 for validation, 3,000 for the final test |
| 2. Classifier | `classifier.py` | 92.39% on full validation photos: **the score to beat** |
| 3. Can cropping help? | `windows.py`, `cache.py`, `oracle.py` | A perfect choice of window gives 98.05%. 119 of the 160 mistakes have at least one good window |
| 4. Environment | `env.py`, `gif.py` | "Select immediately" gives 92.39% again, so the rules are correct |
| 5. DQN agent | `dqn.py` | Small test: from 25 to 48 correct photos out of 50 |
| 6. Training | `train.py` | Best check 92.53%, mean of the last 5 checks 92.20% |

**What step 6 means.** The best check is only 3 photos better than the full photo (1,946 against 1,943), and it is the best of 15 checks. This can be luck, so we do not say that DQN wins.

**The problem is overfitting.** The agent reaches 97.3% on its training photos, but about 92% on new ones. Step 7 tries to reduce this gap.

## 4. How DQN learns

1. **Q-value:** the total reward the agent expects from an action. The network gives 6 Q-values, and the agent takes the highest.
2. **Epsilon-greedy:** sometimes the agent plays a random action, to discover new things. This happens less and less, from 100% to 5%.
3. **Replay memory:** every step is stored, and the network learns from 64 random old steps at a time.
4. **Target:** `reward + 0.99 x value of the best next action`. The network is corrected to get closer to it.
5. **Target network:** a slow copy of the network, refreshed every 500 steps, which keeps the target stable.
6. **Double DQN:** the fast network chooses the next action, and the slow copy gives its value. This avoids being too optimistic.
7. **Useful actions only:** on the full photo, moving does nothing, so these actions are not allowed.

## 5. Install

```
git clone https://github.com/mhamadkanj/ReinforcementLearningProject.git
cd ReinforcementLearningProject
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

The photos and the cache are too big for GitHub. Choose one way:

**Way A, the fastest.** Ask Mohamad for two folders, and put them at the same place in your project: `data/cache` and `results/splits`. Step 7 can then start immediately, without the photos.

**Way B, alone.**
1. Download [the dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) and unzip it into `data/`, to have `data/seg_train` and `data/seg_test`.
2. `python src/data.py`
3. `python src/cache.py val` (about 20 minutes without a GPU)
4. `python src/cache.py agent` (about 35 minutes without a GPU)

Even with way A, you need the photos (points 1 and 2 of way B) before the GIFs of step 8.

**Check your installation:** `python src/env.py` must print `Select immediately   accuracy 92.39%`. If it does not, stop: something is different from our version.

Never run `python src/classifier.py` without `--report`. It would train the classifier again and replace ours.

## 6. Step 7: experiments

**The goal:** find the version of the agent that works best on validation photos.

| Version | The idea |
|---|---|
| `base` | The agent of step 6 |
| `classic_dqn` | Without Double DQN, to see if it really helps |
| `dropout` | Hides half of the features at random while learning, so it is harder to memorise |
| `small_dropout` | The same, with a network 4 times narrower |
| `stop_B` | Stop rule B in training |
| `stop_C` | Stop rule C in training |
| `lr_1e-4`, `lr_1e-3` | Learning rate (base: 3e-4) |
| `gamma_0.95` | Gamma (base: 0.99) |
| `max_steps_5`, `max_steps_20` | Maximum number of steps, rule A (base: 10). Also used on validation and test |
| `step_cost_0.01`, `step_cost_0.06` | Reward: the cost of each move (base: 0.03) |

```
python src/experiments.py
```

It runs 26 trainings (13 versions x 2 random seeds) of about 5 minutes each, so about 2 hours 10 minutes. If you stop it, run it again: finished trainings are kept.

**The stop rules: when does an episode end?** The agent can always stop with "select". The project description (part 5.6) asks to study three more rules:

| Rule | The episode ends... |
|---|---|
| A. Maximum number of steps | after 10 steps. All our versions use it |
| B. Steps without improvement | also after 2 steps in a row that are not better than **the step before** |
| C. Steps since the best result | also after 2 steps without beating **the best result** of the episode |

"Better" means a higher confidence of the classifier in the true class. Example with the confidences 50%, 80%, 60%, 65%: rule B continues, because 65% is better than 60%. Rule C stops, because two steps have passed without beating 80%.

**Important:** B and C need the true class, so we use them in training only. On validation and test photos, every version stops with "select" or after 10 steps. Otherwise the agent would be helped by the answer.

To try another limit than 2 steps, add for example `"stop_C3": ["--stop", "C", "--patience", "3"]` to `VERSIONS` in `experiments.py`.

**How to read the table at the end:**
- **validation:** the most important number. Compare it with 92.39%.
- **agent photos:** if it is much higher than validation, the agent memorises (overfitting).
- **fixed / broken:** mistakes corrected / correct photos spoiled. We want fixed > broken.

**How to choose:** take the version with the best validation in this table. The table uses the mean of the last 5 checks of 2 trainings, because one good check can be luck. Then, in this version, take seed 0 or 1, whichever has the better `Best validation accuracy`: the column `best seed` of the table gives it, for example `dropout_0`.

If no version beats 92.39%, this is still a result. Other ideas to try, one at a time: fewer training steps (`--steps 80000`), or a combination of the best settings found in the table. To run `experiments.py` again after such a change, first add a new version name, or the old trainings are kept.

## 7. Step 8: final results

**First, practise on validation** (replace `dropout_0` with the chosen name):
```
python src/evaluate.py --name dropout_0
```

**Then, only when the choice is final, run the real test once:**
```
python src/cache.py test
python src/evaluate.py --name dropout_0 --split test
```
The first command takes about 30 minutes without a GPU.

**What you get in `results`:**
- A table comparing a random window, the centre, the most confident window, the full photo, DQN and the perfect choice (oracle): accuracy, precision, recall and F1
- The number of mistakes corrected and of correct photos broken
- The probability that the difference is only luck (McNemar test). Above 5%, we cannot say that DQN is better
- The two confusion matrices, side by side
- GIFs of the agent playing, with its 6 Q-values

The file `dqn.pt` from step 6 does not work with `evaluate.py`, because the network has changed since. Use `base_0` or `base_1` instead.

## 8. Rules for an honest result

1. **Never use the test photos to choose or change anything.** They are for the final score only, once.
2. **Always compare with 92.39% on validation**, and on the test photos with the full image on the same photos.
3. **Report what we find, even if DQN does not win.** Then explain why: overfitting, few mistakes to learn from, and scenes where the whole photo matters.

## 9. Send the work back

```
git pull
git add .
git commit -m "Step 7: experiments"
git push
```
You need to be a collaborator of the repository to push. To include the chosen agent, add it by name, because models are ignored by default:
```
git add -f results/models/dropout_0.pt results/models/dropout_0_history.json
```

## 10. Questions the professor can ask

| Question | Short answer |
|---|---|
| Why DQN? | There are only 6 actions, and DQN learns several times from each past step |
| Why is the classifier frozen? | Otherwise we could not know if an improvement comes from the agent or from the classifier |
| Why separate photos for the agent? | The classifier makes very few mistakes on photos it has studied, so the agent would have little to learn |
| Why 512 features and not the pixels? | They summarise the crop, and make training possible without a GPU |
| Why do you need a test set? | The versions are chosen on validation, so this score is a little optimistic |
| Why are stop rules B and C only in training? | They use the true class, which is unknown for a new photo |
| What is the oracle? | A perfect choice that uses the true class. It is a limit, not a method |
