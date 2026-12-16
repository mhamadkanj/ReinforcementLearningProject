"""Step 4: the environment where the agent plays. One image = one episode.

Run:  python src/env.py
"""
import gymnasium as gym
import numpy as np

from cache import load_cache
from windows import ACTIONS, INDEX, START, WINDOWS, move

STEP_COST = 0.03
MAX_STEPS = 10

# For each window, the actions that change something ("select" is always possible)
VALID = np.array([[a == "select" or move(w, a) != w for a in ACTIONS] for w in WINDOWS])
class CropEnv(gym.Env):
    def __init__(self, split="agent", max_steps=MAX_STEPS):
        self.probs, self.features, self.labels = load_cache(split)
        self.max_steps = max_steps
        self.action_space = gym.spaces.Discrete(len(ACTIONS))                     # 6 actions
        self.observation_space = gym.spaces.Box(0, np.inf, (512,), np.float32)

    def _observation(self):
        """What the agent sees: the 512 features of the current crop. Never the label."""
        return self.features[self.image, INDEX[self.window]].astype(np.float32)
    def valid(self):
        """The useful actions for the current window, as 6 True/False values."""
        return VALID[INDEX[self.window]]

    def _confidence(self):
        """The classifier's probability for the true class, used only for the reward."""
        return float(self.probs[self.image, INDEX[self.window], self.labels[self.image]])

    def _correct(self):
        return bool(self.probs[self.image, INDEX[self.window]].argmax() == self.labels[self.image])

    def reset(self, seed=None, options=None):
        """Start a new episode: a random image (or a chosen one) with the full window."""
        super().reset(seed=seed)
        chosen = (options or {}).get("image")
        self.image = int(self.np_random.integers(len(self.labels))) if chosen is None else int(chosen)
        self.window, self.steps = START, 0
        return self._observation(), {"window": self.window, "correct": self._correct()}

    def step(self, action):
        name = ACTIONS[action]
        before = self._confidence()
        self.window = move(self.window, name)
        self.steps += 1

        reward = self._confidence() - before                        # did the crop help?
        if name != "select":
            reward -= STEP_COST                                     # each move costs a little
        done = name == "select" or self.steps >= self.max_steps
        if done:
            reward += 1.0 if self._correct() else -1.0              # final answer
        return self._observation(), reward, done, False, {"window": self.window, "correct": self._correct()}


def play(env, policy):
    """Play every image once. Return the accuracy, mean reward and mean number of steps."""
    correct, rewards, steps = 0, 0.0, 0
    for i in range(len(env.labels)):
        obs, info = env.reset(options={"image": i})
        done = False
        while not done:
            obs, reward, done, _, info = env.step(policy(obs))
            rewards += reward
            steps += 1
        correct += info["correct"]
    n = len(env.labels)
    return correct / n, rewards / n, steps / n


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = CropEnv("val")
    check_env(env, skip_render_check=True)
    print("OK: the environment follows the Gymnasium rules")

    rng = np.random.default_rng(0)
    policies = {
        "Select immediately": lambda obs: ACTIONS.index("select"),
        "Random agent": lambda obs: int(rng.integers(len(ACTIONS))),
    }
    for name, policy in policies.items():
        accuracy, reward, steps = play(env, policy)
        print(f"{name:20s} accuracy {accuracy:.2%} | reward {reward:+.3f} | {steps:.1f} steps")

    print("\nOne random episode:")
    obs, info = env.reset(seed=1)
    done = False
    while not done:
        action = int(rng.integers(len(ACTIONS)))
        obs, reward, done, _, info = env.step(action)
        print(f"  {ACTIONS[action]:7s} window {info['window']}  reward {reward:+.3f}  correct {info['correct']}")