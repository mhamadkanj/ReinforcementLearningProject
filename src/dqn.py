"""Step 5: the DQN agent.

Run:  python src/dqn.py
"""
import copy
import time

import numpy as np
import torch
from torch import nn

N_FEATURES, N_ACTIONS = 512, 6


# ---------- PART 1: the network, the memory and the choice of an action ----------
class QNetwork(nn.Module):
    """512 features of the crop -> 6 Q-values, one per action."""
    def __init__(self, hidden=128, dropout=0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(dropout),                         # hides some features at random while learning
            nn.Linear(N_FEATURES, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, obs):
        return self.layers(obs)


class ReplayBuffer:
    """The memory: the last steps played, from which the agent learns several times."""
    def __init__(self, size):
        self.size, self.count = size, 0
        self.obs = np.zeros((size, N_FEATURES), np.float32)
        self.action = np.zeros(size, np.int64)
        self.reward = np.zeros(size, np.float32)
        self.next_obs = np.zeros((size, N_FEATURES), np.float32)
        self.next_valid = np.zeros((size, N_ACTIONS), bool)
        self.done = np.zeros(size, np.float32)

    def add(self, obs, action, reward, next_obs, next_valid, done):
        i = self.count % self.size                       # when it is full, replace the oldest step
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.next_valid[i], self.done[i] = next_obs, next_valid, done
        self.count += 1

    def sample(self, n, rng):
        i = rng.integers(min(self.count, self.size), size=n)
        arrays = (self.obs[i], self.action[i], self.reward[i], self.next_obs[i], self.next_valid[i], self.done[i])
        return [torch.from_numpy(a) for a in arrays]


class DQNAgent:
    def __init__(self, seed=0, lr=3e-4, gamma=0.99, buffer_size=50_000, batch=64, double=True,
                 hidden=128, dropout=0.0, weight_decay=0.0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.q = QNetwork(hidden, dropout).eval()        # the network that learns
        self.target = copy.deepcopy(self.q)              # a slower copy, used to compute the targets
        self.optimizer = torch.optim.AdamW(self.q.parameters(), lr=lr, weight_decay=weight_decay)
        self.memory = ReplayBuffer(buffer_size)
        self.gamma, self.batch, self.double = gamma, batch, double

    @torch.no_grad()
    def q_values(self, obs):
        return self.q(torch.from_numpy(obs)).numpy()

    def act(self, obs, valid, epsilon=0.0):
        """Epsilon-greedy, among the useful actions only."""
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(valid)))
        return int(np.where(valid, self.q_values(obs), -np.inf).argmax())

    # ---------- PART 2: learning ----------
    def learn(self):
        """One small correction of the network, from 64 steps taken from the memory."""
        obs, action, reward, next_obs, next_valid, done = self.memory.sample(self.batch, self.rng)
        self.q.train()                                                        # dropout on
        predicted = self.q(obs).gather(1, action[:, None])[:, 0]              # Q(s, a)
        self.q.eval()                                                         # dropout off
        with torch.no_grad():
            next_q = self.target(next_obs).masked_fill(~next_valid, -1e9)     # Q(s', a') of the slow copy
            if self.double:                                                   # Double DQN
                choice = self.q(next_obs).masked_fill(~next_valid, -1e9).argmax(1, keepdim=True)
                best_next = next_q.gather(1, choice)[:, 0]
            else:                                                             # classic DQN
                best_next = next_q.max(1).values
            target = reward + self.gamma * best_next * (1 - done)             # no future after the end
        loss = nn.functional.smooth_l1_loss(predicted, target)                # Huber loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()


def train(env, agent, images, steps, check_every, check, warmup=1000, update_target=500):
    """Play and learn. Every `check_every` steps, call check(step, epsilon, mean loss)."""
    def new_episode():
        return env.reset(options={"image": agent.rng.choice(images)})[0]

    obs, losses = new_episode(), []
    for step in range(1, steps + 1):
        epsilon = max(0.05, 1 - step / (0.6 * steps))                         # explore less and less
        action = agent.act(obs, env.valid(), epsilon)
        next_obs, reward, done, _, _ = env.step(action)
        agent.memory.add(obs, action, reward, next_obs, env.valid(), done)
        obs = new_episode() if done else next_obs
        if step >= warmup:
            losses.append(agent.learn())
        if step % update_target == 0:
            agent.target.load_state_dict(agent.q.state_dict())                # refresh the slow copy
        if step % check_every == 0:
            check(step, epsilon, float(np.mean(losses)))
            obs, losses = new_episode(), []


def play_images(env, agent, images):
    """The agent plays without random actions. Return correct images, mean reward, mean steps."""
    correct, rewards, steps = 0, 0.0, 0
    for i in images:
        obs, _ = env.reset(options={"image": i})
        done = False
        while not done:
            obs, reward, done, _, info = env.step(agent.act(obs, env.valid()))
            rewards += reward
            steps += 1
        correct += info["correct"]
    return correct, rewards / len(images), steps / len(images)


if __name__ == "__main__":
    from env import CropEnv

    # Small test: 25 photos that a window can correct + 25 photos already correct
    env, agent = CropEnv("agent"), DQNAgent()
    right = env.probs.argmax(2) == env.labels[:, None]
    fixable = np.flatnonzero(~right[:, 0] & right.any(1))[:25]
    correct = np.flatnonzero(right[:, 0])[:25]
    images = np.concatenate([fixable, correct])
    print(f"Full images: {len(correct)} of {len(images)} correct")

    start = time.time()

    def check(step, epsilon, loss):
        ok, reward, length = play_images(env, agent, images)
        print(f"step {step:6d} | epsilon {epsilon:.2f} | loss {loss:.3f} | correct {ok}/{len(images)} | "
              f"reward {reward:+.2f} | {length:.1f} steps | {time.time() - start:.0f}s")

    train(env, agent, images, steps=20_000, check_every=2_500, check=check)
