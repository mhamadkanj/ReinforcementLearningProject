"""Step 6: train the DQN agent on the agent photos, and check it on the validation photos.

Run:  python src/train.py
"""
import argparse
import json
import time

import numpy as np
import torch

import dqn
from config import MODELS_DIR
from env import CropEnv
from viz import plot_dqn_training


def play_all(env, agent):
    """Play every photo without random actions. Return, for each photo: correct, reward, steps."""
    results = [dqn.play_images(env, agent, [i]) for i in range(len(env.labels))]
    correct, reward, steps = (np.array(column) for column in zip(*results))
    return correct.astype(bool), reward, steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="dqn")
    parser.add_argument("--classic", action="store_true", help="classic DQN instead of Double DQN")
    parser.add_argument("--stop", default="A", choices=["A", "B", "C"], help="stop rule, in training only")
    parser.add_argument("--patience", type=int, default=2, help="for the stop rules B and C")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--max-steps", type=int, default=10, help="stop rule A, also on validation and test")
    parser.add_argument("--step-cost", type=float, default=0.03, help="reward: cost of each move")
    args = parser.parse_args()
    # Saved so that evaluate.py plays with the same maximum number of steps
    (MODELS_DIR / f"{args.name}_settings.json").write_text(json.dumps(vars(args), indent=1))

    env = CropEnv("agent", stop=args.stop, patience=args.patience, max_steps=args.max_steps, step_cost=args.step_cost)
    val = CropEnv("val", max_steps=args.max_steps, step_cost=args.step_cost)
    agent = dqn.DQNAgent(seed=args.seed, double=not args.classic, hidden=args.hidden, dropout=args.dropout,
                         weight_decay=args.weight_decay, lr=args.lr, gamma=args.gamma)
    val_full = val.probs[:, 0].argmax(1) == val.labels           # right or wrong on the full photo
    train_full = env.probs[:, 0].argmax(1) == env.labels
    print(f"Full images: agent photos {train_full.mean():.2%} | validation {val_full.mean():.2%}  <- to beat")

    history, best, start = [], 0.0, time.time()

    def check(step, epsilon, loss):
        global best
        env.stop = "A"                                           # B and C use the true class: not for measuring
        train_ok, _, _ = play_all(env, agent)
        env.stop = args.stop
        ok, reward, steps = play_all(val, agent)
        fixed, broken = int((ok & ~val_full).sum()), int((~ok & val_full).sum())
        history.append(dict(step=step, epsilon=epsilon, loss=loss, train_acc=float(train_ok.mean()),
                            val_acc=float(ok.mean()), val_reward=float(reward.mean()),
                            val_steps=float(steps.mean()), fixed=fixed, broken=broken,
                            seconds=time.time() - start))
        saved = ""
        if ok.mean() > best:                                     # keep the best version on validation
            best, saved = ok.mean(), " <- best, saved"
            torch.save(agent.q.state_dict(), MODELS_DIR / f"{args.name}.pt")
        print(f"step {step:6d} | loss {loss:.3f} | agent photos {train_ok.mean():.2%} | validation {ok.mean():.2%} | "
              f"fixed {fixed}, broken {broken} | {steps.mean():.1f} steps | {time.time() - start:.0f}s{saved}", flush=True)
        (MODELS_DIR / f"{args.name}_history.json").write_text(json.dumps(history))

    dqn.train(env, agent, np.arange(len(env.labels)), args.steps, check_every=args.steps // 15, check=check)

    print(f"\nBest validation accuracy: {best:.2%} (full images: {val_full.mean():.2%})")
    plot_dqn_training(history, float(val_full.mean()), f"6_{args.name}_training.png")
