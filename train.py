"""
train.py — PPO training script for traffic-light control.

==============================================================================
PPO (Proximal Policy Optimization)
==============================================================================

PPO is an on-policy RL algorithm that:
  1. Collects experience (observations, actions, rewards) in the environment
  2. Updates the neural policy using that batch
  3. Clips policy updates for stability

Why PPO here:
  - Native support for discrete and MultiDiscrete actions
  - Stable training (less divergence than naive policy gradients on many tasks)
  - Common default in Stable-Baselines3

==============================================================================
HYPERPARAMETERS (brief)
==============================================================================

learning_rate = 3e-4   Adam step size
n_steps = 2048         Rollout length before each policy update
batch_size = 64        SGD mini-batch size
n_epochs = 10          Optimization epochs per update
gamma = 0.99           Discount factor (future reward importance)
gae_lambda = 0.95      GAE smoothing for advantage estimates
clip_range = 0.2       PPO trust-region clipping

Run:
    python train.py

Saves: traffic_ppo_model.zip (~2–5 min CPU for 100k steps)
==============================================================================
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from traffic_env import TrafficEnv


class RewardLoggerCallback(BaseCallback):
    """Print mean episode reward every *log_interval* completed episodes."""

    def __init__(self, log_interval: int = 20, verbose: int = 0):
        super().__init__(verbose)
        self.log_interval = log_interval
        self._episode_rewards: list[float] = []
        self._current_reward = 0.0

    def _on_step(self) -> bool:
        self._current_reward += self.locals["rewards"][0]

        if self.locals["dones"][0]:
            self._episode_rewards.append(self._current_reward)
            self._current_reward = 0.0
            if len(self._episode_rewards) % self.log_interval == 0:
                last = self._episode_rewards[-self.log_interval:]
                mean_r = sum(last) / len(last)
                print(
                    f"[Episode {len(self._episode_rewards):>5d}]  "
                    f"mean reward (last {self.log_interval}): {mean_r:.1f}"
                )
        return True


def main() -> None:
    env = TrafficEnv(render_mode=None)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
    )

    total_timesteps = 100_000
    print(f"Starting training for {total_timesteps} timesteps …")
    print("Expect ~2–5 minutes on CPU.\n")

    model.learn(
        total_timesteps=total_timesteps,
        callback=RewardLoggerCallback(log_interval=20),
    )

    model_path = "traffic_ppo_model"
    model.save(model_path)
    print(f"\nModel saved to {model_path}.zip")
    env.close()


if __name__ == "__main__":
    main()
