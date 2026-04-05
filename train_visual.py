"""
train_visual.py — Training with periodic pygame evaluation.

Every EVAL_EVERY episodes, runs one full episode with render_mode='human'
so you can watch policy improvement over time.

Run:
    python train_visual.py
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from traffic_env import TrafficEnv

EVAL_EVERY = 20
TOTAL_TIMESTEPS = 100_000


class VisualEvalCallback(BaseCallback):
    """After every EVAL_EVERY episodes, run one visual episode (pygame)."""

    def __init__(self, eval_interval: int = EVAL_EVERY, verbose: int = 0):
        super().__init__(verbose)
        self.eval_interval = eval_interval
        self._episode_count = 0
        self._current_reward = 0.0

    def _on_step(self) -> bool:
        self._current_reward += self.locals["rewards"][0]

        if self.locals["dones"][0]:
            self._episode_count += 1
            ep_reward = self._current_reward
            self._current_reward = 0.0

            print(
                f"[Episode {self._episode_count:>4d}]  reward: {ep_reward:.0f}"
            )

            if self._episode_count % self.eval_interval == 0:
                self._run_visual_episode()

        return True

    def _run_visual_episode(self) -> None:
        print(f"\n>>> Visual eval (episode {self._episode_count}) <<<")
        print("    Watch the pygame window; it closes when the episode ends.\n")

        eval_env = TrafficEnv(render_mode="human", render_fps=15)
        obs, _ = eval_env.reset(seed=42)
        total_r = 0.0

        for _ in range(500):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            total_r += reward
            if terminated or truncated:
                break

        eval_env.close()
        print(f"    Visual episode return: {total_r:.0f}\n")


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
        verbose=0,
    )

    print(f"Training for {TOTAL_TIMESTEPS} timesteps …")
    print(f"A pygame window opens every {EVAL_EVERY} episodes.\n")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=VisualEvalCallback(eval_interval=EVAL_EVERY),
    )

    model.save("traffic_ppo_model")
    print("\nTraining complete. Model saved to traffic_ppo_model.zip")
    env.close()


if __name__ == "__main__":
    main()
