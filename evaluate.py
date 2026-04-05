"""
evaluate.py — Load a trained PPO policy and run the env with pygame rendering.

Run:
    python evaluate.py

Close the window or press Ctrl+C to stop.
"""

from stable_baselines3 import PPO

from traffic_env import TrafficEnv


def main() -> None:
    model_path = "traffic_ppo_model.zip"
    print(f"Loading model from {model_path} …")
    model = PPO.load(model_path)

    env = TrafficEnv(render_mode="human", render_fps=8)
    obs, _ = env.reset(seed=42)

    total_reward = 0.0
    episodes = 0

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                episodes += 1
                print(
                    f"Episode {episodes} finished  |  "
                    f"total reward: {total_reward:.1f}"
                )
                total_reward = 0.0
                obs, _ = env.reset()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
