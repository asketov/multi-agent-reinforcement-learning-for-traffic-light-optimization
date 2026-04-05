# MARL Traffic Light Control

Course project: multi-agent reinforcement learning for traffic-light optimization
at two connected intersections using **PPO** (Proximal Policy Optimization).

---

## Contents

- [Quick start](#quick-start)
- [Project layout](#project-layout)
- [File reference](#file-reference)
- [Simulation environment](#simulation-environment)
- [RL design](#rl-design)
- [Visualization](#visualization)
- [Talking points for defense](#talking-points-for-defense)

---

## Quick start

### 1. Virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (cmd):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train

```bash
python train.py
```

About 100k timesteps (~2–5 minutes on CPU). Output: `traffic_ppo_model.zip`.

### 4. Watch the trained policy

```bash
python evaluate.py
```

### 5. Optional: train with periodic pygame demos

```bash
python train_visual.py
```

Every 20 episodes, a pygame window shows one evaluation rollout.

---

## Project layout

```
project/
├── requirements.txt
├── README.md
├── traffic_simulation.py   # Core sim (lanes, cars, lights)
├── traffic_env.py          # gymnasium.Env + pygame
├── train.py                # Fast PPO training
├── train_visual.py         # Training + visual checkpoints
├── evaluate.py             # Load model + infinite pygame loop
└── traffic_ppo_model.zip   # Created after training
```

### Component diagram

```
┌─────────────────────────────────────────────┐
│           train.py / evaluate.py             │
└──────────────┬──────────────┬────────────────┘
               │              │
               ▼              ▼
┌──────────────────┐  ┌─────────────────────┐
│ Stable-Baselines3 │  │    traffic_env.py     │
│      (PPO)        │◄─┤  gymnasium.Env        │
└──────────────────┘  └──────────┬──────────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ traffic_simulation.py│
                     └─────────────────────┘
```

---

## File reference

### `traffic_simulation.py`

Pure Python simulation (no gymnasium). Main types:

| Symbol | Role |
|--------|------|
| `Car`, `Lane`, `Intersection` | Physical entities |
| `TrafficSimulation` | `reset`, `step`, observations, render payload |

### `traffic_env.py`

Gymnasium wrapper: `observation_space`, `action_space`, `reset`, `step`, pygame in `_render_frame`.

### `train.py` / `train_visual.py` / `evaluate.py`

Training, training with visuals, and policy rollout scripts.

---

## Simulation environment

### Map (1×2 grid)

```
            N0                N1
            │                 │
    W0 ─────┼── link-fwd ────┼────── E1
            │   ◄─ link-rev   │
            │                 │
            S0                S1
```

- Two intersections, bidirectional east–west link.
- Six external spawns: W0, N0, S0, N1, S1, E1.
- Lanes have 10 cells; spawn probability 0.3 per entry per step.

### Vehicle rules

- Straight-through only (N↔S, E↔W).
- One cell per tick if the next cell is free and the light allows crossing the stop line.
- Cars leaving the map are removed.

### Traffic lights

- Phase 0: NS green, EW red.
- Phase 1: EW green, NS red.
- `MIN_GREEN = 2` steps before a switch action can take effect.

---

## RL design

### Agents

Two lights, one shared neural policy (**centralized training**).

### Observation

`[qN_0, qS_0, qE_0, qW_0, qN_1, qS_1, qE_1, qW_1]` — incoming queue lengths (0…10).

### Action

`MultiDiscrete([2, 2])`: per intersection, `0` = keep phase, `1` = switch.

### Reward

`reward = -(stopped_cars_0 + stopped_cars_1)` — dense penalty every step.

### Algorithm

PPO with clipped surrogate, GAE advantages, default `MlpPolicy` (two hidden layers of 64 units in SB3 defaults).

---

## Visualization

- Blue rectangles: moving cars.
- Red rectangles: stopped (`waiting=True`).
- Green / red circles: light indication per approach.
- HUD: step, cumulative return, current phases.

---

## Talking points for defense

1. **Why MARL framing?** Two decision-makers affect a coupled system; centralized training is a standard cooperative baseline.

2. **Why PPO?** Stable with discrete / multi-discrete actions; easy to integrate via Stable-Baselines3.

3. **Why this reward?** Direct encoding of “minimize congestion”; dense signal each step.

4. **Why MIN_GREEN?** Prevents unrealistic oscillation and stabilizes learning.

5. **Extensions:** independent learners, CTDE, communication, curriculum on spawn rate, larger grids.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| gymnasium | Env API |
| stable-baselines3 | PPO |
| pygame | Rendering |
| numpy | Arrays |
| shimmy | Compatibility |
