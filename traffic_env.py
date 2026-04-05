"""
traffic_env.py — Gymnasium environment for multi-agent traffic-light control.

==============================================================================
MULTI-AGENT APPROACH: CENTRALIZED TRAINING
==============================================================================

There are 2 agents (traffic lights). We use **centralized training**: one
PPO neural network controls both lights at once.

This is a valid MARL setup when agents are homogeneous, cooperative, and few.

Alternatives (for discussion): independent learners, CTDE, communication.

==============================================================================
STATE AND ACTION SPACES
==============================================================================

Observation Space:
  Box(shape=(8,), low=0, high=10, dtype=float32)
  [qN_0, qS_0, qE_0, qW_0, qN_1, qS_1, qE_1, qW_1]
  q*_i = car count on that incoming lane at intersection i.

Action Space:
  MultiDiscrete([2, 2])  — one binary action per intersection.
  0 = keep phase, 1 = switch phase.

Reward:
  reward = -(stopped cars at both intersections)
  Dense reward every step; negative penalty encourages less congestion.

Episode end:
  Truncation after MAX_STEPS=500. No terminal “success/fail” state.
==============================================================================
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium
import numpy as np
from gymnasium import spaces

from traffic_simulation import (
    LANE_LENGTH,
    NUM_INTERSECTIONS,
    TrafficSimulation,
)

# Episode length in environment steps
MAX_STEPS = 500


class TrafficEnv(gymnasium.Env):
    """Gymnasium environment for two coordinated traffic lights.

    Compatible with Stable-Baselines3 and other RL libraries.

    Parameters
    ----------
    render_mode : "human" | None
        "human" opens a pygame window; None is faster for training.
    render_fps : int
        Target FPS when render_mode="human".
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        render_fps: int = 10,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.render_fps = render_fps

        # Observation: 8 values (4 lanes × 2 intersections), car counts
        self.observation_space = spaces.Box(
            low=0,
            high=LANE_LENGTH,
            shape=(NUM_INTERSECTIONS * 4,),
            dtype=np.float32,
        )

        # Action: one binary choice per intersection {0, 1}
        self.action_space = spaces.MultiDiscrete(
            [2] * NUM_INTERSECTIONS
        )

        self.sim = TrafficSimulation()
        self._cumulative_reward = 0.0  # For on-screen display

        # Pygame (lazy init)
        self._screen = None
        self._clock = None
        self._font = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Reset environment; return initial observation and empty info dict."""
        super().reset(seed=seed)
        self.sim.reset(seed=seed)
        self._cumulative_reward = 0.0

        obs = self._get_obs()

        if self.render_mode == "human":
            self._render_frame()

        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """One environment step: apply action, return (obs, reward, done flags, info)."""
        actions = {i: int(action[i]) for i in range(NUM_INTERSECTIONS)}
        self.sim.step(actions)

        obs = self._get_obs()
        reward = self._compute_reward()
        self._cumulative_reward += reward

        terminated = False
        truncated = self.sim.step_count >= MAX_STEPS

        info = {
            "step": self.sim.step_count,
            "stopped": [
                self.sim.get_stopped_count(i)
                for i in range(NUM_INTERSECTIONS)
            ],
        }

        if self.render_mode == "human":
            self._render_frame()

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Release pygame resources."""
        if self._screen is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self._screen = None

    def _get_obs(self) -> np.ndarray:
        """Concatenate per-intersection observations into one 8-vector."""
        parts = [
            self.sim.get_observation(i) for i in range(NUM_INTERSECTIONS)
        ]
        return np.concatenate(parts)

    def _compute_reward(self) -> float:
        """Dense reward: negative total stopped cars (minimize congestion)."""
        total_stopped = sum(
            self.sim.get_stopped_count(i) for i in range(NUM_INTERSECTIONS)
        )
        return -float(total_stopped)

    # Pygame rendering: _render_frame() is called from reset/step if human mode.

    _WIN_W = 900
    _WIN_H = 620
    _ROAD_W = 40
    _CELL_PX = 14
    _CAR_SIZE = 10
    _LIGHT_R = 8
    _IX_GAP = 300
    _INFO_H = 40

    _BG_COLOR = (40, 40, 40)
    _ROAD_COLOR = (80, 80, 80)
    _LANE_MARK = (120, 120, 120)
    _CAR_MOVING = (60, 160, 255)
    _CAR_WAITING = (240, 60, 60)
    _GREEN = (30, 200, 60)
    _RED = (220, 40, 40)
    _TEXT_COLOR = (220, 220, 220)

    def _init_pygame(self) -> None:
        """Create pygame window, font, clock."""
        import pygame
        pygame.init()
        self._screen = pygame.display.set_mode((self._WIN_W, self._WIN_H))
        pygame.display.set_caption("MARL Traffic Light Control")
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("consolas", 16)

    def _render_frame(self) -> None:
        """Draw one pygame frame."""
        import pygame

        if self._screen is None:
            self._init_pygame()

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.close()
                return

        screen = self._screen
        screen.fill(self._BG_COLOR)

        state = self.sim.get_render_state()

        cx0 = self._WIN_W // 2 - self._IX_GAP // 2
        cx1 = self._WIN_W // 2 + self._IX_GAP // 2
        cy = self._WIN_H // 2 + self._INFO_H // 2
        centres = [cx0, cx1]

        road_half = self._ROAD_W // 2
        lane_len_px = LANE_LENGTH * self._CELL_PX

        for cx in centres:
            # Vertical (N–S) road
            pygame.draw.rect(screen, self._ROAD_COLOR, (
                cx - road_half,
                cy - lane_len_px - road_half,
                self._ROAD_W,
                lane_len_px * 2 + self._ROAD_W,
            ))
            # Horizontal (E–W) road
            pygame.draw.rect(screen, self._ROAD_COLOR, (
                cx - lane_len_px - road_half,
                cy - road_half,
                lane_len_px * 2 + self._ROAD_W,
                self._ROAD_W,
            ))

        # Link segment between intersections
        link_x0 = cx0 + road_half + lane_len_px
        link_x1 = cx1 - road_half - lane_len_px
        if link_x1 > link_x0:
            pygame.draw.rect(screen, self._ROAD_COLOR, (
                link_x0, cy - road_half,
                link_x1 - link_x0, self._ROAD_W,
            ))

        # Center line markings
        for cx in centres:
            pygame.draw.line(
                screen, self._LANE_MARK,
                (cx, cy - lane_len_px - road_half),
                (cx, cy + lane_len_px + road_half), 1,
            )
            pygame.draw.line(
                screen, self._LANE_MARK,
                (cx - lane_len_px - road_half, cy),
                (cx + lane_len_px + road_half, cy), 1,
            )

        # Cars at each intersection
        for ix_idx, ix_data in enumerate(state["intersections"]):
            cx = centres[ix_idx]

            # Incoming lanes
            for d, cells in ix_data["in_lanes"].items():
                for ci, cell in enumerate(cells):
                    if cell is None:
                        continue
                    x, y = self._cell_pos(cx, cy, d, ci, incoming=True)
                    color = (
                        self._CAR_WAITING if cell["waiting"]
                        else self._CAR_MOVING
                    )
                    pygame.draw.rect(screen, color, (
                        x - self._CAR_SIZE // 2,
                        y - self._CAR_SIZE // 2,
                        self._CAR_SIZE,
                        self._CAR_SIZE,
                    ))

            # Outgoing lanes
            for d, cells in ix_data["out_lanes"].items():
                for ci, cell in enumerate(cells):
                    if cell is None:
                        continue
                    x, y = self._cell_pos(cx, cy, d, ci, incoming=False)
                    color = (
                        self._CAR_WAITING if cell["waiting"]
                        else self._CAR_MOVING
                    )
                    pygame.draw.rect(screen, color, (
                        x - self._CAR_SIZE // 2,
                        y - self._CAR_SIZE // 2,
                        self._CAR_SIZE,
                        self._CAR_SIZE,
                    ))

        # Forward link (west → east), lower half of road
        link_cells = state["link_lane"]
        for ci, cell in enumerate(link_cells):
            if cell is None:
                continue
            frac = (ci + 0.5) / LANE_LENGTH
            lx = link_x0 + frac * (link_x1 - link_x0)
            ly = cy + road_half // 2
            color = (
                self._CAR_WAITING if cell["waiting"] else self._CAR_MOVING
            )
            pygame.draw.rect(screen, color, (
                int(lx) - self._CAR_SIZE // 2,
                int(ly) - self._CAR_SIZE // 2,
                self._CAR_SIZE, self._CAR_SIZE,
            ))

        # Reverse link (east → west), upper half
        rev_cells = state["reverse_link_lane"]
        for ci, cell in enumerate(rev_cells):
            if cell is None:
                continue
            frac = 1.0 - (ci + 0.5) / LANE_LENGTH
            lx = link_x0 + frac * (link_x1 - link_x0)
            ly = cy - road_half // 2
            color = (
                self._CAR_WAITING if cell["waiting"] else self._CAR_MOVING
            )
            pygame.draw.rect(screen, color, (
                int(lx) - self._CAR_SIZE // 2,
                int(ly) - self._CAR_SIZE // 2,
                self._CAR_SIZE, self._CAR_SIZE,
            ))

        # Traffic lights (corner circles)
        for ix_idx, ix_data in enumerate(state["intersections"]):
            cx = centres[ix_idx]
            phase = ix_data["phase"]

            ns_color = self._GREEN if phase == 0 else self._RED
            ew_color = self._GREEN if phase == 1 else self._RED

            off = road_half + self._LIGHT_R + 4

            # North
            pygame.draw.circle(
                screen, ns_color,
                (cx - road_half // 2, cy - off), self._LIGHT_R,
            )
            # South
            pygame.draw.circle(
                screen, ns_color,
                (cx + road_half // 2, cy + off), self._LIGHT_R,
            )
            # East
            pygame.draw.circle(
                screen, ew_color,
                (cx + off, cy - road_half // 2), self._LIGHT_R,
            )
            # West
            pygame.draw.circle(
                screen, ew_color,
                (cx - off, cy + road_half // 2), self._LIGHT_R,
            )

        # Intersection outlines
        for cx in centres:
            pygame.draw.rect(screen, self._LANE_MARK, (
                cx - road_half, cy - road_half,
                self._ROAD_W, self._ROAD_W,
            ), 1)

        # HUD
        phase_names = ["NS", "EW"]
        phases_str = ", ".join(
            phase_names[ix["phase"]] for ix in state["intersections"]
        )
        info = (
            f"Step: {state['step']}   "
            f"Reward: {self._cumulative_reward:.1f}   "
            f"Phases: [{phases_str}]"
        )
        surf = self._font.render(info, True, self._TEXT_COLOR)
        screen.blit(surf, (10, 10))

        # Legend
        legend_y = self._WIN_H - 25
        pygame.draw.rect(
            screen, self._CAR_MOVING, (10, legend_y, 12, 12),
        )
        lbl1 = self._font.render("Moving", True, self._TEXT_COLOR)
        screen.blit(lbl1, (26, legend_y - 2))

        pygame.draw.rect(
            screen, self._CAR_WAITING, (110, legend_y, 12, 12),
        )
        lbl2 = self._font.render("Stopped", True, self._TEXT_COLOR)
        screen.blit(lbl2, (126, legend_y - 2))

        pygame.display.flip()
        self._clock.tick(self.render_fps)

    def _cell_pos(
        self, cx: int, cy: int, direction: str, cell_idx: int, incoming: bool
    ) -> Tuple[int, int]:
        """Pixel (x, y) for a car in lane cell cell_idx."""
        road_half = self._ROAD_W // 2
        offset_from_centre = road_half // 2

        if incoming:
            dist = (LANE_LENGTH - cell_idx - 0.5) * self._CELL_PX + road_half
        else:
            dist = (cell_idx + 0.5) * self._CELL_PX + road_half

        if direction == "N":
            if incoming:
                return cx - offset_from_centre, cy - int(dist)
            else:
                return cx - offset_from_centre, cy + int(dist)
        elif direction == "S":
            if incoming:
                return cx + offset_from_centre, cy + int(dist)
            else:
                return cx + offset_from_centre, cy - int(dist)
        elif direction == "E":
            if incoming:
                return cx + int(dist), cy - offset_from_centre
            else:
                return cx - int(dist), cy - offset_from_centre
        else:  # WEST
            if incoming:
                return cx - int(dist), cy + offset_from_centre
            else:
                return cx + int(dist), cy + offset_from_centre
