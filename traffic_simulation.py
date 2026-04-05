"""
traffic_simulation.py — Core traffic simulation (no RL dependencies).

==============================================================================
SIMULATION ARCHITECTURE
==============================================================================

The map is a 1×2 grid of two connected intersections:

            N0                N1
            |                 |
    W0 -----+--- link-fwd ---+------ E1
            |   <-- link-rev  |
            |                 |
            S0                S1

Each intersection has:
  - 4 incoming lanes (in_lanes): where cars approach from (N, S, E, W)
  - 4 outgoing lanes (out_lanes): where cars go after crossing
  - A two-phase traffic light:
      Phase 0 = North–South green, East–West red
      Phase 1 = East–West green, North–South red

Between intersections: two link lanes (link_lane and reverse_link_lane)
for bidirectional east–west traffic.

Each lane (Lane) has LANE_LENGTH=10 cells.
Each car (Car) occupies one cell and moves one cell per tick.

This module has no gymnasium dependency — pure simulation physics wrapped
by traffic_env.py.
==============================================================================
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ===========================================================================
# Global simulation constants
# ===========================================================================

LANE_LENGTH = 10
"""Cells per lane (incoming / outgoing / link). Larger = longer roads."""

SPAWN_PROB = 0.3
"""Per-tick probability of spawning a car on each external incoming lane."""

MIN_GREEN = 2
"""Minimum ticks a phase must stay active before an agent can switch it.
Prevents unrealistic light flickering."""

NUM_INTERSECTIONS = 2
"""Number of intersections in the grid (1×2)."""

# ---------------------------------------------------------------------------
# Directions (dict keys for lanes)
# ---------------------------------------------------------------------------
NORTH = "N"
SOUTH = "S"
EAST = "E"
WEST = "W"

DIRECTIONS = [NORTH, SOUTH, EAST, WEST]

# ---------------------------------------------------------------------------
# Traffic-light phases: which directions get green
# ---------------------------------------------------------------------------
PHASE_GREEN: Dict[int, Tuple[str, str]] = {
    0: (NORTH, SOUTH),   # Phase 0: NS green
    1: (EAST, WEST),     # Phase 1: EW green
}


# ===========================================================================
# Data structures
# ===========================================================================

@dataclass
class Car:
    """One car occupying one lane cell.

    Attributes
    ----------
    car_id : int
        Unique id (debugging / rendering).
    waiting : bool
        True if the car could not move this tick (red light or blocked ahead).
        Used for RL reward (stopped-car count).
    """
    car_id: int
    waiting: bool = False


@dataclass
class Lane:
    """One-directional lane of LANE_LENGTH cells.

    cells[0]              — entry (spawn) end
    cells[LANE_LENGTH-1]  — stop line for incoming lanes; map exit for outgoing

    Each cell holds a Car or None.
    """
    cells: List[Optional[Car]] = field(
        default_factory=lambda: [None] * LANE_LENGTH
    )

    def count_waiting(self) -> int:
        """Count cars with waiting=True on this lane."""
        return sum(1 for c in self.cells if c is not None and c.waiting)

    def count_cars(self) -> int:
        """Count all cars on this lane."""
        return sum(1 for c in self.cells if c is not None)


@dataclass
class Intersection:
    """One intersection: 4 incoming + 4 outgoing lanes + traffic light.

    Attributes
    ----------
    idx : int
        Intersection index (0 or 1).
    phase : int
        Current light phase (0 = NS green, 1 = EW green).
    phase_timer : int
        Ticks the current phase has been active (for MIN_GREEN).
    in_lanes : dict[str, Lane]
        Incoming lanes; key = direction cars come FROM.
    out_lanes : dict[str, Lane]
        Outgoing lanes; key = direction cars go TO.
    """
    idx: int
    phase: int = 0
    phase_timer: int = 0
    in_lanes: Dict[str, Lane] = field(default_factory=dict)
    out_lanes: Dict[str, Lane] = field(default_factory=dict)

    def __post_init__(self):
        """Create default lanes if not provided."""
        if not self.in_lanes:
            self.in_lanes = {d: Lane() for d in DIRECTIONS}
        if not self.out_lanes:
            self.out_lanes = {d: Lane() for d in DIRECTIONS}

    def is_green(self, direction: str) -> bool:
        """Return True if the light is green for this approach direction."""
        return direction in PHASE_GREEN[self.phase]


# ===========================================================================
# Main simulation class
# ===========================================================================

class TrafficSimulation:
    """
    Deterministic (given seed) simulation of two connected intersections.

    The Gymnasium wrapper (TrafficEnv) calls:

        reset(seed)           — reset simulation state
        step(actions)         — one simulation tick
        get_observation(i)    — observation vector for intersection i
        get_stopped_count(i)  — stopped cars (for reward)
        get_render_state()    — data for pygame rendering
    """

    def __init__(self, seed: Optional[int] = None):
        self._next_car_id = 0
        self.step_count = 0
        self.intersections: List[Intersection] = []

        # Forward link: int-0 east → int-1 west
        self.link_lane = Lane()
        # Reverse link: int-1 west → int-0 east
        self.reverse_link_lane = Lane()

        self.rng = random.Random(seed)

    # ======================================================================
    # Reset
    # ======================================================================

    def reset(self, seed: Optional[int] = None) -> None:
        """Clear all cars, reset counters, randomize initial light phases."""
        if seed is not None:
            self.rng = random.Random(seed)

        self._next_car_id = 0
        self.step_count = 0

        self.intersections = [
            Intersection(idx=i) for i in range(NUM_INTERSECTIONS)
        ]

        self.link_lane = Lane(cells=[None] * LANE_LENGTH)
        self.reverse_link_lane = Lane(cells=[None] * LANE_LENGTH)

        for ix in self.intersections:
            ix.phase = self.rng.randint(0, 1)
            ix.phase_timer = 0

    # ======================================================================
    # One simulation tick
    # ======================================================================

    def step(self, actions: Dict[int, int]) -> None:
        """Advance simulation by one tick.

        Order per tick:
          1. Apply agent actions to traffic lights
          2. Move cars (front-to-back to avoid double moves)
          3. Spawn new cars at external entries
          4. Update waiting flags for all cars

        Parameters
        ----------
        actions : dict[int, int]
            {intersection_index: action}. 0 = keep phase, 1 = switch phase.
        """
        self.step_count += 1

        self._apply_actions(actions)
        self._move_cars()
        self._spawn_cars()
        self._update_waiting()

    # ======================================================================
    # Step 1: Agent actions
    # ======================================================================

    def _apply_actions(self, actions: Dict[int, int]) -> None:
        """Apply each intersection's action.

        If action==1 (switch) and phase_timer >= MIN_GREEN, toggle phase.
        Otherwise keep phase and increment timer.

        MIN_GREEN prevents unrealistic flickering and stabilizes RL.
        """
        for i, ix in enumerate(self.intersections):
            action = actions.get(i, 0)

            if action == 1 and ix.phase_timer >= MIN_GREEN:
                ix.phase = 1 - ix.phase
                ix.phase_timer = 0
            else:
                ix.phase_timer += 1

    # ======================================================================
    # Step 2: Car movement
    # ======================================================================

    def _move_cars(self) -> None:
        """Move all cars on all lanes.

        Order: drain outgoing lanes first, then approach incoming, then links.
        """
        for ix in self.intersections:
            for d in DIRECTIONS:
                self._advance_lane_drain(ix.out_lanes[d])

            for d in DIRECTIONS:
                lane = ix.in_lanes[d]
                green = ix.is_green(d)
                self._advance_lane_approach(lane, green, ix, d)

        self._advance_link()
        self._advance_reverse_link()

    def _advance_lane_drain(self, lane: Lane) -> None:
        """Move cars on an outgoing lane toward the map edge.

        Car at last cell exits the map. Iterate high index first.
        """
        for i in range(LANE_LENGTH - 1, -1, -1):
            if lane.cells[i] is None:
                continue

            if i == LANE_LENGTH - 1:
                lane.cells[i] = None
            elif lane.cells[i + 1] is None:
                lane.cells[i + 1] = lane.cells[i]
                lane.cells[i] = None

    def _advance_lane_approach(
        self, lane: Lane, green: bool, ix: Intersection, direction: str
    ) -> None:
        """Move cars on an incoming lane toward the intersection.

        Last cell is the stop line. If green and target free, cross;
        otherwise wait.
        """
        for i in range(LANE_LENGTH - 1, -1, -1):
            if lane.cells[i] is None:
                continue

            if i == LANE_LENGTH - 1:
                if green:
                    target_lane = self._get_target_lane(ix, direction)
                    if target_lane is not None and target_lane.cells[0] is None:
                        target_lane.cells[0] = lane.cells[i]
                        lane.cells[i] = None
            else:
                if lane.cells[i + 1] is None:
                    lane.cells[i + 1] = lane.cells[i]
                    lane.cells[i] = None

    def _get_target_lane(
        self, ix: Intersection, from_dir: str
    ) -> Optional[Lane]:
        """Target lane after crossing straight: N→S, S→N, E→W, W→E.

        Link special cases:
          int-0 east → link_lane → int-1 west-in
          int-1 west → reverse_link_lane → int-0 east-in
        """
        opposite = {NORTH: SOUTH, SOUTH: NORTH, EAST: WEST, WEST: EAST}
        out_dir = opposite[from_dir]

        if ix.idx == 0 and out_dir == EAST:
            return self.link_lane
        if ix.idx == 1 and out_dir == WEST:
            return self.reverse_link_lane

        return ix.out_lanes[out_dir]

    def _advance_link(self) -> None:
        """Advance forward link lane (int-0 → int-1)."""
        self._advance_link_generic(
            self.link_lane,
            self.intersections[1].in_lanes[WEST],
        )

    def _advance_reverse_link(self) -> None:
        """Advance reverse link lane (int-1 → int-0)."""
        self._advance_link_generic(
            self.reverse_link_lane,
            self.intersections[0].in_lanes[EAST],
        )

    @staticmethod
    def _advance_link_generic(lane: Lane, target_in_lane: Lane) -> None:
        """Move cars along a link lane into target intersection incoming cell 0."""
        for i in range(LANE_LENGTH - 1, -1, -1):
            if lane.cells[i] is None:
                continue

            if i == LANE_LENGTH - 1:
                if target_in_lane.cells[0] is None:
                    target_in_lane.cells[0] = lane.cells[i]
                    lane.cells[i] = None
            else:
                if lane.cells[i + 1] is None:
                    lane.cells[i + 1] = lane.cells[i]
                    lane.cells[i] = None

    # ======================================================================
    # Step 3: Spawning
    # ======================================================================

    def _spawn_cars(self) -> None:
        """Spawn cars at external map edges (6 entry lanes).

        Int 0: W, N, S.  Int 1: N, S, E.
        Spawn at cell [0] with probability SPAWN_PROB if cell [0] is empty.
        """
        spawn_points: List[Lane] = [
            self.intersections[0].in_lanes[WEST],
            self.intersections[0].in_lanes[NORTH],
            self.intersections[0].in_lanes[SOUTH],
            self.intersections[1].in_lanes[NORTH],
            self.intersections[1].in_lanes[SOUTH],
            self.intersections[1].in_lanes[EAST],
        ]
        for lane in spawn_points:
            if lane.cells[0] is None and self.rng.random() < SPAWN_PROB:
                lane.cells[0] = Car(car_id=self._next_car_id)
                self._next_car_id += 1

    # ======================================================================
    # Step 4: Waiting flags
    # ======================================================================

    def _update_waiting(self) -> None:
        """Set waiting=True if the car cannot move: red light, blocked exit,
        or car ahead. Stopped count feeds RL reward: reward = -stopped_cars.
        """
        for ix in self.intersections:
            for d in DIRECTIONS:
                lane = ix.in_lanes[d]
                green = ix.is_green(d)
                for i, car in enumerate(lane.cells):
                    if car is None:
                        continue
                    if i == LANE_LENGTH - 1:
                        car.waiting = (
                            not green
                            or self._stop_line_blocked(ix, d)
                        )
                    elif lane.cells[i + 1] is not None:
                        car.waiting = True
                    else:
                        car.waiting = False

            for d in DIRECTIONS:
                lane = ix.out_lanes[d]
                for i, car in enumerate(lane.cells):
                    if car is None:
                        continue
                    if i == LANE_LENGTH - 1:
                        car.waiting = False
                    elif lane.cells[i + 1] is not None:
                        car.waiting = True
                    else:
                        car.waiting = False

        self._update_waiting_link(
            self.link_lane,
            self.intersections[1].in_lanes[WEST],
        )
        self._update_waiting_link(
            self.reverse_link_lane,
            self.intersections[0].in_lanes[EAST],
        )

    @staticmethod
    def _update_waiting_link(lane: Lane, target_in_lane: Lane) -> None:
        """Update waiting flags on a link lane."""
        for i, car in enumerate(lane.cells):
            if car is None:
                continue
            if i == LANE_LENGTH - 1:
                car.waiting = target_in_lane.cells[0] is not None
            elif lane.cells[i + 1] is not None:
                car.waiting = True
            else:
                car.waiting = False

    def _stop_line_blocked(self, ix: Intersection, from_dir: str) -> bool:
        """True if exit cell 0 of target lane is occupied."""
        target = self._get_target_lane(ix, from_dir)
        if target is None:
            return True
        return target.cells[0] is not None

    # ======================================================================
    # Observations and rewards (RL)
    # ======================================================================

    def get_observation(self, agent_id: int) -> np.ndarray:
        """Observation for one intersection: [N, S, E, W] incoming car counts.

        Returns
        -------
        np.ndarray, shape (4,), dtype float32
        """
        ix = self.intersections[agent_id]
        return np.array(
            [ix.in_lanes[d].count_cars() for d in DIRECTIONS],
            dtype=np.float32,
        )

    def get_stopped_count(self, agent_id: int) -> int:
        """Number of waiting cars at this intersection (reward term)."""
        ix = self.intersections[agent_id]
        return sum(ix.in_lanes[d].count_waiting() for d in DIRECTIONS)

    # ======================================================================
    # Rendering (pygame)
    # ======================================================================

    def get_render_state(self) -> dict:
        """Full simulation state as plain dict for pygame (traffic_env.py).

        Keys: step, intersections, link_lane, reverse_link_lane.
        """
        data: dict = {
            "step": self.step_count,
            "intersections": [],
            "link_lane": self._lane_render(self.link_lane),
            "reverse_link_lane": self._lane_render(self.reverse_link_lane),
        }
        for ix in self.intersections:
            ix_data = {
                "phase": ix.phase,
                "in_lanes": {
                    d: self._lane_render(ix.in_lanes[d]) for d in DIRECTIONS
                },
                "out_lanes": {
                    d: self._lane_render(ix.out_lanes[d]) for d in DIRECTIONS
                },
            }
            data["intersections"].append(ix_data)
        return data

    @staticmethod
    def _lane_render(lane: Lane) -> List[Optional[dict]]:
        """Serialize one lane to a list of car dicts for the renderer."""
        result = []
        for car in lane.cells:
            if car is None:
                result.append(None)
            else:
                result.append({"id": car.car_id, "waiting": car.waiting})
        return result
