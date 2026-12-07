"""2D Capybara Robot Kinematics, Obstacles, and Progressive Missions for Session 4."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


ARENA_W = 800.0   # pixels (8.0 m @ 100 px/m)
ARENA_H = 520.0   # pixels (5.2 m @ 100 px/m)
PX_PER_M = 100.0
ROBOT_RADIUS = 26.0


@dataclass(frozen=True)
class Obstacle:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    color: str = "#5A4634"


@dataclass(frozen=True)
class Mission:
    mission_id: str
    title: str
    description: str
    hint: str
    start_x: float
    start_y: float
    start_angle_deg: float  # 0 = East (right), 90 = South (down) in canvas coords, -90 = North (up)
    goal_x: float
    goal_y: float
    goal_radius: float
    obstacles: Tuple[Obstacle, ...] = ()
    is_sandbox: bool = False


MISSIONS: List[Mission] = [
    Mission(
        mission_id="M1_RETA",
        title="Missão 1 — Primeira Reta",
        description="Leve a Capivara Robô em linha reta até a Zona de Recarga Dourada.",
        hint='Dica: "Move forward at 60 percent speed for 4 seconds."',
        start_x=130.0,
        start_y=260.0,
        start_angle_deg=0.0,
        goal_x=650.0,
        goal_y=260.0,
        goal_radius=44.0,
        obstacles=(),
    ),
    Mission(
        mission_id="M2_ESQUERDA",
        title="Missão 2 — Curva à Esquerda",
        description="Avance, vire 90° à esquerda e alcance o alvo no topo do mapa.",
        hint='Dica: "Move forward at 60 percent for 3 seconds." -> "Turn left at 50 percent for 2 seconds." -> "Move forward..."',
        start_x=140.0,
        start_y=400.0,
        start_angle_deg=0.0,
        goal_x=520.0,
        goal_y=110.0,
        goal_radius=44.0,
        obstacles=(
            Obstacle(270, 120, 390, 290, "Canteiro", "#3A5F3D"),
        ),
    ),
    Mission(
        mission_id="M3_DIREITA_RUN",
        title="Missão 3 — Direita + Sprint (RUN)",
        description="Vire à direita contornando o obstáculo e use RUN para atingir a base inferior.",
        hint='Dica: "Move forward..." -> "Turn right at 50 percent for 2 seconds." -> "Run forward for 2 seconds."',
        start_x=140.0,
        start_y=120.0,
        start_angle_deg=0.0,
        goal_x=540.0,
        goal_y=410.0,
        goal_radius=44.0,
        obstacles=(
            Obstacle(250, 220, 410, 350, "Caixa UFV", "#6E4B3A"),
        ),
    ),
    Mission(
        mission_id="M4_RE",
        title="Missão 4 — Estacionamento de Ré (BWD)",
        description="Estacione a Capivara de ré na baia de recarga atrás dela!",
        hint='Dica: "Move backward at 50 percent speed for 4 seconds."',
        start_x=580.0,
        start_y=260.0,
        start_angle_deg=0.0,
        goal_x=180.0,
        goal_y=260.0,
        goal_radius=44.0,
        obstacles=(
            Obstacle(110, 165, 250, 185, "Guia", "#4A5568"),
            Obstacle(110, 335, 250, 355, "Guia", "#4A5568"),
        ),
    ),
    Mission(
        mission_id="M5_SLALOM",
        title="Missão 5 — Slalom Campus UFV",
        description="Navegue entre os dois obstáculos até a lagoa de recarga no canto oposto.",
        hint='Dica: combine FWD, LEFT, RIGHT e RUN sem colidir!',
        start_x=110.0,
        start_y=410.0,
        start_angle_deg=0.0,
        goal_x=680.0,
        goal_y=115.0,
        goal_radius=46.0,
        obstacles=(
            Obstacle(260, 230, 340, 450, "Muro A", "#5B4A3F"),
            Obstacle(480, 70, 560, 290, "Muro B", "#5B4A3F"),
        ),
    ),
    Mission(
        mission_id="M6_SANDBOX",
        title="Missão 6 — Arena Livre (Sandbox & OOD)",
        description="Espaço aberto para testar comandos livres, ruído de fala e o botão de pânico KEY[1].",
        hint='Dica: teste comandos naturais variados, português (traduzir ou OOD) e KEY[1]!',
        start_x=400.0,
        start_y=260.0,
        start_angle_deg=0.0,
        goal_x=690.0,
        goal_y=110.0,
        goal_radius=44.0,
        obstacles=(),
        is_sandbox=True,
    ),
]


@dataclass
class ActiveMotion:
    action: str
    intensity: int
    duration_s: float
    remaining_s: float
    linear_px_s: float
    angular_deg_s: float


@dataclass
class RobotSimState:
    mission: Mission
    x: float = 0.0
    y: float = 0.0
    angle_deg: float = 0.0
    trail: List[Tuple[float, float]] = field(default_factory=list)
    active_motion: Optional[ActiveMotion] = None
    motion_queue: List[ActiveMotion] = field(default_factory=list)
    goal_reached: bool = False
    goal_reached_time_s: Optional[float] = None
    panic_halted: bool = False
    collisions: int = 0
    distance_traveled_px: float = 0.0
    elapsed_s: float = 0.0
    commands_executed: int = 0
    _colliding_now: bool = False

    def __post_init__(self) -> None:
        self.reset(self.mission)

    def reset(self, mission: Optional[Mission] = None) -> None:
        if mission is not None:
            self.mission = mission
        self.x = self.mission.start_x
        self.y = self.mission.start_y
        self.angle_deg = self.mission.start_angle_deg
        self.trail = [(self.x, self.y)]
        self.active_motion = None
        self.motion_queue = []
        self.goal_reached = False
        self.goal_reached_time_s = None
        self.panic_halted = False
        self.collisions = 0
        self.distance_traveled_px = 0.0
        self.elapsed_s = 0.0
        self.commands_executed = 0
        self._colliding_now = False

    def dist_to_goal_m(self) -> float:
        dx = self.x - self.mission.goal_x
        dy = self.y - self.mission.goal_y
        return math.hypot(dx, dy) / PX_PER_M

    def pose_dict(self) -> dict:
        return {
            "x_m": round(self.x / PX_PER_M, 3),
            "y_m": round(self.y / PX_PER_M, 3),
            "angle_deg": round(self.angle_deg % 360.0, 1),
        }

    def apply_command(self, action: str, intensity: int, duration_s: float, queue_if_busy: bool = True) -> None:
        """Execute a parsed robotic command (queues in series if moving, STOP halts immediately)."""
        if self.panic_halted:
            return
        self.commands_executed += 1
        act = (action or "STOP").upper()
        inten = max(0, min(100, int(intensity)))
        dur = max(0.0, min(15.0, float(duration_s)))

        if act == "STOP" or dur <= 0.0:
            self.active_motion = None
            self.motion_queue.clear()
            return

        lin = 0.0
        ang = 0.0
        if act == "FWD":
            lin = (inten / 100.0) * 140.0  # up to 1.4 m/s
        elif act == "BWD":
            lin = -(inten / 100.0) * 120.0  # up to 1.2 m/s reverse
        elif act == "RUN":
            lin = 185.0  # 1.85 m/s sprint
        elif act == "LEFT":
            # In canvas coords (y down), counter-clockwise (left turn) is negative angle!
            ang = -(inten / 100.0) * 90.0  # LEFT|50|2 -> -90 deg exact!
        elif act == "RIGHT":
            ang = (inten / 100.0) * 90.0   # RIGHT|50|2 -> +90 deg exact!

        motion = ActiveMotion(
            action=act,
            intensity=inten,
            duration_s=dur,
            remaining_s=dur,
            linear_px_s=lin,
            angular_deg_s=ang,
        )
        if queue_if_busy and self.active_motion is not None:
            self.motion_queue.append(motion)
        else:
            self.motion_queue.clear()
            self.active_motion = motion

    def trigger_panic(self) -> None:
        self.panic_halted = True
        self.active_motion = None
        self.motion_queue.clear()

    def _hits_obstacle(self, nx: float, ny: float) -> bool:
        if nx < ROBOT_RADIUS or nx > ARENA_W - ROBOT_RADIUS:
            return True
        if ny < ROBOT_RADIUS or ny > ARENA_H - ROBOT_RADIUS:
            return True
        for obs in self.mission.obstacles:
            cx = max(obs.x1, min(nx, obs.x2))
            cy = max(obs.y1, min(ny, obs.y2))
            if math.hypot(nx - cx, ny - cy) < ROBOT_RADIUS:
                return True
        return False

    def step(self, dt: float) -> bool:
        """Advance physics by dt seconds. Returns True on the exact frame goal is reached."""
        if not self.goal_reached and not self.panic_halted:
            self.elapsed_s += dt

        if self.panic_halted:
            return False

        if self.active_motion is None and self.motion_queue:
            self.active_motion = self.motion_queue.pop(0)

        if self.active_motion is None:
            return False

        step_dt = min(dt, self.active_motion.remaining_s)
        self.active_motion.remaining_s -= step_dt

        # Rotate
        if abs(self.active_motion.angular_deg_s) > 1e-6:
            self.angle_deg = (self.angle_deg + self.active_motion.angular_deg_s * step_dt) % 360.0

        # Translate
        if abs(self.active_motion.linear_px_s) > 1e-6:
            rad = math.radians(self.angle_deg)
            nx = self.x + math.cos(rad) * self.active_motion.linear_px_s * step_dt
            ny = self.y + math.sin(rad) * self.active_motion.linear_px_s * step_dt
            if not self._hits_obstacle(nx, ny):
                self.distance_traveled_px += math.hypot(nx - self.x, ny - self.y)
                self.x = nx
                self.y = ny
                self._colliding_now = False
                if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) >= 6.0:
                    self.trail.append((self.x, self.y))
                    if len(self.trail) > 600:
                        self.trail.pop(0)
            else:
                if not self._colliding_now:
                    self.collisions += 1
                    self._colliding_now = True

        if self.active_motion.remaining_s <= 1e-4:
            self.active_motion = self.motion_queue.pop(0) if self.motion_queue else None

        # Goal detection
        just_won = False
        if not self.goal_reached:
            dist_px = math.hypot(self.x - self.mission.goal_x, self.y - self.mission.goal_y)
            if dist_px <= self.mission.goal_radius:
                self.goal_reached = True
                self.goal_reached_time_s = round(self.elapsed_s, 2)
                self.active_motion = None
                self.motion_queue.clear()
                just_won = True
        return just_won
