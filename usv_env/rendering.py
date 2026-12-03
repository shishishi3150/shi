from __future__ import annotations

import importlib
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import rotate
from .types import ShipState

SURFACE_COLOR = (35, 112, 210)
SURFACE_OUTLINE = (13, 55, 120)
SUBMARINE_COLOR = (0, 145, 129)
SUBMARINE_OUTLINE = (0, 78, 73)
REFERENCE_COLOR = (210, 48, 48)
REFERENCE_OUTLINE = (115, 23, 28)
REEF_FILL = (208, 214, 222)
REEF_OUTLINE = (96, 105, 117)
WORLD_BACKGROUND_FILL = (255, 255, 255)
GRID_LINE_COLOR = (226, 226, 226)
AXIS_LINE_COLOR = (98, 98, 98)
AXIS_TEXT_COLOR = (70, 70, 70)
GRID_STEP_METERS = 5.0


@dataclass
class RenderFrame:
    world_size: np.ndarray
    reefs: list[dict]
    surface: list[ShipState]
    submarines: list[ShipState]
    active: np.ndarray
    surface_size: tuple[float, float]
    submarine_size: tuple[float, float]
    reference: ShipState
    reference_goal: np.ndarray
    ring_radii: dict[str, float]
    ring_valid: dict[str, bool]
    hold_seconds: float
    required_hold_seconds: float
    terminal_reason: str
    time_seconds: float


def axis_tick_values(limit: float, step: float = GRID_STEP_METERS) -> list[float]:
    if not np.isfinite(limit) or not np.isfinite(step) or step <= 0.0:
        return []
    count = int(math.floor(max(0.0, float(limit)) / float(step)))
    return [float(index) * float(step) for index in range(count + 1)]


def submarine_world_ellipse_points(
    state: ShipState,
    semi_major: float,
    semi_minor: float,
    point_count: int = 72,
) -> list[np.ndarray]:
    major = float(semi_major) * 1.05
    minor = float(semi_minor) * 0.72
    points = []
    for theta in np.linspace(0.0, 2.0 * math.pi, point_count, endpoint=False):
        local = np.array([major * math.cos(theta), minor * math.sin(theta)], dtype=np.float32)
        points.append(state.pos + rotate(local, state.heading))
    return points


class Renderer:
    """Interactive pygame renderer.

    Importing this module is headless-safe. Pygame is imported and initialized only
    when callers explicitly construct ``Renderer``.
    """

    def __init__(
        self,
        world_size: np.ndarray,
        window_size: tuple[int, int] = (1200, 800),
        fps: int = 45,
        trail_length: int = 90,
        meters_per_pixel: str | float = "auto",
        friendly_trails: bool = True,
    ) -> None:
        pygame = importlib.import_module("pygame")
        pygame.init()
        self.pygame = pygame
        try:
            self.gfxdraw = importlib.import_module("pygame.gfxdraw")
        except ImportError:
            self.gfxdraw = None

        self.world_size = np.asarray(world_size, dtype=np.float32)
        if self.world_size.shape != (2,) or not np.all(np.isfinite(self.world_size)):
            raise ValueError("world_size must be a finite 2-vector")
        if np.any(self.world_size <= 0.0):
            raise ValueError("world_size must be positive")

        self.window_size = tuple(int(value) for value in window_size)
        self.fps = int(fps)
        self.trail_length = int(trail_length)
        self.friendly_trails = friendly_trails
        self.screen = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption("USV + AUV formation")
        self.clock = pygame.time.Clock()
        self.axis_font = pygame.font.Font(None, 18)
        self.axis_title_font = pygame.font.Font(None, 20)
        self.status_font = pygame.font.Font(None, 22)
        self._closed = False

        if str(meters_per_pixel) == "auto":
            self.scale = min(
                self.window_size[0] / self.world_size[0],
                self.window_size[1] / self.world_size[1],
            ) * 0.92
        else:
            meters = float(meters_per_pixel)
            if not math.isfinite(meters) or meters <= 0.0:
                raise ValueError("meters_per_pixel must be positive or 'auto'")
            self.scale = 1.0 / meters
        self.offset = np.array(
            [
                (self.window_size[0] - self.world_size[0] * self.scale) * 0.5,
                (self.window_size[1] - self.world_size[1] * self.scale) * 0.5,
            ],
            dtype=np.float32,
        )
        self.trails: list[deque[np.ndarray]] = []
        self.reference_trail = deque(maxlen=self.trail_length)

    def reset_trails(self) -> None:
        self.trails = []
        self.reference_trail.clear()

    def pump_events(self) -> bool:
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                return False
            if event.type == self.pygame.KEYDOWN and event.key == self.pygame.K_ESCAPE:
                return False
        return True

    def world_to_screen(self, pos: np.ndarray) -> tuple[int, int]:
        value = np.asarray(pos, dtype=np.float32)
        x = self.offset[0] + value[0] * self.scale
        y = self.offset[1] + (self.world_size[1] - value[1]) * self.scale
        return int(round(float(x))), int(round(float(y)))

    def render(self, frame: RenderFrame) -> None:
        if self._closed:
            raise RuntimeError("cannot render after Renderer.close()")

        pygame = self.pygame
        states = frame.surface + frame.submarines
        if len(self.trails) != len(states):
            self.trails = [deque(maxlen=self.trail_length) for _ in states]
        self.screen.fill(WORLD_BACKGROUND_FILL)
        world_rect = pygame.Rect(int(self.offset[0]), int(self.offset[1]),
                                 round(frame.world_size[0] * self.scale), round(frame.world_size[1] * self.scale))
        self._draw_grid_and_axes(frame, world_rect)
        pygame.draw.rect(self.screen, AXIS_LINE_COLOR, world_rect, width=2)

        for reef in frame.reefs:
            point = self.world_to_screen(reef["center"])
            radius = self._length(reef["radius"])
            pygame.draw.circle(self.screen, REEF_FILL, point, radius)
            pygame.draw.circle(self.screen, REEF_OUTLINE, point, radius, width=2)
            label = self.axis_font.render(f'Reef {reef["name"].removeprefix("R")}', True, AXIS_TEXT_COLOR)
            self.screen.blit(label, label.get_rect(center=point))

        goal = self.world_to_screen(frame.reference_goal)
        self._draw_cross(goal, REFERENCE_COLOR, 6)
        goal_label = self.axis_font.render("Goal", True, REFERENCE_OUTLINE)
        self.screen.blit(goal_label, goal_label.get_rect(midbottom=(goal[0], goal[1] - 9)))
        reference = self.world_to_screen(frame.reference.pos)
        self.reference_trail.append(reference)
        if len(self.reference_trail) > 1:
            pygame.draw.lines(self.screen, REFERENCE_COLOR, False, list(self.reference_trail), width=1)
        colors = {"usv": SURFACE_COLOR, "auv": SUBMARINE_COLOR}
        for role, radius in frame.ring_radii.items():
            pygame.draw.circle(self.screen, colors[role], reference, self._length(radius),
                               width=2 if frame.ring_valid[role] else 1)
        self._draw_ship(frame.reference, REFERENCE_COLOR, REFERENCE_OUTLINE, *frame.surface_size)
        legend = (
            f"t = {frame.time_seconds:.2f} s",
            f"USV ring {frame.ring_radii['usv']:.2f} m",
            f"AUV ring {frame.ring_radii['auv']:.2f} m",
            f"Joint hold {frame.hold_seconds:.2f} / {frame.required_hold_seconds:g} s",
        )
        if frame.terminal_reason:
            legend += (frame.terminal_reason.replace("_", " ").capitalize(),)
        for line, label in enumerate(legend):
            color = (AXIS_TEXT_COLOR, SURFACE_OUTLINE, SUBMARINE_OUTLINE, AXIS_TEXT_COLOR)[min(line, 3)]
            text = self.status_font.render(label, True, color)
            self.screen.blit(text, (world_rect.left + 13, world_rect.top + 13 + line * 21))

        for i, (ship, trail, active) in enumerate(zip(states, self.trails, frame.active)):
            if not active:
                continue
            if self.friendly_trails:
                trail.append(ship.pos.copy())
            surface = i < len(frame.surface)
            color = SURFACE_COLOR if surface else SUBMARINE_COLOR
            outline = SURFACE_OUTLINE if surface else SUBMARINE_OUTLINE
            if len(trail) > 1:
                pygame.draw.lines(self.screen, color, False, [self.world_to_screen(p) for p in trail], width=1)
            if surface:
                self._draw_ship(ship, color, outline, *frame.surface_size)
                label = f"X{i + 1}"
            else:
                self._draw_submarine(ship, *frame.submarine_size)
                label = f"Y{i - len(frame.surface) + 1}"
            self._draw_entity_label(ship, label, outline)
        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.pygame.display.quit()
        self.pygame.quit()

    def _length(self, meters: float) -> int:
        return max(1, int(round(float(meters) * self.scale)))

    def _draw_cross(self, center: tuple[int, int], color: tuple[int, int, int], radius: int) -> None:
        self.pygame.draw.line(
            self.screen,
            color,
            (center[0] - radius, center[1]),
            (center[0] + radius, center[1]),
            width=2,
        )
        self.pygame.draw.line(
            self.screen,
            color,
            (center[0], center[1] - radius),
            (center[0], center[1] + radius),
            width=2,
        )

    def _draw_entity_label(
        self,
        state: ShipState,
        label_text: str,
        color: tuple[int, int, int],
    ) -> None:
        point = self.world_to_screen(state.pos)
        label = self.axis_font.render(label_text, True, color)
        self.screen.blit(label, label.get_rect(midbottom=(point[0], point[1] - 8)))

    def _draw_grid_and_axes(self, frame: RenderFrame, world_rect) -> None:
        grid_step = 1.0 if float(np.max(frame.world_size)) <= 15.0 else GRID_STEP_METERS
        x_ticks = axis_tick_values(float(frame.world_size[0]), grid_step)
        y_ticks = axis_tick_values(float(frame.world_size[1]), grid_step)
        previous_clip = self.screen.get_clip()
        self.screen.set_clip(world_rect)
        for x_value in x_ticks:
            start = self.world_to_screen(np.array([x_value, 0.0], dtype=np.float32))
            end = self.world_to_screen(
                np.array([x_value, float(frame.world_size[1])], dtype=np.float32)
            )
            self.pygame.draw.line(self.screen, GRID_LINE_COLOR, start, end, width=1)
        for y_value in y_ticks:
            start = self.world_to_screen(np.array([0.0, y_value], dtype=np.float32))
            end = self.world_to_screen(
                np.array([float(frame.world_size[0]), y_value], dtype=np.float32)
            )
            self.pygame.draw.line(self.screen, GRID_LINE_COLOR, start, end, width=1)
        self.screen.set_clip(previous_clip)

        for x_value in x_ticks:
            screen_x, _ = self.world_to_screen(np.array([x_value, 0.0], dtype=np.float32))
            label = self.axis_font.render(f"{x_value:.0f}", True, AXIS_TEXT_COLOR)
            self.screen.blit(label, label.get_rect(midtop=(screen_x, world_rect.bottom + 3)))
        for y_value in y_ticks:
            _, screen_y = self.world_to_screen(np.array([0.0, y_value], dtype=np.float32))
            label = self.axis_font.render(f"{y_value:.0f}", True, AXIS_TEXT_COLOR)
            self.screen.blit(label, label.get_rect(midright=(world_rect.left - 6, screen_y)))

        x_title = self.axis_title_font.render("X (m)", True, AXIS_TEXT_COLOR)
        self.screen.blit(x_title, x_title.get_rect(midtop=(world_rect.centerx, world_rect.bottom + 17)))
        y_title = self.pygame.transform.rotate(
            self.axis_title_font.render("Y (m)", True, AXIS_TEXT_COLOR),
            90,
        )
        self.screen.blit(y_title, y_title.get_rect(midleft=(4, world_rect.centery)))

    def _draw_ship(
        self,
        state: ShipState,
        fill: tuple[int, int, int],
        outline: tuple[int, int, int],
        semi_major: float,
        semi_minor: float,
    ) -> None:
        points = self._ship_polygon(state, semi_major, semi_minor)
        self._draw_smooth_polygon(points, fill, outline, width=2)
        nose_vector = (
            np.array([math.cos(state.heading), math.sin(state.heading)], dtype=np.float32)
            * float(semi_major)
            * 1.15
        )
        nose = self.world_to_screen(state.pos + nose_vector)
        center = self.world_to_screen(state.pos)
        self.pygame.draw.aaline(self.screen, outline, center, nose)

    def _draw_submarine(
        self,
        state: ShipState,
        semi_major: float,
        semi_minor: float,
    ) -> None:
        points = [
            self.world_to_screen(point)
            for point in submarine_world_ellipse_points(state, semi_major, semi_minor)
        ]
        self._draw_smooth_polygon(
            points,
            SUBMARINE_COLOR,
            SUBMARINE_OUTLINE,
            width=2,
        )
        nose_vector = (
            np.array([math.cos(state.heading), math.sin(state.heading)], dtype=np.float32)
            * float(semi_major)
        )
        nose = self.world_to_screen(state.pos + nose_vector)
        center = self.world_to_screen(state.pos)
        self.pygame.draw.aaline(self.screen, SUBMARINE_OUTLINE, center, nose)

    def _draw_smooth_polygon(
        self,
        points: list[tuple[int, int]],
        fill: tuple[int, int, int],
        outline: tuple[int, int, int],
        width: int,
    ) -> None:
        if self.gfxdraw is not None:
            try:
                self.gfxdraw.filled_polygon(self.screen, points, fill)
                self.gfxdraw.aapolygon(self.screen, points, outline)
                self.pygame.draw.aalines(self.screen, outline, True, points)
                return
            except (TypeError, ValueError):
                pass
        self.pygame.draw.polygon(self.screen, fill, points)
        self.pygame.draw.polygon(self.screen, outline, points, width=width)

    def _ship_polygon(
        self,
        state: ShipState,
        semi_major: float,
        semi_minor: float,
    ) -> list[tuple[int, int]]:
        major = float(semi_major)
        minor = float(semi_minor)
        left_cut = -0.75 * major
        right_cut = 0.75 * major
        points: list[np.ndarray] = []
        left_theta = math.acos(left_cut / major)
        right_theta = math.acos(right_cut / major)
        for theta in np.linspace(left_theta, right_theta, 14):
            points.append(
                np.array([major * math.cos(theta), minor * math.sin(theta)], dtype=np.float32)
            )
        points.append(np.array([major * 1.28, 0.0], dtype=np.float32))
        for theta in np.linspace(-right_theta, -left_theta, 14):
            points.append(
                np.array([major * math.cos(theta), minor * math.sin(theta)], dtype=np.float32)
            )
        world_points = [state.pos + rotate(point, state.heading) for point in points]
        return [self.world_to_screen(point) for point in world_points]
