"""Real-time visual effects engine with person-mask background/foreground layering."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np


def create_glossy_heart_sprite(size: int = 128) -> np.ndarray:
    """Procedurally generate a glossy 3D red heart BGRA sprite."""
    coords = np.linspace(-1.25, 1.25, size, dtype=np.float32)
    xx, yy_down = np.meshgrid(coords, coords)
    # Flip y so positive y points upward, shifted slightly so the heart sits centered.
    yy = -yy_down + 0.22

    # Implicit plump heart SDF: x^2 + (1.25*y - sqrt(|x|))^2 <= 1
    sdf = xx * xx + (1.25 * yy - np.sqrt(np.abs(xx) + 1e-6)) ** 2 - 1.0

    # Smooth anti-aliased alpha edge
    edge_width = 3.2 / size * 2.5
    alpha = np.clip(0.5 - sdf / edge_width, 0.0, 1.0)

    # Pseudo-3D dome height & surface normals for glossy shading
    dome = np.sqrt(np.clip(-sdf, 0.0, 1.0))
    gy, gx = np.gradient(dome)
    nx = -gx * 8.0
    ny = gy * 8.0
    nz = np.ones_like(dome)
    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm_len
    ny /= norm_len
    nz /= norm_len

    # Key light from upper-left-front
    lx, ly, lz = -0.45, 0.55, 0.70
    diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)

    # Half-vector specular for glossy highlight
    hx, hy, hz = -0.24, 0.30, 0.92
    h_len = math.sqrt(hx * hx + hy * hy + hz * hz)
    spec_dot = np.clip((nx * hx + ny * hy + nz * hz) / h_len, 0.0, 1.0)
    specular = spec_dot ** 28

    # Extra crisp specular lobe highlight on upper-left & subtle upper-right
    lobe_left = np.exp(-(((xx + 0.42) / 0.24) ** 2 + ((yy - 0.52) / 0.16) ** 2) * 2.2)
    lobe_right = np.exp(-(((xx - 0.42) / 0.20) ** 2 + ((yy - 0.54) / 0.14) ** 2) * 2.6) * 0.35
    gloss = np.clip(specular * 0.75 + lobe_left * 0.65 + lobe_right, 0.0, 1.0)

    # Rich crimson-to-bright-red base shading (BGR order)
    rim = (1.0 - np.clip(dome * 1.35, 0.0, 1.0)) * 0.25
    b = 38.0 + 45.0 * diffuse + 215.0 * gloss + 35.0 * rim
    g = 18.0 + 42.0 * diffuse + 225.0 * gloss + 15.0 * rim
    r = 155.0 + 100.0 * np.clip(diffuse * 0.8 + dome * 0.45, 0.0, 1.0) + 90.0 * gloss

    bgra = np.zeros((size, size, 4), dtype=np.uint8)
    bgra[..., 0] = np.clip(b, 0, 255).astype(np.uint8)
    bgra[..., 1] = np.clip(g, 0, 255).astype(np.uint8)
    bgra[..., 2] = np.clip(r, 0, 255).astype(np.uint8)
    bgra[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return bgra


def _blend_bgra_sprite(
    canvas: np.ndarray,
    sprite_bgr_f: np.ndarray,
    sprite_alpha_f: np.ndarray,
    cx: int,
    cy: int,
    opacity: float = 1.0,
) -> None:
    """Alpha-blend a pre-resized sprite centered at (cx, cy) onto BGR canvas."""
    if opacity <= 0.01:
        return

    target_h, target_w = sprite_bgr_f.shape[:2]
    ch, cw = canvas.shape[:2]
    x1 = cx - target_w // 2
    y1 = cy - target_h // 2
    x2 = x1 + target_w
    y2 = y1 + target_h

    if x2 <= 0 or y2 <= 0 or x1 >= cw or y1 >= ch:
        return

    sx1 = max(0, -x1)
    sy1 = max(0, -y1)
    sx2 = target_w - max(0, x2 - cw)
    sy2 = target_h - max(0, y2 - ch)

    dx1 = max(0, x1)
    dy1 = max(0, y1)
    dx2 = min(cw, x2)
    dy2 = min(ch, y2)

    if dx2 <= dx1 or dy2 <= dy1:
        return

    alpha = sprite_alpha_f[sy1:sy2, sx1:sx2]
    if opacity < 0.999:
        alpha = alpha * float(opacity)
    fg_patch = sprite_bgr_f[sy1:sy2, sx1:sx2]
    roi = canvas[dy1:dy2, dx1:dx2].astype(np.float32)
    roi += (fg_patch - roi) * alpha
    canvas[dy1:dy2, dx1:dx2] = np.clip(roi, 0, 255).astype(np.uint8)


class RainEffect:
    """Stormy color grade with dual-layer angled rain streaks and occasional lightning."""

    DURATION = 6.0

    def __init__(self) -> None:
        self.remaining = 0.0
        self.age = 0.0
        self._flash = 0.0
        self._next_flash = 1.4
        self._drops_bg: list[list[float]] = []
        self._drops_fg: list[list[float]] = []
        self._initialized_dims: tuple[int, int] | None = None

    @property
    def active(self) -> bool:
        return self.remaining > 0.0

    def trigger(self) -> None:
        if self.remaining <= 0.0:
            self.age = 0.0
            self._next_flash = random.uniform(0.9, 2.2)
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0
        self._flash = 0.0

    def _ensure_drops(self, w: int, h: int) -> None:
        if self._initialized_dims == (w, h) and self._drops_bg:
            return
        self._initialized_dims = (w, h)
        self._drops_bg = [
            [
                random.uniform(-0.1 * w, 1.1 * w),
                random.uniform(0, h),
                random.uniform(620, 960),
                random.uniform(18, 34),
                random.randint(150, 215),
            ]
            for _ in range(140)
        ]
        self._drops_fg = [
            [
                random.uniform(-0.1 * w, 1.1 * w),
                random.uniform(0, h),
                random.uniform(950, 1400),
                random.uniform(28, 48),
                random.randint(205, 255),
            ]
            for _ in range(60)
        ]

    def _step_drops(self, drops: list[list[float]], dt: float, w: int, h: int) -> None:
        angle_tan = 0.18
        for d in drops:
            speed = d[2]
            d[1] += speed * dt
            d[0] -= speed * angle_tan * dt
            if d[1] - d[3] > h or d[0] < -0.15 * w:
                d[1] = random.uniform(-60.0, -10.0)
                d[0] = random.uniform(0.0, 1.15 * w)

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        if not self.active:
            return
        self._ensure_drops(frame_w, frame_h)
        self.remaining = max(0.0, self.remaining - dt)
        self.age += dt

        self._step_drops(self._drops_bg, dt, frame_w, frame_h)
        self._step_drops(self._drops_fg, dt, frame_w, frame_h)

        self._flash = max(0.0, self._flash - dt * 3.8)
        self._next_flash -= dt
        if self._next_flash <= 0.0:
            self._flash = random.uniform(0.35, 0.75)
            self._next_flash = random.uniform(1.6, 3.6)

    def strength(self) -> float:
        if not self.active:
            return 0.0
        fade_in = min(1.0, self.age / 0.4)
        fade_out = min(1.0, self.remaining / 0.7)
        return fade_in * fade_out

    def draw_layer(self, canvas: np.ndarray, foreground: bool) -> None:
        s = self.strength()
        if s <= 0.01:
            return
        drops = self._drops_fg if foreground else self._drops_bg
        thickness = 2 if foreground else 1
        angle_tan = 0.18
        overlay = canvas.copy()
        for x, y, _, length, brightness in drops:
            x1 = int(x)
            y1 = int(y)
            x2 = int(x + length * angle_tan)
            y2 = int(y - length)
            b = int(min(255, brightness * (0.85 + 0.15 * s)))
            color = (b, int(b * 0.94), int(b * 0.88))
            cv2.line(overlay, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        alpha = (0.55 if foreground else 0.40) * s
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)


@dataclass
class _HeartParticle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    target_size: float
    age: float
    lifetime: float
    sway_amp: float
    sway_freq: float
    sway_phase: float
    is_anchor: bool = False


class HeartsEffect:
    """Floating glossy 3D red hearts spawning from heart-hand positions."""

    DURATION = 4.5

    def __init__(self) -> None:
        self._sprite = create_glossy_heart_sprite(128)
        self._sprite_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._particles: list[_HeartParticle] = []
        self.remaining = 0.0
        self.age = 0.0
        self._spawn_accum = 0.0
        self._last_centers: list[tuple[int, int]] = []

    def _get_cached_sprite(self, raw_size: int) -> tuple[np.ndarray, np.ndarray]:
        q_size = max(8, ((raw_size + 4) // 8) * 8)
        cached = self._sprite_cache.get(q_size)
        if cached is not None:
            return cached
        interp = cv2.INTER_AREA if q_size < self._sprite.shape[0] else cv2.INTER_LINEAR
        resized = cv2.resize(self._sprite, (q_size, q_size), interpolation=interp)
        bgr_f = resized[..., :3].astype(np.float32)
        alpha_f = resized[..., 3:4].astype(np.float32) / 255.0
        self._sprite_cache[q_size] = (bgr_f, alpha_f)
        return bgr_f, alpha_f

    @property
    def active(self) -> bool:
        return self.remaining > 0.0 or len(self._particles) > 0

    def trigger(self, centers: list[tuple[int, int]]) -> None:
        if not centers:
            return
        if self.remaining <= 0.0:
            self.age = 0.0
        self.remaining = self.DURATION
        self._last_centers = list(centers)

        for cx, cy in centers:
            # Big pulsing hero heart right inside the hands
            self._particles.append(
                _HeartParticle(
                    x=float(cx),
                    y=float(cy),
                    vx=random.uniform(-12.0, 12.0),
                    vy=random.uniform(-95.0, -65.0),
                    size=48.0,
                    target_size=random.uniform(96.0, 122.0),
                    age=0.0,
                    lifetime=random.uniform(1.6, 2.2),
                    sway_amp=random.uniform(10.0, 22.0),
                    sway_freq=random.uniform(2.2, 3.4),
                    sway_phase=random.uniform(0.0, math.tau),
                    is_anchor=True,
                )
            )
            # Burst of smaller floating hearts around the hands
            for _ in range(4):
                self._spawn_floating_heart(cx, cy)

        if len(self._particles) > 75:
            self._particles = self._particles[-75:]

    def _spawn_floating_heart(self, cx: int, cy: int) -> None:
        self._particles.append(
            _HeartParticle(
                x=float(cx) + random.uniform(-38.0, 38.0),
                y=float(cy) + random.uniform(-24.0, 18.0),
                vx=random.uniform(-35.0, 35.0),
                vy=random.uniform(-210.0, -110.0),
                size=random.uniform(22.0, 36.0),
                target_size=random.uniform(34.0, 74.0),
                age=0.0,
                lifetime=random.uniform(2.2, 3.6),
                sway_amp=random.uniform(16.0, 42.0),
                sway_freq=random.uniform(2.0, 4.2),
                sway_phase=random.uniform(0.0, math.tau),
                is_anchor=False,
            )
        )

    def clear(self) -> None:
        self.remaining = 0.0
        self._particles.clear()

    def update(self, dt: float) -> None:
        if self.remaining > 0.0:
            self.remaining = max(0.0, self.remaining - dt)
            self.age += dt
            if self.remaining > self.DURATION - 1.2 and self._last_centers:
                self._spawn_accum += dt
                while self._spawn_accum >= 0.14:
                    self._spawn_accum -= 0.14
                    for cx, cy in self._last_centers:
                        if len(self._particles) < 75:
                            self._spawn_floating_heart(cx, cy)

        alive: list[_HeartParticle] = []
        for p in self._particles:
            p.age += dt
            if p.age >= p.lifetime:
                continue
            p.x += (p.vx + math.cos(p.age * p.sway_freq + p.sway_phase) * p.sway_amp) * dt
            p.y += p.vy * dt
            p.vy *= 0.992
            grow_t = min(1.0, p.age / 0.25)
            p.size = p.size + (p.target_size - p.size) * min(1.0, dt * 8.0 * grow_t + 0.05)
            alive.append(p)
        self._particles = alive

    def glow_strength(self) -> float:
        if self.remaining <= 0.0:
            return 0.0
        return min(1.0, self.remaining / 0.8) * min(1.0, self.age / 0.3)

    def draw(self, canvas: np.ndarray) -> None:
        for p in self._particles:
            progress = p.age / p.lifetime
            fade_in = min(1.0, p.age / 0.18)
            fade_out = 1.0 if progress < 0.65 else max(0.0, (1.0 - progress) / 0.35)
            opacity = fade_in * fade_out
            pulse = 1.0 + (0.08 * math.sin(p.age * 7.5) if p.is_anchor else 0.0)
            bgr_f, alpha_f = self._get_cached_sprite(int(p.size * pulse))
            _blend_bgra_sprite(
                canvas,
                bgr_f,
                alpha_f,
                int(p.x),
                int(p.y),
                opacity=opacity,
            )


@dataclass
class _Rocket:
    x: float
    y: float
    vx: float
    vy: float
    target_y: float
    color: tuple[int, int, int]


@dataclass
class _Spark:
    x: float
    y: float
    prev_x: float
    prev_y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    age: float
    lifetime: float
    radius: int


FIREWORK_PALETTES: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((90, 220, 255), (200, 245, 255), (60, 170, 255)),      # Gold / Warm white
    ((255, 220, 70), (255, 130, 255), (255, 255, 230)),      # Cyan / Magenta
    ((100, 255, 150), (80, 240, 255), (220, 255, 220)),      # Lime / Cyan
    ((80, 130, 255), (140, 210, 255), (255, 235, 190)),      # Warm Orange / Gold
    ((210, 110, 255), (255, 180, 255), (255, 245, 255)),     # Violet / Glitter
)


class FireworksEffect:
    """Multi-colored rising rockets and particle bursts rendered behind people."""

    DURATION = 6.5

    def __init__(self) -> None:
        self.remaining = 0.0
        self.age = 0.0
        self._rockets: list[_Rocket] = []
        self._sparks: list[_Spark] = []
        self._spawn_timer = 0.0

    @property
    def active(self) -> bool:
        return self.remaining > 0.0 or len(self._rockets) > 0 or len(self._sparks) > 0

    def trigger(self) -> None:
        if self.remaining <= 0.0:
            self.age = 0.0
            self._spawn_timer = 0.0
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0
        self._rockets.clear()
        self._sparks.clear()

    def _spawn_rocket(self, w: int, h: int) -> None:
        palette = random.choice(FIREWORK_PALETTES)
        self._rockets.append(
            _Rocket(
                x=random.uniform(0.15 * w, 0.85 * w),
                y=float(h * random.uniform(0.75, 0.95)),
                vx=random.uniform(-45.0, 45.0),
                vy=random.uniform(-620.0, -470.0),
                target_y=random.uniform(0.14 * h, 0.48 * h),
                color=palette[0],
            )
        )

    def _explode(self, rocket: _Rocket) -> None:
        palette = random.choice(FIREWORK_PALETTES)
        num_sparks = random.randint(52, 76)
        base_speed = random.uniform(160.0, 290.0)
        for idx in range(num_sparks):
            angle = (idx / num_sparks) * math.tau + random.uniform(-0.08, 0.08)
            speed = base_speed * random.uniform(0.42, 1.08)
            color = random.choice(palette)
            self._sparks.append(
                _Spark(
                    x=rocket.x,
                    y=rocket.y,
                    prev_x=rocket.x,
                    prev_y=rocket.y,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    color=color,
                    age=0.0,
                    lifetime=random.uniform(1.0, 1.75),
                    radius=random.choice((2, 2, 3)),
                )
            )

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        if self.remaining > 0.0:
            self.remaining = max(0.0, self.remaining - dt)
            self.age += dt
            self._spawn_timer -= dt
            if self._spawn_timer <= 0.0:
                burst_count = 2 if len(self._rockets) == 0 else 1
                for _ in range(burst_count):
                    self._spawn_rocket(frame_w, frame_h)
                self._spawn_timer = random.uniform(0.32, 0.58)

        still_rising: list[_Rocket] = []
        for r in self._rockets:
            r.x += r.vx * dt
            r.y += r.vy * dt
            r.vy += 120.0 * dt
            if r.y <= r.target_y or r.vy >= -40.0:
                self._explode(r)
            else:
                still_rising.append(r)
        self._rockets = still_rising

        alive_sparks: list[_Spark] = []
        drag = math.exp(-1.6 * dt)
        for s in self._sparks:
            s.age += dt
            if s.age >= s.lifetime:
                continue
            s.prev_x = s.x
            s.prev_y = s.y
            s.vx *= drag
            s.vy = s.vy * drag + 165.0 * dt
            s.x += s.vx * dt
            s.y += s.vy * dt
            alive_sparks.append(s)
        self._sparks = alive_sparks

    def darken_strength(self) -> float:
        if not self.active:
            return 0.0
        fade_in = min(1.0, self.age / 0.35) if self.age > 0 else 1.0
        fade_out = 1.0 if self.remaining > 0.8 else max(
            0.0, max(self.remaining / 0.8, min(1.0, len(self._sparks) / 40.0))
        )
        return fade_in * fade_out

    def draw_background(self, bg_canvas: np.ndarray) -> None:
        if not self._rockets and not self._sparks:
            return

        h, w = bg_canvas.shape[:2]
        fx = np.zeros((h, w, 3), dtype=np.uint8)

        for r in self._rockets:
            p1 = (int(r.x), int(r.y))
            p2 = (int(r.x - r.vx * 0.03), int(r.y - r.vy * 0.03))
            cv2.line(fx, p1, p2, r.color, 3, cv2.LINE_AA)
            cv2.circle(fx, p1, 4, (255, 255, 255), -1, cv2.LINE_AA)

        for s in self._sparks:
            t = s.age / s.lifetime
            fade = max(0.0, 1.0 - t * t)
            twinkle = 1.0 if t < 0.55 or (int(s.age * 24) % 2 == 0) else 0.45
            intensity = fade * twinkle
            color = (
                int(s.color[0] * intensity),
                int(s.color[1] * intensity),
                int(s.color[2] * intensity),
            )
            p1 = (int(s.prev_x), int(s.prev_y))
            p2 = (int(s.x), int(s.y))
            cv2.line(fx, p1, p2, color, s.radius, cv2.LINE_AA)
            if t < 0.7:
                cv2.circle(fx, p2, max(1, s.radius - 1), (int(255 * intensity), int(255 * intensity), int(255 * intensity)), -1, cv2.LINE_AA)

        # Half-resolution bloom pass for bright luminescence
        small = cv2.resize(fx, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_LINEAR)
        glow_small = cv2.GaussianBlur(small, (0, 0), sigmaX=7.0, sigmaY=7.0)
        glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

        cv2.add(bg_canvas, fx, dst=bg_canvas)
        cv2.addWeighted(bg_canvas, 1.0, glow, 0.85, 0.0, dst=bg_canvas)


@dataclass
class _LaserBeam:
    origin_nx: float
    origin_ny: float
    base_angle: float
    sweep_amp: float
    sweep_freq: float
    phase: float
    color: tuple[int, int, int]
    thickness: int


LASER_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 240, 40),   # Neon Cyan
    (220, 60, 255),   # Magenta
    (90, 255, 110),   # Neon Green
    (60, 245, 255),   # Electric Yellow
    (255, 90, 180),   # Violet-Pink
    (170, 70, 255),   # Hot Pink
)


class LaserEffect:
    """Sweeping neon stage laser beams and light flares rendered behind people."""

    DURATION = 6.5

    def __init__(self) -> None:
        self.remaining = 0.0
        self.age = 0.0
        self._beams: list[_LaserBeam] = self._build_beams()

    @staticmethod
    def _build_beams() -> list[_LaserBeam]:
        origins = [
            (0.08, 0.02, 0.95),
            (0.28, 0.00, 1.25),
            (0.50, 0.00, 1.57),
            (0.72, 0.00, 1.89),
            (0.92, 0.02, 2.20),
            (0.00, 0.25, 0.45),
            (1.00, 0.25, 2.69),
            (0.15, 0.00, 1.10),
            (0.85, 0.00, 2.04),
            (0.38, 0.00, 1.42),
            (0.62, 0.00, 1.72),
            (0.50, 0.02, 1.57),
        ]
        beams: list[_LaserBeam] = []
        for idx, (ox, oy, angle) in enumerate(origins):
            beams.append(
                _LaserBeam(
                    origin_nx=ox,
                    origin_ny=oy,
                    base_angle=angle,
                    sweep_amp=0.32 + (idx % 3) * 0.10,
                    sweep_freq=1.8 + (idx % 4) * 0.65,
                    phase=idx * 0.72,
                    color=LASER_COLORS[idx % len(LASER_COLORS)],
                    thickness=2 if idx % 2 == 0 else 3,
                )
            )
        return beams

    @property
    def active(self) -> bool:
        return self.remaining > 0.0

    def trigger(self) -> None:
        if self.remaining <= 0.0:
            self.age = 0.0
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0

    def update(self, dt: float) -> None:
        if not self.active:
            return
        self.remaining = max(0.0, self.remaining - dt)
        self.age += dt

    def strength(self) -> float:
        if not self.active:
            return 0.0
        fade_in = min(1.0, self.age / 0.35)
        fade_out = min(1.0, self.remaining / 0.7)
        return fade_in * fade_out

    def draw_background(self, bg_canvas: np.ndarray) -> None:
        s = self.strength()
        if s <= 0.01:
            return

        h, w = bg_canvas.shape[:2]
        beam_layer = np.zeros((h, w, 3), dtype=np.uint8)
        diag = math.hypot(w, h) * 1.2

        endpoints: list[tuple[int, int, tuple[int, int, int]]] = []
        for b in self._beams:
            ox = int(b.origin_nx * w)
            oy = int(b.origin_ny * h)
            angle = b.base_angle + math.sin(self.age * b.sweep_freq + b.phase) * b.sweep_amp
            ex = int(ox + math.cos(angle) * diag)
            ey = int(oy + math.sin(angle) * diag)
            pulse = 0.72 + 0.28 * math.sin(self.age * 6.0 + b.phase)
            intensity = s * pulse
            col = (
                int(b.color[0] * intensity),
                int(b.color[1] * intensity),
                int(b.color[2] * intensity),
            )
            cv2.line(beam_layer, (ox, oy), (ex, ey), col, b.thickness + 2, cv2.LINE_AA)
            cv2.line(
                beam_layer,
                (ox, oy),
                (ex, ey),
                (int(245 * intensity), int(245 * intensity), int(245 * intensity)),
                1,
                cv2.LINE_AA,
            )
            endpoints.append((ox, oy, col))

        # Glowing stage light orbs at top origins
        for idx in range(0, len(endpoints), 2):
            ox, oy, col = endpoints[idx]
            cv2.circle(beam_layer, (ox, max(8, oy + 6)), 10, col, -1, cv2.LINE_AA)
            cv2.circle(beam_layer, (ox, max(8, oy + 6)), 4, (255, 255, 255), -1, cv2.LINE_AA)

        # Half-resolution additive neon bloom pass
        small = cv2.resize(beam_layer, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_LINEAR)
        glow_small = cv2.GaussianBlur(small, (0, 0), sigmaX=8.0, sigmaY=8.0)
        glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

        cv2.add(bg_canvas, beam_layer, dst=bg_canvas)
        cv2.addWeighted(bg_canvas, 1.0, glow, 0.9, 0.0, dst=bg_canvas)


BALLOON_COLORS: tuple[tuple[int, int, int], ...] = (
    (60, 55, 245),    # Red
    (60, 225, 255),   # Sunny Yellow
    (250, 185, 55),   # Sky Blue
    (145, 235, 85),   # Mint Green
    (175, 85, 255),   # Hot Pink
    (235, 95, 195),   # Purple
    (55, 145, 255),   # Orange
)


def create_glossy_balloon_sprite(
    color_bgr: tuple[int, int, int],
    width: int = 96,
    height: int = 116,
) -> np.ndarray:
    """Procedurally generate a glossy 3D party balloon BGRA sprite with knot."""
    xs = np.linspace(-1.22, 1.22, width, dtype=np.float32)
    ys = np.linspace(-1.20, 1.46, height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    # Slightly tapered pear-like oval for the balloon body
    taper = 1.0 - 0.14 * np.clip(yy, -1.0, 1.0)
    rx = xx / np.maximum(0.55, taper)
    ry = yy / 1.06
    body_sdf = np.sqrt(rx * rx + ry * ry) - 0.96

    # Small triangular knot at bottom (yy in [0.98, 1.18])
    knot_y = (yy - 0.98) / 0.20
    knot_half_w = 0.04 + 0.12 * np.clip(knot_y, 0.0, 1.0)
    knot_mask = (knot_y >= 0.0) & (knot_y <= 1.0) & (np.abs(xx) <= knot_half_w)
    knot_sdf = np.where(knot_mask, -0.04, 0.25)

    sdf = np.minimum(body_sdf, knot_sdf)
    edge_w = 2.6 / width * 2.4
    alpha = np.clip(0.5 - sdf / edge_w, 0.0, 1.0)

    # 3D spherical lighting across balloon surface
    r2 = np.clip(rx * rx + ry * ry, 0.0, 0.98)
    nz = np.sqrt(np.clip(1.0 - r2, 0.02, 1.0))
    nx = rx
    ny = -ry  # Flip y so up is positive for lighting
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= n_len
    ny /= n_len
    nz /= n_len

    diffuse = np.clip(nx * (-0.42) + ny * 0.52 + nz * 0.74, 0.0, 1.0)
    spec_dot = np.clip(nx * (-0.24) + ny * 0.30 + nz * 0.92, 0.0, 1.0)
    specular = spec_dot ** 26
    lobe_hl = np.exp(-(((xx + 0.36) / 0.22) ** 2 + ((yy + 0.38) / 0.28) ** 2) * 2.4)
    gloss = np.clip(specular * 0.70 + lobe_hl * 0.65, 0.0, 1.0)

    rim = np.clip(r2 ** 2, 0.0, 1.0) * 0.22
    base = np.array(color_bgr, dtype=np.float32)

    bgra = np.zeros((height, width, 4), dtype=np.uint8)
    for c in range(3):
        shade = base[c] * (0.34 + 0.78 * diffuse + rim) + 235.0 * gloss
        bgra[..., c] = np.clip(shade, 0, 255).astype(np.uint8)
    bgra[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return bgra


@dataclass
class _BalloonParticle:
    x: float
    y: float
    vy: float
    width: int
    color_idx: int
    age: float
    sway_amp: float
    sway_freq: float
    sway_phase: float
    string_len: float


class BalloonsEffect:
    """Colorful glossy 3D party balloons rising smoothly with waving strings."""

    DURATION = 6.5

    def __init__(self) -> None:
        self._base_sprites = [create_glossy_balloon_sprite(c) for c in BALLOON_COLORS]
        self._sprite_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._particles: list[_BalloonParticle] = []
        self.remaining = 0.0
        self.age = 0.0
        self._spawn_accum = 0.0
        self._last_size: tuple[int, int] = (1280, 720)

    @property
    def active(self) -> bool:
        return self.remaining > 0.0 or len(self._particles) > 0

    def _spawn_balloon(self, w: int, h: int, y_offset: float | None = None) -> None:
        bw = random.randint(54, 96)
        self._particles.append(
            _BalloonParticle(
                x=random.uniform(0.06 * w, 0.94 * w),
                y=float(h + (y_offset if y_offset is not None else random.uniform(40.0, 120.0))),
                vy=random.uniform(-195.0, -125.0),
                width=bw,
                color_idx=random.randrange(len(BALLOON_COLORS)),
                age=0.0,
                sway_amp=random.uniform(14.0, 32.0),
                sway_freq=random.uniform(1.4, 2.6),
                sway_phase=random.uniform(0.0, math.tau),
                string_len=random.uniform(55.0, 95.0),
            )
        )

    def trigger(self) -> None:
        w, h = self._last_size
        if self.remaining <= 0.0:
            self.age = 0.0
            self._spawn_accum = 0.0
            for _ in range(10):
                self._spawn_balloon(w, h, y_offset=random.uniform(-15.0, 65.0))
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0
        self._particles.clear()

    def _get_cached_sprite(self, color_idx: int, raw_width: int) -> tuple[np.ndarray, np.ndarray]:
        qw = max(24, ((raw_width + 4) // 8) * 8)
        key = (color_idx, qw)
        cached = self._sprite_cache.get(key)
        if cached is not None:
            return cached
        base = self._base_sprites[color_idx]
        qh = max(28, int(round(qw * base.shape[0] / base.shape[1])))
        interp = cv2.INTER_AREA if qw < base.shape[1] else cv2.INTER_LINEAR
        resized = cv2.resize(base, (qw, qh), interpolation=interp)
        bgr_f = resized[..., :3].astype(np.float32)
        alpha_f = resized[..., 3:4].astype(np.float32) / 255.0
        self._sprite_cache[key] = (bgr_f, alpha_f)
        return bgr_f, alpha_f

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        self._last_size = (frame_w, frame_h)
        if self.remaining > 0.0:
            self.remaining = max(0.0, self.remaining - dt)
            self.age += dt
            self._spawn_accum += dt
            while self._spawn_accum >= 0.28:
                self._spawn_accum -= 0.28
                if len(self._particles) < 28:
                    self._spawn_balloon(frame_w, frame_h)

        alive: list[_BalloonParticle] = []
        for b in self._particles:
            b.age += dt
            b.x += math.cos(b.age * b.sway_freq + b.sway_phase) * b.sway_amp * dt
            b.y += b.vy * dt
            if b.y + b.string_len + b.width > -40:
                alive.append(b)
        self._particles = alive

    def draw(self, canvas: np.ndarray) -> None:
        if not self._particles:
            return
        fade_out = 1.0 if self.remaining > 0.6 or self.remaining <= 0.0 else max(0.25, self.remaining / 0.6)
        for b in self._particles:
            bgr_f, alpha_f = self._get_cached_sprite(b.color_idx, b.width)
            bh, bw = bgr_f.shape[:2]
            cx = int(b.x)
            cy = int(b.y)

            # Waving string beneath balloon knot
            knot_y = cy + int(bh * 0.41)
            pts: list[tuple[int, int]] = []
            for step in range(6):
                t = step / 5.0
                sy = knot_y + int(t * b.string_len)
                sx = cx + int(math.sin(b.age * 3.5 + b.sway_phase + t * 4.2) * (5.0 * t))
                pts.append((sx, sy))
            cv2.polylines(
                canvas,
                [np.array(pts, dtype=np.int32)],
                False,
                (225, 225, 230),
                1,
                cv2.LINE_AA,
            )

            _blend_bgra_sprite(canvas, bgr_f, alpha_f, cx, cy, opacity=fade_out)


CONFETTI_COLORS: tuple[tuple[int, int, int], ...] = (
    (60, 75, 255),    # Red-Coral
    (45, 220, 255),   # Gold Yellow
    (255, 210, 50),   # Cyan Blue
    (115, 245, 95),   # Lime Mint
    (210, 75, 255),   # Magenta
    (255, 115, 165),  # Lavender Pink
    (55, 155, 255),   # Tangerine
)


@dataclass
class _ConfettiPiece:
    x: float
    y: float
    vx: float
    vy: float
    width: float
    height: float
    angle: float
    spin_speed: float
    flip_angle: float
    flip_speed: float
    sway_phase: float
    color: tuple[int, int, int]
    age: float
    lifetime: float


class ConfettiEffect:
    """Bursting party confetti ribbons with 3D flip and rotation."""

    DURATION = 6.0

    def __init__(self) -> None:
        self._pieces: list[_ConfettiPiece] = []
        self.remaining = 0.0
        self.age = 0.0
        self._spawn_accum = 0.0
        self._last_size: tuple[int, int] = (1280, 720)

    @property
    def active(self) -> bool:
        return self.remaining > 0.0 or len(self._pieces) > 0

    def _spawn_piece(self, w: int, h: int, burst_mode: bool = True) -> None:
        if burst_mode:
            side = random.choice((-1, 0, 1))
            if side == -1:
                x = random.uniform(0.0, 0.16 * w)
                y = random.uniform(0.05 * h, 0.35 * h)
                vx = random.uniform(140.0, 420.0)
                vy = random.uniform(-240.0, 40.0)
            elif side == 1:
                x = random.uniform(0.84 * w, float(w))
                y = random.uniform(0.05 * h, 0.35 * h)
                vx = random.uniform(-420.0, -140.0)
                vy = random.uniform(-240.0, 40.0)
            else:
                x = random.uniform(0.10 * w, 0.90 * w)
                y = random.uniform(-25.0, 0.12 * h)
                vx = random.uniform(-160.0, 160.0)
                vy = random.uniform(30.0, 210.0)
        else:
            x = random.uniform(0.04 * w, 0.96 * w)
            y = random.uniform(-30.0, -5.0)
            vx = random.uniform(-65.0, 65.0)
            vy = random.uniform(80.0, 190.0)

        self._pieces.append(
            _ConfettiPiece(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                width=random.uniform(9.0, 16.0),
                height=random.uniform(5.0, 9.0),
                angle=random.uniform(0.0, math.tau),
                spin_speed=random.uniform(-7.0, 7.0),
                flip_angle=random.uniform(0.0, math.tau),
                flip_speed=random.uniform(5.0, 11.0),
                sway_phase=random.uniform(0.0, math.tau),
                color=random.choice(CONFETTI_COLORS),
                age=0.0,
                lifetime=random.uniform(3.4, 5.4),
            )
        )

    def trigger(self) -> None:
        w, h = self._last_size
        if self.remaining <= 0.0:
            self.age = 0.0
            self._spawn_accum = 0.0
        self.remaining = self.DURATION
        for _ in range(120):
            self._spawn_piece(w, h, burst_mode=True)
        if len(self._pieces) > 220:
            self._pieces = self._pieces[-220:]

    def clear(self) -> None:
        self.remaining = 0.0
        self._pieces.clear()

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        self._last_size = (frame_w, frame_h)
        if self.remaining > 0.0:
            self.remaining = max(0.0, self.remaining - dt)
            self.age += dt
            if self.remaining > self.DURATION - 2.2:
                self._spawn_accum += dt
                while self._spawn_accum >= 0.06:
                    self._spawn_accum -= 0.06
                    if len(self._pieces) < 200:
                        self._spawn_piece(frame_w, frame_h, burst_mode=False)

        drag = math.exp(-1.5 * dt)
        alive: list[_ConfettiPiece] = []
        for p in self._pieces:
            p.age += dt
            if p.age >= p.lifetime or p.y > frame_h + 30:
                continue
            p.vx *= drag
            p.vy = min(260.0, p.vy * drag + 220.0 * dt)
            flutter = math.sin(p.age * 5.2 + p.sway_phase) * 48.0
            p.x += (p.vx + flutter) * dt
            p.y += p.vy * dt
            p.angle += p.spin_speed * dt
            p.flip_angle += p.flip_speed * dt
            alive.append(p)
        self._pieces = alive

    def draw(self, canvas: np.ndarray) -> None:
        if not self._pieces:
            return
        for p in self._pieces:
            hw = p.width * 0.5
            hh = max(1.2, p.height * 0.5 * abs(math.cos(p.flip_angle)))
            cos_a = math.cos(p.angle)
            sin_a = math.sin(p.angle)

            dx_w, dy_w = hw * cos_a, hw * sin_a
            dx_h, dy_h = -hh * sin_a, hh * cos_a

            pts = np.array(
                [
                    [int(p.x - dx_w - dx_h), int(p.y - dy_w - dy_h)],
                    [int(p.x + dx_w - dx_h), int(p.y + dy_w - dy_h)],
                    [int(p.x + dx_w + dx_h), int(p.y + dy_w + dy_h)],
                    [int(p.x - dx_w + dx_h), int(p.y - dy_w + dy_h)],
                ],
                dtype=np.int32,
            )
            shade = 0.65 + 0.35 * abs(math.cos(p.flip_angle))
            col = (
                int(p.color[0] * shade),
                int(p.color[1] * shade),
                int(p.color[2] * shade),
            )
            cv2.fillConvexPoly(canvas, pts, col, cv2.LINE_AA)


class SnowEffect:
    """Dual-layer winter snowfall behind and in front of segmented people."""

    DURATION = 6.5

    def __init__(self) -> None:
        self.remaining = 0.0
        self.age = 0.0
        self._flakes_bg: list[list[float]] = []
        self._flakes_fg: list[list[float]] = []
        self._initialized_dims: tuple[int, int] | None = None

    @property
    def active(self) -> bool:
        return self.remaining > 0.0

    def trigger(self) -> None:
        if self.remaining <= 0.0:
            self.age = 0.0
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0

    def _ensure_flakes(self, w: int, h: int) -> None:
        if self._initialized_dims == (w, h) and self._flakes_bg:
            return
        self._initialized_dims = (w, h)
        # [x, y, vy, radius, sway_amp, sway_freq, phase, brightness]
        self._flakes_bg = [
            [
                random.uniform(0, w),
                random.uniform(0, h),
                random.uniform(55.0, 105.0),
                random.uniform(1.6, 3.0),
                random.uniform(12.0, 26.0),
                random.uniform(1.2, 2.5),
                random.uniform(0.0, math.tau),
                random.randint(195, 240),
            ]
            for _ in range(110)
        ]
        self._flakes_fg = [
            [
                random.uniform(0, w),
                random.uniform(0, h),
                random.uniform(100.0, 165.0),
                random.uniform(3.2, 5.4),
                random.uniform(18.0, 38.0),
                random.uniform(1.5, 3.0),
                random.uniform(0.0, math.tau),
                random.randint(230, 255),
            ]
            for _ in range(55)
        ]

    def _step_flakes(self, flakes: list[list[float]], dt: float, w: int, h: int) -> None:
        for f in flakes:
            f[1] += f[2] * dt
            f[0] += math.sin(self.age * f[5] + f[6]) * f[4] * dt
            if f[1] - f[3] > h:
                f[1] = random.uniform(-25.0, -5.0)
                f[0] = random.uniform(0.0, float(w))
            elif f[0] < -15.0:
                f[0] = float(w + 10)
            elif f[0] > w + 15.0:
                f[0] = -10.0

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        if not self.active:
            return
        self._ensure_flakes(frame_w, frame_h)
        self.remaining = max(0.0, self.remaining - dt)
        self.age += dt
        self._step_flakes(self._flakes_bg, dt, frame_w, frame_h)
        self._step_flakes(self._flakes_fg, dt, frame_w, frame_h)

    def strength(self) -> float:
        if not self.active:
            return 0.0
        fade_in = min(1.0, self.age / 0.45)
        fade_out = min(1.0, self.remaining / 0.75)
        return fade_in * fade_out

    def draw_layer(self, canvas: np.ndarray, foreground: bool) -> None:
        s = self.strength()
        if s <= 0.01:
            return
        flakes = self._flakes_fg if foreground else self._flakes_bg
        overlay = canvas.copy()
        for x, y, _, radius, _, _, _, bright in flakes:
            cx, cy = int(x), int(y)
            r = max(1, int(round(radius)))
            b = int(min(255, bright))
            halo = (b, int(b * 0.96), int(b * 0.90))
            if r >= 3:
                cv2.circle(overlay, (cx, cy), r + 1, halo, -1, cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), r, (255, 255, 255), -1, cv2.LINE_AA)

        alpha = (0.78 if foreground else 0.52) * s
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)


SPARKLE_COLORS: tuple[tuple[int, int, int], ...] = (
    (115, 225, 255),  # Warm Gold
    (255, 255, 255),  # Pure White
    (185, 240, 255),  # Champagne
    (255, 235, 175),  # Pastel Cyan
    (205, 185, 255),  # Soft Pink
)


@dataclass
class _Sparkle:
    x: float
    y: float
    vy: float
    max_radius: float
    age: float
    lifetime: float
    color: tuple[int, int, int]


class SparklesEffect:
    """Twinkling 4-point golden star flares with soft glow."""

    DURATION = 6.0

    def __init__(self) -> None:
        self._stars: list[_Sparkle] = []
        self.remaining = 0.0
        self.age = 0.0
        self._spawn_accum = 0.0
        self._last_size: tuple[int, int] = (1280, 720)

    @property
    def active(self) -> bool:
        return self.remaining > 0.0 or len(self._stars) > 0

    def _spawn_star(self, w: int, h: int, stagger: bool = False) -> None:
        lifetime = random.uniform(0.85, 1.55)
        self._stars.append(
            _Sparkle(
                x=random.uniform(0.04 * w, 0.96 * w),
                y=random.uniform(0.06 * h, 0.94 * h),
                vy=random.uniform(-22.0, -8.0),
                max_radius=random.uniform(11.0, 24.0),
                age=random.uniform(0.0, lifetime * 0.5) if stagger else 0.0,
                lifetime=lifetime,
                color=random.choice(SPARKLE_COLORS),
            )
        )

    def trigger(self) -> None:
        w, h = self._last_size
        if self.remaining <= 0.0:
            self.age = 0.0
            self._spawn_accum = 0.0
            for _ in range(32):
                self._spawn_star(w, h, stagger=True)
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0
        self._stars.clear()

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        self._last_size = (frame_w, frame_h)
        if self.remaining > 0.0:
            self.remaining = max(0.0, self.remaining - dt)
            self.age += dt
            self._spawn_accum += dt
            while self._spawn_accum >= 0.055:
                self._spawn_accum -= 0.055
                if len(self._stars) < 48:
                    self._spawn_star(frame_w, frame_h, stagger=False)

        alive: list[_Sparkle] = []
        for s in self._stars:
            s.age += dt
            if s.age >= s.lifetime:
                continue
            s.y += s.vy * dt
            alive.append(s)
        self._stars = alive

    def draw(self, canvas: np.ndarray) -> None:
        if not self._stars:
            return
        h, w = canvas.shape[:2]
        fx = np.zeros((h, w, 3), dtype=np.uint8)

        for s in self._stars:
            progress = s.age / s.lifetime
            pulse = math.sin(progress * math.pi)
            if pulse <= 0.04:
                continue

            cx, cy = int(s.x), int(s.y)
            r_main = max(3, int(s.max_radius * pulse))
            r_diag = max(2, int(r_main * 0.48))
            col = (
                int(s.color[0] * pulse),
                int(s.color[1] * pulse),
                int(s.color[2] * pulse),
            )

            # Soft center glow + 4-point tapered star flare
            cv2.circle(fx, (cx, cy), max(2, r_main // 4), col, -1, cv2.LINE_AA)
            h_star = np.array(
                [
                    [cx - r_main, cy],
                    [cx - max(1, r_main // 5), cy - max(1, r_main // 6)],
                    [cx, cy - r_main],
                    [cx + max(1, r_main // 5), cy - max(1, r_main // 6)],
                    [cx + r_main, cy],
                    [cx + max(1, r_main // 5), cy + max(1, r_main // 6)],
                    [cx, cy + r_main],
                    [cx - max(1, r_main // 5), cy + max(1, r_main // 6)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(fx, [h_star], col, cv2.LINE_AA)
            cv2.line(fx, (cx - r_diag, cy - r_diag), (cx + r_diag, cy + r_diag), col, 1, cv2.LINE_AA)
            cv2.line(fx, (cx - r_diag, cy + r_diag), (cx + r_diag, cy - r_diag), col, 1, cv2.LINE_AA)
            cv2.circle(fx, (cx, cy), max(1, r_main // 6), (255, 255, 255), -1, cv2.LINE_AA)

        small = cv2.resize(fx, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_LINEAR)
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigmaX=5.0, sigmaY=5.0), (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(canvas, fx, dst=canvas)
        cv2.addWeighted(canvas, 1.0, glow, 0.75, 0.0, dst=canvas)


MATRIX_CHARS = "0123456789ABCDEF@#$%&*+=-<>"


@dataclass
class _MatrixColumn:
    x: int
    y: float
    speed: float
    trail_len: int
    glyph_seed: int


class MatrixEffect:
    """Cyberpunk Matrix neon-green digital rain rendered behind people."""

    DURATION = 6.5
    ROW_STEP = 18

    def __init__(self) -> None:
        self.remaining = 0.0
        self.age = 0.0
        self._columns: list[_MatrixColumn] = []
        self._initialized_dims: tuple[int, int] | None = None

    @property
    def active(self) -> bool:
        return self.remaining > 0.0

    def trigger(self) -> None:
        if self.remaining <= 0.0:
            self.age = 0.0
            self._initialized_dims = None
        self.remaining = self.DURATION

    def clear(self) -> None:
        self.remaining = 0.0

    def _ensure_columns(self, w: int, h: int) -> None:
        if self._initialized_dims == (w, h) and self._columns:
            return
        self._initialized_dims = (w, h)
        num_cols = max(24, min(48, w // 22))
        col_step = w / num_cols
        self._columns = [
            _MatrixColumn(
                x=int(i * col_step + col_step * 0.25),
                y=random.uniform(-0.6 * h, 0.9 * h),
                speed=random.uniform(190.0, 390.0),
                trail_len=random.randint(8, 16),
                glyph_seed=random.randint(0, 999),
            )
            for i in range(num_cols)
        ]

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        if not self.active:
            return
        self._ensure_columns(frame_w, frame_h)
        self.remaining = max(0.0, self.remaining - dt)
        self.age += dt
        for col in self._columns:
            col.y += col.speed * dt
            if col.y - col.trail_len * self.ROW_STEP > frame_h + 20:
                col.y = random.uniform(-140.0, -10.0)
                col.speed = random.uniform(190.0, 390.0)
                col.trail_len = random.randint(8, 16)

    def darken_strength(self) -> float:
        if not self.active:
            return 0.0
        fade_in = min(1.0, self.age / 0.35)
        fade_out = min(1.0, self.remaining / 0.75)
        return fade_in * fade_out

    def draw_background(self, bg_canvas: np.ndarray) -> None:
        s = self.darken_strength()
        if s <= 0.01 or not self._columns:
            return

        h, w = bg_canvas.shape[:2]
        fx = np.zeros((h, w, 3), dtype=np.uint8)
        tick = int(self.age * 11.0)
        n_chars = len(MATRIX_CHARS)

        for col in self._columns:
            head_row = int(col.y // self.ROW_STEP)
            for offset in range(col.trail_len):
                gy = (head_row - offset) * self.ROW_STEP
                if gy < -10 or gy > h + 16:
                    continue
                ch = MATRIX_CHARS[(col.glyph_seed + head_row - offset + (tick if offset < 2 else 0)) % n_chars]
                if offset == 0:
                    color = (int(220 * s), int(255 * s), int(220 * s))
                else:
                    fade = max(0.12, 1.0 - offset / col.trail_len)
                    color = (int(20 * fade * s), int(235 * fade * s), int(60 * fade * s))
                cv2.putText(
                    fx,
                    ch,
                    (col.x, gy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        small = cv2.resize(fx, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_LINEAR)
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigmaX=5.0, sigmaY=5.0), (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(bg_canvas, fx, dst=bg_canvas)
        cv2.addWeighted(bg_canvas, 1.0, glow, 0.75, 0.0, dst=bg_canvas)


class EffectsManager:
    """Coordinates gesture effects and composites them with person segmentation."""

    def __init__(self) -> None:
        self.rain = RainEffect()
        self.hearts = HeartsEffect()
        self.fireworks = FireworksEffect()
        self.lasers = LaserEffect()
        self.balloons = BalloonsEffect()
        self.confetti = ConfettiEffect()
        self.snow = SnowEffect()
        self.sparkles = SparklesEffect()
        self.matrix = MatrixEffect()
        self._last_size: tuple[int, int] = (1280, 720)
        self._cloud_grad_cache: dict[int, np.ndarray] = {}

    def trigger(self, name: str, centers: list[tuple[int, int]] | None = None) -> None:
        if name == "rain":
            self.rain.trigger()
        elif name == "hearts":
            if not centers:
                w, h = self._last_size
                centers = [(w // 2, int(h * 0.55))]
            self.hearts.trigger(centers)
        elif name == "fireworks":
            self.fireworks.trigger()
        elif name == "lasers":
            self.lasers.trigger()
        elif name == "balloons":
            self.balloons.trigger()
        elif name == "confetti":
            self.confetti.trigger()
        elif name == "snow":
            self.snow.trigger()
        elif name == "sparkles":
            self.sparkles.trigger()
        elif name == "matrix":
            self.matrix.trigger()

    def clear(self) -> None:
        self.rain.clear()
        self.hearts.clear()
        self.fireworks.clear()
        self.lasers.clear()
        self.balloons.clear()
        self.confetti.clear()
        self.snow.clear()
        self.sparkles.clear()
        self.matrix.clear()

    def active_effect_names(self) -> list[str]:
        names: list[str] = []
        if self.rain.active:
            names.append("Rain")
        if self.hearts.active:
            names.append("Hearts")
        if self.fireworks.active:
            names.append("Fireworks")
        if self.lasers.active:
            names.append("Lasers")
        if self.balloons.active:
            names.append("Balloons")
        if self.confetti.active:
            names.append("Confetti")
        if self.snow.active:
            names.append("Snow")
        if self.sparkles.active:
            names.append("Sparkles")
        if self.matrix.active:
            names.append("Matrix")
        return names

    def update(self, dt: float, frame_w: int, frame_h: int) -> None:
        self._last_size = (frame_w, frame_h)
        dt = min(max(dt, 0.001), 0.1)
        self.rain.update(dt, frame_w, frame_h)
        self.hearts.update(dt)
        self.fireworks.update(dt, frame_w, frame_h)
        self.lasers.update(dt)
        self.balloons.update(dt, frame_w, frame_h)
        self.confetti.update(dt, frame_w, frame_h)
        self.snow.update(dt, frame_w, frame_h)
        self.sparkles.update(dt, frame_w, frame_h)
        self.matrix.update(dt, frame_w, frame_h)

    def _get_cloud_grad(self, height: int) -> np.ndarray:
        grad = self._cloud_grad_cache.get(height)
        if grad is None:
            grad = np.linspace(0.68, 1.0, height, dtype=np.float32)[:, None, None]
            self._cloud_grad_cache[height] = grad
        return grad

    def _apply_rain_grade(self, frame: np.ndarray, strength: float, flash: float, is_bg: bool) -> np.ndarray:
        if strength <= 0.01 and flash <= 0.01:
            return frame
        # Fast cool stormy tint + darkening in OpenCV C++
        desat = 0.45 * strength if is_bg else 0.25 * strength
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        graded = cv2.addWeighted(frame, 1.0 - desat, gray_bgr, desat, 0.0)

        dark = 1.0 - (0.34 if is_bg else 0.14) * strength
        # Slight cool blue shift via per-channel scale in uint8 -> float32 single multiply
        scale = np.array(
            [
                ((1.0 - strength) + strength * 1.05) * dark,
                ((1.0 - strength) + strength * 0.98) * dark,
                ((1.0 - strength) + strength * 0.88) * dark,
            ],
            dtype=np.float32,
        )
        graded_f = graded.astype(np.float32) * scale
        if is_bg:
            cloud_grad = (1.0 - 0.55 * strength) + 0.55 * strength * self._get_cloud_grad(frame.shape[0])
            graded_f *= cloud_grad
        if flash > 0.01:
            flash_amt = flash * (0.45 if is_bg else 0.20)
            graded_f += (255.0 - graded_f) * flash_amt
        return np.clip(graded_f, 0, 255).astype(np.uint8)

    def render(self, frame_bgr: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
        """Render background effects, composite foreground people, then foreground effects."""
        rain_active = self.rain.active
        hearts_active = self.hearts.active
        fw_active = self.fireworks.active
        lasers_active = self.lasers.active
        balloons_active = self.balloons.active
        confetti_active = self.confetti.active
        snow_active = self.snow.active
        sparkles_active = self.sparkles.active
        matrix_active = self.matrix.active

        # Zero-cost fast path when idle
        if not (
            rain_active
            or hearts_active
            or fw_active
            or lasers_active
            or balloons_active
            or confetti_active
            or snow_active
            or sparkles_active
            or matrix_active
        ):
            return frame_bgr

        # Foreground-only fast path (skip full-frame segmentation float blending)
        if not (rain_active or fw_active or lasers_active or snow_active or matrix_active):
            out = frame_bgr.copy()
            heart_glow = self.hearts.glow_strength()
            if heart_glow > 0.01:
                rosy_b = int(255 * 0.08 * heart_glow)
                rosy_g = int(255 * 0.03 * heart_glow)
                rosy_r = int(255 * 0.13 * heart_glow)
                cv2.add(out, (rosy_b, rosy_g, rosy_r, 0), dst=out)
            if balloons_active:
                self.balloons.draw(out)
            if confetti_active:
                self.confetti.draw(out)
            if sparkles_active:
                self.sparkles.draw(out)
            if hearts_active:
                self.hearts.draw(out)
            return out

        bg = frame_bgr.copy()
        fg = frame_bgr.copy()

        # 1. Background grading & background-layer effects (behind people)
        if rain_active:
            rain_s = self.rain.strength()
            bg = self._apply_rain_grade(bg, rain_s, self.rain._flash, is_bg=True)
            fg = self._apply_rain_grade(fg, rain_s, self.rain._flash, is_bg=False)
            self.rain.draw_layer(bg, foreground=False)

        if snow_active:
            snow_s = self.snow.strength()
            if snow_s > 0.01:
                # Subtle cool winter blue-white tint on the background
                bg = cv2.convertScaleAbs(bg, alpha=1.0 - 0.14 * snow_s, beta=0)
                cv2.add(bg, (int(28.0 * snow_s), int(14.0 * snow_s), int(6.0 * snow_s), 0), dst=bg)
                self.snow.draw_layer(bg, foreground=False)

        bg_darken = max(
            self.fireworks.darken_strength() * 0.72,
            self.lasers.strength() * 0.78,
            self.matrix.darken_strength() * 0.78,
        )
        if bg_darken > 0.01:
            bg = cv2.convertScaleAbs(bg, alpha=max(0.0, 1.0 - bg_darken), beta=0)

        if matrix_active:
            self.matrix.draw_background(bg)

        if fw_active:
            self.fireworks.draw_background(bg)

        if lasers_active:
            self.lasers.draw_background(bg)

        # Subtle warm rosy ambient glow for hearts
        heart_glow = self.hearts.glow_strength()
        if heart_glow > 0.01:
            cv2.add(bg, (int(25.5 * heart_glow), int(10.2 * heart_glow), int(40.8 * heart_glow), 0), dst=bg)
            cv2.add(fg, (int(11.5 * heart_glow), int(4.6 * heart_glow), int(18.4 * heart_glow), 0), dst=fg)

        # 2. Composite foreground people over graded + effected background
        bg_f = bg.astype(np.float32)
        fg_f = fg.astype(np.float32)
        fg_f -= bg_f
        fg_f *= person_mask[..., None]
        bg_f += fg_f
        out = np.clip(bg_f, 0, 255).astype(np.uint8)

        # 3. Foreground effects (in front of people)
        if rain_active:
            self.rain.draw_layer(out, foreground=True)

        if snow_active:
            self.snow.draw_layer(out, foreground=True)

        if balloons_active:
            self.balloons.draw(out)

        if confetti_active:
            self.confetti.draw(out)

        if sparkles_active:
            self.sparkles.draw(out)

        if hearts_active:
            self.hearts.draw(out)

        return out
