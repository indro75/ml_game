import csv
import math
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional audio fallback
    sd = None

SAMPLE_RATE = 22050

# Pentatonic scale frequencies (C5, D5, E5, G5, A5) for Rhythm Lanes 1..5
LANE_FREQS = (523.25, 587.33, 659.25, 783.99, 880.00)
LANE_COLORS = (
    (80, 120, 255),   # Lane 1 - coral/red
    (60, 190, 255),   # Lane 2 - orange/amber
    (70, 230, 120),   # Lane 3 - green
    (255, 200, 70),   # Lane 4 - cyan/sky
    (240, 110, 220),  # Lane 5 - magenta
)

FRUIT_PALETTE = (
    ("Apple", (50, 50, 235), (140, 210, 255), 10),
    ("Orange", (30, 145, 255), (160, 220, 255), 10),
    ("Lime", (60, 210, 75), (180, 255, 190), 10),
    ("Berry", (220, 70, 160), (250, 180, 230), 15),
    ("Mango", (40, 210, 250), (180, 245, 255), 15),
    ("Starfruit", (80, 245, 255), (255, 255, 255), 25),
)


class SoundEngine:
    """Lightweight software audio mixer for synthesized game SFX without external files."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and (sd is not None)
        self.muted = False
        self._lock = threading.Lock()
        self._voices: list[list] = []
        self._stream = None
        self._sounds = self._build_sounds()

        if self.enabled:
            try:
                self._stream = sd.OutputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=512,
                    callback=self._audio_callback,
                )
                self._stream.start()
            except Exception:
                self.enabled = False
                self._stream = None

    @staticmethod
    def _tone(
        freq_start: float,
        freq_end: float,
        duration: float,
        gain: float = 0.25,
        harmonic: float = 0.25,
    ) -> np.ndarray:
        n = max(1, int(SAMPLE_RATE * duration))
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
        freqs = np.linspace(freq_start, freq_end, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
        env = np.exp(-5.0 * t / max(duration, 1e-4)).astype(np.float32)
        attack = min(n, int(SAMPLE_RATE * 0.008))
        if attack > 0:
            env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
        wave = np.sin(phase) + harmonic * np.sin(2.0 * phase)
        return (wave * env * gain).astype(np.float32)

    def _build_sounds(self) -> dict[str, np.ndarray]:
        sounds: dict[str, np.ndarray] = {}
        sounds["slice"] = self._tone(520.0, 1180.0, 0.11, gain=0.22, harmonic=0.2)
        sounds["combo"] = np.concatenate([
            self._tone(659.25, 659.25, 0.08, gain=0.22),
            self._tone(987.77, 1318.51, 0.14, gain=0.24),
        ])
        sounds["good"] = self._tone(440.0, 520.0, 0.09, gain=0.18, harmonic=0.15)
        sounds["miss"] = self._tone(210.0, 130.0, 0.14, gain=0.20, harmonic=0.1)
        sounds["beat"] = self._tone(120.0, 65.0, 0.06, gain=0.14, harmonic=0.0)
        sounds["start"] = np.concatenate([
            self._tone(523.25, 523.25, 0.07, gain=0.2),
            self._tone(659.25, 659.25, 0.07, gain=0.2),
            self._tone(783.99, 783.99, 0.12, gain=0.24),
        ])
        sounds["gameover"] = np.concatenate([
            self._tone(440.0, 415.0, 0.12, gain=0.22),
            self._tone(349.23, 329.63, 0.12, gain=0.22),
            self._tone(261.63, 196.0, 0.25, gain=0.24),
        ])

        # Noise burst + low drop for bomb explosion
        rng = np.random.default_rng(42)
        noise_len = int(SAMPLE_RATE * 0.28)
        noise = rng.uniform(-1.0, 1.0, noise_len).astype(np.float32)
        env = np.exp(-6.0 * np.linspace(0.0, 1.0, noise_len, dtype=np.float32))
        boom = self._tone(160.0, 45.0, 0.28, gain=0.35, harmonic=0.3)
        sounds["bomb"] = np.clip(boom + noise * env * 0.22, -0.8, 0.8).astype(np.float32)

        for idx, freq in enumerate(LANE_FREQS, start=1):
            sounds[f"lane_{idx}"] = self._tone(freq, freq * 1.01, 0.15, gain=0.24, harmonic=0.3)

        return sounds

    def _audio_callback(self, outdata, frames, time_info, status) -> None:
        buf = np.zeros(frames, dtype=np.float32)
        with self._lock:
            remaining = []
            for voice in self._voices:
                wave, pos = voice
                avail = len(wave) - pos
                take = min(frames, avail)
                if take > 0:
                    buf[:take] += wave[pos : pos + take]
                    voice[1] = pos + take
                if voice[1] < len(wave):
                    remaining.append(voice)
            self._voices = remaining
        outdata[:, 0] = np.clip(buf, -0.85, 0.85)

    def play(self, name: str) -> None:
        if not self.enabled or self.muted:
            return
        wave = self._sounds.get(name)
        if wave is None:
            return
        with self._lock:
            if len(self._voices) < 12:
                self._voices.append([wave, 0])

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


@dataclass
class ScoreEntry:
    timestamp: str
    player: str
    mode: str
    score: int
    max_combo: int


class Leaderboard:
    """Persistent CSV leaderboard keyed by game mode and recognized player."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.entries: list[ScoreEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.csv_path.exists():
            return
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    self.entries.append(
                        ScoreEntry(
                            timestamp=row["timestamp"],
                            player=row["player"],
                            mode=row["mode"],
                            score=int(row["score"]),
                            max_combo=int(row.get("max_combo", 0)),
                        )
                    )
                except (KeyError, ValueError):
                    continue

    def record(self, player: str, mode: str, score: int, max_combo: int) -> bool:
        """Save score if > 0 and return True if it beats the player's personal best."""
        if score <= 0:
            return False
        prev_best = self.personal_best(player, mode)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = ScoreEntry(timestamp, player, mode, score, max_combo)
        self.entries.append(entry)

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["timestamp", "player", "mode", "score", "max_combo"])
            writer.writerow([timestamp, player, mode, score, max_combo])

        return score > prev_best

    def personal_best(self, player: str, mode: str) -> int:
        scores = [e.score for e in self.entries if e.player == player and e.mode == mode]
        return max(scores, default=0)

    def top_scores(self, mode: str, limit: int = 3) -> list[ScoreEntry]:
        mode_entries = [e for e in self.entries if e.mode == mode]
        mode_entries.sort(key=lambda e: e.score, reverse=True)
        return mode_entries[:limit]


@dataclass
class FloatingText:
    x: float
    y: float
    text: str
    color: tuple[int, int, int]
    ttl: float = 0.85
    vy: float = -65.0
    scale: float = 0.8


@dataclass
class SplashParticle:
    x: float
    y: float
    vx: float
    vy: float
    radius: int
    color: tuple[int, int, int]
    ttl: float = 0.55


@dataclass
class FruitEntity:
    x: float
    y: float
    vx: float
    vy: float
    radius: int
    label: str
    color: tuple[int, int, int]
    highlight: tuple[int, int, int]
    points: int
    is_bomb: bool = False
    sliced: bool = False


@dataclass
class SlicedHalf:
    x: float
    y: float
    vx: float
    vy: float
    radius: int
    color: tuple[int, int, int]
    start_angle: int
    ttl: float = 0.9


@dataclass
class RhythmNote:
    lane: int  # 1..5
    y: float
    hit: bool = False
    missed: bool = False


def segment_circle_hit(
    p1: tuple[int, int],
    p2: tuple[int, int],
    cx: float,
    cy: float,
    radius: float,
) -> bool:
    """Return True if segment p1->p2 intersects circle (cx, cy, radius)."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        return math.hypot(p2[0] - cx, p2[1] - cy) <= radius
    t = max(0.0, min(1.0, ((cx - p1[0]) * dx + (cy - p1[1]) * dy) / len_sq))
    proj_x = p1[0] + t * dx
    proj_y = p1[1] + t * dy
    return math.hypot(proj_x - cx, proj_y - cy) <= radius


def draw_panel_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    alpha: float = 0.68,
    color: tuple[int, int, int] = (20, 20, 25),
) -> None:
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


class BaseArcadeGame:
    """Shared state machine (READY -> PLAYING -> GAME_OVER), popups, and leaderboard."""

    mode_key: str = "base"
    display_name: str = "Game"
    instructions: str = ""

    def __init__(self, sound: SoundEngine, leaderboard: Leaderboard) -> None:
        self.sound = sound
        self.leaderboard = leaderboard
        self.state = "READY"
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.lives = 3
        self.new_best = False
        self.active_player = "Guest"
        self.popups: list[FloatingText] = []
        self.particles: list[SplashParticle] = []
        self._five_finger_hold = 0.0
        self.rng = random.Random()

    def set_player(self, name: str) -> None:
        if name and name != "Unknown":
            self.active_player = name
        elif self.state == "READY":
            self.active_player = "Guest"

    def start(self, width: int, height: int) -> None:
        self.state = "PLAYING"
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.new_best = False
        self._five_finger_hold = 0.0
        self.popups.clear()
        self.particles.clear()
        self._on_start(width, height)
        self.sound.play("start")

    def _on_start(self, width: int, height: int) -> None:
        raise NotImplementedError

    def finish_round(self) -> None:
        if self.state == "GAME_OVER":
            return
        self.state = "GAME_OVER"
        self.new_best = self.leaderboard.record(
            self.active_player, self.mode_key, self.score, self.max_combo
        )
        self.sound.play("gameover")

    def _update_effects(self, dt: float, gravity: float) -> None:
        alive_popups: list[FloatingText] = []
        for p in self.popups:
            p.y += p.vy * dt
            p.ttl -= dt
            if p.ttl > 0:
                alive_popups.append(p)
        self.popups = alive_popups

        alive_particles: list[SplashParticle] = []
        for sp in self.particles:
            sp.x += sp.vx * dt
            sp.y += sp.vy * dt
            sp.vy += gravity * 0.65 * dt
            sp.ttl -= dt
            if sp.ttl > 0:
                alive_particles.append(sp)
        self.particles = alive_particles

    def _spawn_burst(
        self,
        x: float,
        y: float,
        color: tuple[int, int, int],
        count: int = 12,
        speed: float = 240.0,
    ) -> None:
        for _ in range(count):
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            spd = self.rng.uniform(0.35, 1.0) * speed
            self.particles.append(
                SplashParticle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 60.0,
                    radius=self.rng.randint(3, 7),
                    color=color,
                )
            )

    def _draw_effects(self, frame: np.ndarray) -> None:
        for sp in self.particles:
            cv2.circle(frame, (int(sp.x), int(sp.y)), sp.radius, sp.color, -1)
        for p in self.popups:
            cv2.putText(
                frame,
                p.text,
                (int(p.x), int(p.y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                p.scale,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                p.text,
                (int(p.x), int(p.y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                p.scale,
                p.color,
                2,
                cv2.LINE_AA,
            )

    def _check_hands_free_start(
        self, total_fingers: int, dt: float, width: int, height: int
    ) -> bool:
        if total_fingers >= 5:
            self._five_finger_hold += dt
            if self._five_finger_hold >= 0.85:
                self.start(width, height)
                return True
        else:
            self._five_finger_hold = max(0.0, self._five_finger_hold - dt * 2.0)
        return False

    def _draw_menu_overlay(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        box_w = min(500, w - 40)
        box_h = 265 if self.state == "GAME_OVER" else 235
        x1, y1 = cx - box_w // 2, cy - box_h // 2
        x2, y2 = cx + box_w // 2, cy + box_h // 2
        draw_panel_box(frame, x1, y1, x2, y2, alpha=0.80)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 210, 255), 2)

        y = y1 + 38
        title = (
            f"{self.display_name} - GAME OVER"
            if self.state == "GAME_OVER"
            else self.display_name
        )
        cv2.putText(
            frame,
            title,
            (x1 + 22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (80, 235, 255),
            2,
            cv2.LINE_AA,
        )
        y += 32

        if self.state == "GAME_OVER":
            best_tag = "  [NEW BEST!]" if self.new_best else ""
            cv2.putText(
                frame,
                f"Player: {self.active_player}   Score: {self.score}{best_tag}",
                (x1 + 22, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (120, 255, 140) if self.new_best else (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y += 28
            cv2.putText(
                frame,
                f"Max Combo: x{self.max_combo}",
                (x1 + 22, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            y += 30
        else:
            cv2.putText(
                frame,
                self.instructions,
                (x1 + 22, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (225, 225, 225),
                1,
                cv2.LINE_AA,
            )
            y += 32

        # Top 3 leaderboard
        top = self.leaderboard.top_scores(self.mode_key, limit=3)
        cv2.putText(
            frame,
            "Leaderboard:",
            (x1 + 22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 215, 100),
            1,
            cv2.LINE_AA,
        )
        y += 22
        if top:
            for rank, entry in enumerate(top, start=1):
                cv2.putText(
                    frame,
                    f"#{rank}  {entry.player} - {entry.score} (x{entry.max_combo})",
                    (x1 + 32, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                y += 20
        else:
            cv2.putText(
                frame,
                "No scores yet - set the first record!",
                (x1 + 32, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )
            y += 20

        prompt_y = y2 - 22
        pct = min(1.0, self._five_finger_hold / 0.85)
        if pct > 0.05:
            bar_w = int((box_w - 44) * pct)
            cv2.rectangle(frame, (x1 + 22, y2 - 44), (x1 + 22 + bar_w, y2 - 36), (0, 255, 150), -1)
        cv2.putText(
            frame,
            "Press SPACE or hold 5 fingers to start",
            (x1 + 22, prompt_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )


class FruitSlicerGame(BaseArcadeGame):
    """Slice flying fruits with your index fingertip while dodging bombs."""

    mode_key = "fruit_slicer"
    display_name = "Fruit Slicer"
    instructions = "Swipe your index fingertip to slice fruit - avoid bombs!"

    def __init__(self, sound: SoundEngine, leaderboard: Leaderboard) -> None:
        super().__init__(sound, leaderboard)
        self.fruits: list[FruitEntity] = []
        self.halves: list[SlicedHalf] = []
        self.trails: dict[int, deque[tuple[int, int]]] = {}
        self.spawn_timer = 0.0
        self.elapsed = 0.0
        self.last_slice_time = -10.0
        self.flash_ttl = 0.0

    def _on_start(self, width: int, height: int) -> None:
        self.lives = 3
        self.fruits.clear()
        self.halves.clear()
        self.trails.clear()
        self.spawn_timer = 0.35
        self.elapsed = 0.0
        self.last_slice_time = -10.0
        self.flash_ttl = 0.0

    def _spawn_wave(self, width: int, height: int) -> None:
        difficulty = min(2.0, self.elapsed / 35.0)
        count = self.rng.randint(1, 2 + int(difficulty > 0.8))
        gravity = height * 1.18

        for _ in range(count):
            margin = max(60, int(width * 0.12))
            x = self.rng.uniform(margin, max(margin + 1, width - margin))
            y = height + 28
            target_x = self.rng.uniform(width * 0.25, width * 0.75)
            peak_height = self.rng.uniform(height * 0.45, height * 0.78)
            vy = -math.sqrt(2.0 * gravity * peak_height)
            flight_time = (2.0 * abs(vy)) / gravity
            vx = (target_x - x) / max(flight_time, 0.5)

            bomb_chance = 0.14 + difficulty * 0.06
            is_bomb = self.rng.random() < bomb_chance and self.elapsed > 2.5
            radius = max(24, int(min(width, height) * 0.055))

            if is_bomb:
                self.fruits.append(
                    FruitEntity(
                        x=x,
                        y=y,
                        vx=vx,
                        vy=vy,
                        radius=radius,
                        label="Bomb",
                        color=(45, 45, 50),
                        highlight=(0, 60, 255),
                        points=0,
                        is_bomb=True,
                    )
                )
            else:
                label, color, highlight, pts = self.rng.choice(FRUIT_PALETTE)
                self.fruits.append(
                    FruitEntity(
                        x=x,
                        y=y,
                        vx=vx,
                        vy=vy,
                        radius=radius,
                        label=label,
                        color=color,
                        highlight=highlight,
                        points=pts,
                    )
                )

    def update(
        self,
        dt: float,
        width: int,
        height: int,
        fingertips: list[tuple[int, int]],
        total_fingers: int,
        now: float,
    ) -> None:
        gravity = height * 1.18
        self._update_effects(dt, gravity)
        self.flash_ttl = max(0.0, self.flash_ttl - dt)

        # Update fingertip blade trails even in READY/GAME_OVER so player sees cursor
        active_indices = set()
        for idx, pt in enumerate(fingertips):
            active_indices.add(idx)
            trail = self.trails.setdefault(idx, deque(maxlen=10))
            trail.append(pt)
        for idx in list(self.trails):
            if idx not in active_indices:
                if self.trails[idx]:
                    self.trails[idx].popleft()
                if not self.trails[idx]:
                    del self.trails[idx]

        if self.state != "PLAYING":
            self._check_hands_free_start(total_fingers, dt, width, height)
            return

        self.elapsed += dt
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0:
            self._spawn_wave(width, height)
            min_gap = max(0.55, 1.35 - min(0.7, self.elapsed / 45.0))
            self.spawn_timer = self.rng.uniform(min_gap, min_gap + 0.5)

        # Update sliced fruit halves
        next_halves: list[SlicedHalf] = []
        for half in self.halves:
            half.x += half.vx * dt
            half.y += half.vy * dt
            half.vy += gravity * dt
            half.ttl -= dt
            if half.ttl > 0 and half.y < height + 80:
                next_halves.append(half)
        self.halves = next_halves

        # Build blade segments from active trails
        segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for trail in self.trails.values():
            if len(trail) >= 2:
                segments.append((trail[-2], trail[-1]))

        next_fruits: list[FruitEntity] = []
        sliced_this_frame = 0
        for fruit in self.fruits:
            fruit.x += fruit.vx * dt
            fruit.y += fruit.vy * dt
            fruit.vy += gravity * dt

            hit = any(
                segment_circle_hit(p1, p2, fruit.x, fruit.y, fruit.radius * 1.15)
                for p1, p2 in segments
            )
            if hit:
                if fruit.is_bomb:
                    self.lives -= 1
                    self.combo = 0
                    self.flash_ttl = 0.25
                    self.sound.play("bomb")
                    self._spawn_burst(fruit.x, fruit.y, (0, 80, 255), count=20, speed=320.0)
                    self.popups.append(
                        FloatingText(fruit.x - 35, fruit.y, "BOOM! -1 LIFE", (60, 80, 255), scale=0.85)
                    )
                    if self.lives <= 0:
                        self.finish_round()
                    continue

                sliced_this_frame += 1
                if now - self.last_slice_time <= 0.45:
                    self.combo += 1
                else:
                    self.combo = 1
                self.last_slice_time = now
                self.max_combo = max(self.max_combo, self.combo)

                bonus = (self.combo - 1) * 5 if self.combo >= 2 else 0
                gained = fruit.points + bonus
                self.score += gained

                self._spawn_burst(fruit.x, fruit.y, fruit.color, count=14)
                self.halves.append(
                    SlicedHalf(fruit.x - 8, fruit.y, fruit.vx - 95, fruit.vy - 40, fruit.radius, fruit.color, 180)
                )
                self.halves.append(
                    SlicedHalf(fruit.x + 8, fruit.y, fruit.vx + 95, fruit.vy - 40, fruit.radius, fruit.color, 0)
                )
                pop_msg = f"+{gained}" if self.combo < 2 else f"+{gained} x{self.combo}!"
                self.popups.append(FloatingText(fruit.x - 20, fruit.y - 10, pop_msg, fruit.highlight))
                continue

            if fruit.y > height + fruit.radius + 40 and fruit.vy > 0:
                if not fruit.is_bomb:
                    self.lives -= 1
                    self.combo = 0
                    self.sound.play("miss")
                    self.popups.append(
                        FloatingText(max(20, min(width - 110, fruit.x - 30)), height - 55, "MISSED!", (0, 140, 255))
                    )
                    if self.lives <= 0:
                        self.finish_round()
                continue

            next_fruits.append(fruit)

        if sliced_this_frame > 0:
            self.sound.play("combo" if self.combo >= 3 else "slice")
        self.fruits = next_fruits

    def render(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]

        # Draw sliced halves
        for half in self.halves:
            cv2.ellipse(
                frame,
                (int(half.x), int(half.y)),
                (half.radius, half.radius),
                0,
                half.start_angle,
                half.start_angle + 180,
                half.color,
                -1,
            )

        # Draw active fruits & bombs
        for fruit in self.fruits:
            cx, cy = int(fruit.x), int(fruit.y)
            if fruit.is_bomb:
                cv2.circle(frame, (cx, cy), fruit.radius, fruit.color, -1)
                cv2.circle(frame, (cx, cy), fruit.radius, (0, 0, 220), 3)
                cv2.line(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (0, 70, 255), 3)
                cv2.line(frame, (cx - 10, cy + 10), (cx + 10, cy - 10), (0, 70, 255), 3)
                cv2.circle(frame, (cx, cy - fruit.radius - 6), 5, (0, 210, 255), -1)
            else:
                cv2.circle(frame, (cx, cy), fruit.radius, fruit.color, -1)
                cv2.circle(frame, (cx, cy), fruit.radius, (255, 255, 255), 2)
                cv2.circle(
                    frame,
                    (cx - fruit.radius // 3, cy - fruit.radius // 3),
                    max(4, fruit.radius // 4),
                    fruit.highlight,
                    -1,
                )

        # Draw glowing fingertip blade trails
        for trail in self.trails.values():
            pts = list(trail)
            for i in range(1, len(pts)):
                thickness = max(2, int(10 * (i / len(pts))))
                cv2.line(frame, pts[i - 1], pts[i], (255, 240, 120), thickness, cv2.LINE_AA)
            if pts:
                cv2.circle(frame, pts[-1], 8, (255, 255, 255), -1)

        self._draw_effects(frame)

        if self.flash_ttl > 0:
            overlay = frame.copy()
            overlay[:] = (0, 0, 220)
            cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        # Top score bar
        draw_panel_box(frame, 14, 12, min(420, w - 14), 76)
        cv2.putText(
            frame,
            f"FRUIT SLICER | {self.active_player}",
            (24, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (130, 235, 255),
            2,
            cv2.LINE_AA,
        )
        hearts = "O " * max(0, self.lives) + "- " * max(0, 3 - self.lives)
        cv2.putText(
            frame,
            f"Score: {self.score}  Combo: x{self.combo}  Lives: {hearts.strip()}",
            (24, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        if self.state != "PLAYING":
            self._draw_menu_overlay(frame)


class RhythmTapperGame(BaseArcadeGame):
    """Show 1-5 fingers matching falling notes across 5 musical lanes."""

    mode_key = "rhythm_tapper"
    display_name = "Rhythm Lane Tapper"
    instructions = "Show 1-5 fingers to hit falling notes at the bottom line!"

    def __init__(self, sound: SoundEngine, leaderboard: Leaderboard) -> None:
        super().__init__(sound, leaderboard)
        self.notes: list[RhythmNote] = []
        self.beat_timer = 0.0
        self.elapsed = 0.0
        self.prev_lane = 0
        self.active_lane = 0
        self.lane_flash: dict[int, float] = {}

    def _on_start(self, width: int, height: int) -> None:
        self.lives = 5
        self.notes.clear()
        self.beat_timer = 0.25
        self.elapsed = 0.0
        self.prev_lane = 0
        self.lane_flash.clear()

    def update(
        self,
        dt: float,
        width: int,
        height: int,
        fingertips: list[tuple[int, int]],
        total_fingers: int,
        now: float,
    ) -> None:
        self._update_effects(dt, height * 0.8)
        self.active_lane = total_fingers if 1 <= total_fingers <= 5 else 0

        for lane in list(self.lane_flash):
            self.lane_flash[lane] -= dt
            if self.lane_flash[lane] <= 0:
                del self.lane_flash[lane]

        if self.state != "PLAYING":
            self._check_hands_free_start(total_fingers, dt, width, height)
            return

        self.elapsed += dt
        bpm = min(132.0, 86.0 + self.elapsed * 0.75)
        beat_interval = 60.0 / bpm
        fall_speed = height * (0.34 + min(0.24, self.elapsed * 0.004))
        hit_y = height * 0.80
        perfect_win = max(22.0, height * 0.05)
        good_win = max(46.0, height * 0.105)
        lane_w = width / 5.0

        self.beat_timer -= dt
        if self.beat_timer <= 0.0:
            self.beat_timer += beat_interval
            choices = [lane for lane in range(1, 6) if lane != self.prev_lane]
            lane = self.rng.choice(choices)
            self.prev_lane = lane
            self.notes.append(RhythmNote(lane=lane, y=-24.0))
            self.sound.play("beat")

        next_notes: list[RhythmNote] = []
        for note in self.notes:
            note.y += fall_speed * dt
            dist_to_line = abs(note.y - hit_y)

            if not note.hit and self.active_lane == note.lane and dist_to_line <= good_win:
                note.hit = True
                self.combo += 1
                self.max_combo = max(self.max_combo, self.combo)
                self.lane_flash[note.lane] = 0.22

                is_perfect = dist_to_line <= perfect_win
                base_pts = 30 if is_perfect else 15
                mult = 1 + (self.combo // 5)
                gained = base_pts * mult
                self.score += gained

                cx = (note.lane - 0.5) * lane_w
                color = LANE_COLORS[note.lane - 1]
                self._spawn_burst(cx, hit_y, color, count=14 if is_perfect else 8)
                grade = "PERFECT!" if is_perfect else "GOOD!"
                self.popups.append(
                    FloatingText(cx - 45, hit_y - 30, f"{grade} +{gained}", color)
                )
                self.sound.play(f"lane_{note.lane}" if is_perfect else "good")
                continue

            if note.y > hit_y + good_win + 18.0:
                self.lives -= 1
                self.combo = 0
                cx = (note.lane - 0.5) * lane_w
                self.popups.append(FloatingText(cx - 28, hit_y - 20, "MISS", (80, 90, 255)))
                self.sound.play("miss")
                if self.lives <= 0:
                    self.finish_round()
                continue

            next_notes.append(note)

        self.notes = next_notes

    def render(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        lane_w = w / 5.0
        hit_y = int(h * 0.80)
        note_r = max(18, int(min(lane_w, h) * 0.14))

        # Subtle lane dividers and active finger-count column highlight
        overlay = frame.copy()
        for lane in range(1, 6):
            x1 = int((lane - 1) * lane_w)
            x2 = int(lane * lane_w)
            if lane == self.active_lane or lane in self.lane_flash:
                cv2.rectangle(overlay, (x1, 0), (x2, h), LANE_COLORS[lane - 1], -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

        for lane in range(1, 5):
            lx = int(lane * lane_w)
            cv2.line(frame, (lx, 0), (lx, h), (90, 90, 95), 1)

        # Horizontal hit line and 1..5 target pads
        cv2.line(frame, (0, hit_y), (w, hit_y), (235, 235, 235), 2)
        for lane in range(1, 6):
            cx = int((lane - 0.5) * lane_w)
            color = LANE_COLORS[lane - 1]
            is_active = lane == self.active_lane
            cv2.circle(frame, (cx, hit_y), note_r + (4 if is_active else 0), color, -1 if is_active else 3)
            txt_color = (15, 15, 15) if is_active else color
            cv2.putText(
                frame,
                str(lane),
                (cx - 9, hit_y + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                txt_color,
                2,
                cv2.LINE_AA,
            )

        # Falling notes
        for note in self.notes:
            cx = int((note.lane - 0.5) * lane_w)
            cy = int(note.y)
            color = LANE_COLORS[note.lane - 1]
            cv2.circle(frame, (cx, cy), note_r, color, -1)
            cv2.circle(frame, (cx, cy), note_r, (255, 255, 255), 2)
            cv2.putText(
                frame,
                str(note.lane),
                (cx - 8, cy + 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        self._draw_effects(frame)

        # Top HUD
        draw_panel_box(frame, 14, 12, min(460, w - 14), 76)
        cv2.putText(
            frame,
            f"RHYTHM TAPPER | {self.active_player} | Fingers: {self.active_lane}",
            (24, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (130, 235, 255),
            2,
            cv2.LINE_AA,
        )
        hearts = "O " * max(0, self.lives) + "- " * max(0, 5 - self.lives)
        cv2.putText(
            frame,
            f"Score: {self.score}  Combo: x{self.combo}  Lives: {hearts.strip()}",
            (24, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        if self.state != "PLAYING":
            self._draw_menu_overlay(frame)
