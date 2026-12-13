#!/usr/bin/env python3
"""Offline music / frequency rhythm controller for Reachy Mini.

Low (60-200 Hz) + beats -> pitch nod & dual antenna tap; Mid (200-1200 Hz) ->
roll sway; High (1200-4000 Hz) -> yaw twist & antenna shimmer; strong beats ->
throttled (>=4s) IK-safe short moves. Silence >= MUSIC_IDLE_TIMEOUT_S returns
neutral and enables daemon face tracking; resuming rhythm always explicitly
disables tracking first.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import random
import selectors
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave

import numpy as np

logging.basicConfig(
    level=os.environ.get("MUSIC_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("reachy_music")

EMOTIONS = "pollen-robotics/reachy-mini-emotions-library"
UNSAFE_IK_MOVES = frozenset({"dance1", "enthusiastic1", "understanding2", "come1"})
SAFE_MOVES = ("inquiring2", "laughing2", "attentive2", "thoughtful2", "thoughtful1")
BANDS_HZ = ((60.0, 200.0), (200.0, 1200.0), (1200.0, 4000.0))
MIN_MOVE_COOLDOWN_S = 4.0

_ENV_OVERRIDES = {"daemon_url": "DEMO_DAEMON_URL", "tracking_enabled": "MUSIC_TRACKING"}
_FLOORS = (
    ("fft_size", 256), ("gain", 0.05), ("silence_rms", 1e-5), ("idle_timeout_s", 0.5),
    ("move_cooldown_s", MIN_MOVE_COOLDOWN_S), ("failure_limit", 1),
    ("max_pitch_rad", 0.02), ("max_roll_rad", 0.02), ("max_yaw_rad", 0.02),
    ("max_antenna_rad", 0.05), ("max_head_speed_rad_s", 0.1), ("max_antenna_speed_rad_s", 0.2),
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass
class MusicConfig:
    daemon_url: str = "http://127.0.0.1:8000"
    pose_endpoint: str = "auto"  # auto | set_target | goto
    input_mode: str = "line_in"  # line_in | mic
    input_device: str = "auto"
    sample_rate: int = 16000
    channels: int = 1
    fps: float = 25.0
    fft_size: int = 1024
    gain: float = 1.0
    silence_rms: float = 0.012
    idle_timeout_s: float = 5.0
    beat_ratio: float = 1.75
    beat_min_energy: float = 0.25
    beat_refractory_s: float = 0.22
    move_warmup_s: float = 0.6
    move_min_beat_strength: float = 1.35
    move_cooldown_s: float = 4.0
    move_hold_s: float = 0.8
    enable_moves: bool = True
    tracking_enabled: bool = True
    tracking_face_lost_s: float = 10.0
    scan_interval_s: float = 15.0
    gaze_interval_s: float = 8.0
    failure_limit: int = 3
    max_pitch_rad: float = 0.18
    max_roll_rad: float = 0.20
    max_yaw_rad: float = 0.22
    max_antenna_rad: float = 0.45
    max_head_speed_rad_s: float = 2.2
    max_antenna_speed_rad_s: float = 5.0
    control_host: str = "127.0.0.1"
    control_port: int = 8091

    def __post_init__(self) -> None:
        self.daemon_url = self.daemon_url.rstrip("/")
        self.fps = _clamp(float(self.fps), 10.0, 30.0)
        for name, lo in _FLOORS:
            val = getattr(self, name)
            setattr(self, name, max(lo, int(val) if isinstance(lo, int) else abs(float(val))))
        if self.input_mode not in ("line_in", "mic"):
            self.input_mode = "line_in"
        if self.pose_endpoint not in ("auto", "set_target", "goto"):
            self.pose_endpoint = "auto"

    @classmethod
    def from_env(cls) -> "MusicConfig":
        kw: dict = {}
        for f in fields(cls):
            env_name = _ENV_OVERRIDES.get(f.name, f"MUSIC_{f.name.upper()}")
            raw = os.environ.get(env_name)
            if f.name == "input_device" and not raw:
                raw = os.environ.get("OVA_INPUT_DEVICE")
            if raw in (None, ""):
                continue
            default = f.default
            if isinstance(default, bool):
                kw[f.name] = raw.strip().lower() not in ("0", "false", "no", "off")
            elif isinstance(default, int):
                kw[f.name] = int(raw)
            elif isinstance(default, float):
                kw[f.name] = float(raw)
            else:
                kw[f.name] = raw.strip().lower() if f.name in ("input_mode", "pose_endpoint") else raw
        if kw.get("input_mode") == "mic" and "silence_rms" not in kw:
            kw["silence_rms"] = 0.025
        return cls(**kw)


@dataclass(frozen=True)
class BandFeatures:
    rms: float
    low: float
    mid: float
    high: float
    noise_floor: float
    active: bool
    beat: bool
    beat_strength: float


@dataclass(frozen=True)
class Pose:
    pitch: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0
    antenna_left: float = 0.0
    antenna_right: float = 0.0


@dataclass(frozen=True)
class StepReport:
    t: float
    mode: str
    tracking_on: bool
    features: BandFeatures
    pose: Pose
    triggered_move: str | None = None


class BandAnalyzer:
    """Real-time 3-band FFT analyzer with EMA noise floor and beat detection."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg = cfg
        self._win = np.hanning(cfg.fft_size).astype(np.float32)
        self._scale = 2.0 / (float(np.sum(self._win)) or 1.0)
        freqs = np.fft.rfftfreq(cfg.fft_size, d=1.0 / cfg.sample_rate)
        self._masks = [
            (freqs >= lo) & (freqs <= hi if i == 2 else freqs < hi)
            for i, (lo, hi) in enumerate(BANDS_HZ)
        ]
        self._noise_rms = self._low_ema = self._rms_ema = 0.0
        self._noise_bands = np.zeros(3, dtype=np.float64)
        self._band_peaks = np.full(3, 0.05, dtype=np.float64)
        self._last_beat_at = -1e9
        self._frames = 0

    def analyze(self, samples: np.ndarray, now: float) -> BandFeatures:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = self.cfg.fft_size
        frame = np.pad(arr, (n - arr.size, 0)) if arr.size < n else arr[-n:]
        frame = frame - float(np.mean(frame))
        rms = float(np.sqrt(np.mean(frame * frame)))

        mag = self._scale * np.abs(np.fft.rfft(frame * self._win))
        raw = np.array([float(np.sqrt(np.mean(mag[m] ** 2))) if np.any(m) else 0.0 for m in self._masks])

        mic = self.cfg.input_mode == "mic"
        if self._frames == 0:
            k = 0.8 if mic else 0.15
            self._noise_rms, self._noise_bands = rms * k, raw * k
            self._low_ema, self._rms_ema = max(raw[0], 0.02), max(rms, 0.03)
        self._frames += 1

        a_down, a_up, floor_mult = (0.25, 0.04, 1.35) if mic else (0.15, 0.005, 0.5)
        rms_cap = max(self.cfg.silence_rms * 2.0, self._noise_rms * 1.4) if mic else self.cfg.silence_rms
        if rms < self._noise_rms:
            self._noise_rms += a_down * (rms - self._noise_rms)
        elif not mic or rms < rms_cap:
            self._noise_rms += a_up * (min(rms, rms_cap) - self._noise_rms)

        down = raw < self._noise_bands
        if mic:
            up = (~down) & (raw < self._noise_bands * 1.4 + 1e-4)
            self._noise_bands = np.where(down, self._noise_bands + a_down * (raw - self._noise_bands),
                                         np.where(up, self._noise_bands + a_up * (raw - self._noise_bands), self._noise_bands))
        else:
            self._noise_bands = np.where(down, self._noise_bands + a_down * (raw - self._noise_bands),
                                         self._noise_bands + a_up * (np.minimum(raw, 0.01) - self._noise_bands))

        active_thresh = max(self.cfg.silence_rms, self._noise_rms * 1.55) if mic else self.cfg.silence_rms
        net = np.maximum(0.0, raw - floor_mult * self._noise_bands)
        self._band_peaks = np.maximum(np.maximum(0.985 * self._band_peaks, 0.02), max(float(np.max(net)), 0.02))
        low_n, mid_n, high_n = (float(x) for x in np.tanh((net / max(float(np.max(self._band_peaks)), 1e-5)) * 1.65 * self.cfg.gain))
        active = rms >= active_thresh

        low_ratio, rms_ratio = net[0] / max(self._low_ema, 1e-4), rms / max(self._rms_ema, 1e-4)
        beat_strength = max(low_ratio / self.cfg.beat_ratio, rms_ratio / (self.cfg.beat_ratio * 1.35))
        is_beat = False
        if active and self._frames >= 4 and (now - self._last_beat_at) >= self.cfg.beat_refractory_s:
            if (low_ratio >= self.cfg.beat_ratio and low_n >= self.cfg.beat_min_energy) or (
                rms_ratio >= self.cfg.beat_ratio * 1.35 and rms >= active_thresh * 2.5
            ):
                is_beat, self._last_beat_at = True, now

        self._low_ema = 0.88 * self._low_ema + 0.12 * float(net[0])
        self._rms_ema = 0.88 * self._rms_ema + 0.12 * rms
        return BandFeatures(rms, low_n, mid_n, high_n, float(self._noise_rms), active, is_beat, float(beat_strength))


class RhythmMapper:
    """Maps 3-band FFT energy + beat pulses into bounded, slew-limited poses."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg, self.current_pose = cfg, Pose()
        self._phases = [0.0, 0.0, 0.0, 0.0]
        self._beat_env = self._s_low = self._s_mid = self._s_high = 0.0

    def reset_neutral(self) -> None:
        self._beat_env = self._s_low = self._s_mid = self._s_high = 0.0
        self.current_pose = Pose()

    def _limit(self, target: Pose, dt: float) -> Pose:
        mh, ma = self.cfg.max_head_speed_rad_s * dt, self.cfg.max_antenna_speed_rad_s * dt
        bounds = (self.cfg.max_pitch_rad, self.cfg.max_roll_rad, self.cfg.max_yaw_rad, self.cfg.max_antenna_rad, self.cfg.max_antenna_rad)
        steps = (mh, mh, mh, ma, ma)
        cur = (self.current_pose.pitch, self.current_pose.roll, self.current_pose.yaw, self.current_pose.antenna_left, self.current_pose.antenna_right)
        tgt = (target.pitch, target.roll, target.yaw, target.antenna_left, target.antenna_right)
        self.current_pose = Pose(*(_clamp(c + _clamp(_clamp(t, -b, b) - c, -s, s), -b, b) for c, t, b, s in zip(cur, tgt, bounds, steps)))
        return self.current_pose

    def step(self, f: BandFeatures, dt: float, active: bool) -> Pose:
        dt = max(1e-3, float(dt))
        if not active:
            d = math.exp(-dt / 0.25)
            self._beat_env *= math.exp(-dt / 0.14)
            self._s_low, self._s_mid, self._s_high = self._s_low * d, self._s_mid * d, self._s_high * d
            return self._limit(Pose(), dt)

        a = 1.0 - math.exp(-dt / 0.08)
        self._s_low += a * (f.low - self._s_low)
        self._s_mid += a * (f.mid - self._s_mid)
        self._s_high += a * (f.high - self._s_high)
        self._beat_env = min(1.0, max(self._beat_env, 0.85)) if f.beat else self._beat_env * math.exp(-dt / 0.14)

        rates = (1.8 + self._s_low, 0.9 + 1.1 * self._s_mid, 1.3 + 1.5 * self._s_high, 5.2)
        self._phases = [p + 2.0 * math.pi * r * dt for p, r in zip(self._phases, rates)]
        pitch = _clamp(0.45 * math.sin(self._phases[0]) * self._s_low + 0.75 * self._beat_env + 0.35 * self._s_low, -1.0, 1.0) * self.cfg.max_pitch_rad
        roll = math.sin(self._phases[1]) * self._s_mid * self.cfg.max_roll_rad
        yaw = math.sin(self._phases[2]) * self._s_high * self.cfg.max_yaw_rad
        ant_beat = (0.45 * self._s_low + 0.55 * self._beat_env) * (0.75 * self.cfg.max_antenna_rad)
        ant_shim = math.sin(self._phases[3]) * self._s_high * (0.25 * self.cfg.max_antenna_rad)
        return self._limit(Pose(pitch, roll, yaw, ant_beat + ant_shim, ant_beat - ant_shim), dt)


class DaemonClient:
    """Thin HTTP client for reachy-mini-daemon."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg, self._use_set_target = cfg, cfg.pose_endpoint != "goto"

    def _req(self, method: str, path: str, body: dict | None = None, timeout: float = 5.0) -> dict | list:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.cfg.daemon_url}{path}", data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"daemon {method} {path}: HTTP {exc.code}") from exc

    def _try(self, method: str, path: str, body: dict | None = None, timeout: float = 5.0, default=None):
        try:
            return self._req(method, path, body, timeout)
        except Exception as exc:
            log.debug("daemon %s %s failed: %s", method, path, exc)
            return default

    def _goto(self, head: dict, ants: list[float], duration: float, interp: str = "minjerk", body_yaw: float | None = None, timeout: float = 5.0) -> None:
        payload: dict = {"head_pose": head, "antennas": ants, "duration": duration, "interpolation": interp}
        if body_yaw is not None:
            payload["body_yaw"] = body_yaw
        self._req("POST", "/api/move/goto", payload, timeout=timeout)

    def backend_ready(self) -> bool:
        return self._try("GET", "/api/state/full", timeout=3.0) is not None

    def ensure_backend(self, wait_cycles: int = 60) -> bool:
        for _ in range(wait_cycles):
            try:
                with urllib.request.urlopen(f"{self.cfg.daemon_url}/", timeout=3.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2.0)
        self._try("POST", "/api/daemon/start?wake_up=true", timeout=8.0)
        for _ in range(wait_cycles):
            if self.backend_ready():
                return True
            time.sleep(2.0)
        return False

    def ensure_motors(self) -> None:
        st = self._try("GET", "/api/motors/status", timeout=5.0, default={})
        if not (isinstance(st, dict) and st.get("mode") in ("enabled", "MotorControlMode.Enabled")):
            self._try("POST", "/api/motors/set_mode/enabled", timeout=8.0)

    def recover_backend(self) -> bool:
        log.warning("daemon unhealthy; requesting backend restart")
        self._try("POST", "/api/daemon/restart", timeout=8.0)
        if not self.ensure_backend(wait_cycles=45):
            return False
        self.ensure_motors()
        return True

    def enable_tracking(self) -> bool:
        if not self.cfg.tracking_enabled:
            return False
        resp = self._try("POST", "/api/media/tracking/enable", {"weight": 1.0}, timeout=5.0, default={})
        return isinstance(resp, dict) and bool(resp.get("enabled"))

    def disable_tracking(self) -> bool:
        return self._try("POST", "/api/media/tracking/disable", timeout=5.0) is not None

    def face_detected(self) -> bool:
        resp = self._try("GET", "/api/media/tracking/face", timeout=3.0, default={})
        return isinstance(resp, dict) and bool((resp.get("face_target") or {}).get("detected"))

    def move_running(self) -> bool:
        running = self._try("GET", "/api/move/running", timeout=3.0, default=[])
        return bool(running) if isinstance(running, list) else False

    def set_pose(self, pose: Pose, duration: float = 0.04) -> None:
        head = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": round(pose.roll, 5), "pitch": round(pose.pitch, 5), "yaw": round(pose.yaw, 5)}
        ants = [round(pose.antenna_left, 5), round(pose.antenna_right, 5)]
        if self._use_set_target:
            try:
                self._req("POST", "/api/move/set_target", {"target_head_pose": head, "target_antennas": ants}, timeout=1.5)
                return
            except RuntimeError as exc:
                if self.cfg.pose_endpoint == "auto" and any(c in str(exc) for c in ("HTTP 404", "HTTP 405", "HTTP 422")):
                    self._use_set_target = False
                else:
                    raise
        self._goto(head, ants, max(0.04, round(duration, 4)), interp="linear", timeout=2.0)

    def neutral(self, duration: float = 0.8) -> None:
        self._goto({"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, [0.0, 0.0], duration, body_yaw=0.0)

    def gaze_wander(self) -> None:
        u = random.uniform
        self._goto({"x": 0.0, "y": 0.0, "z": 0.0, "roll": u(-0.03, 0.03), "pitch": u(-0.02, 0.03), "yaw": u(-0.05, 0.05)}, [u(-0.06, 0.06), u(-0.06, 0.06)], 1.4)

    def play_move(self, move: str) -> None:
        if move in UNSAFE_IK_MOVES:
            raise ValueError(f"refusing unsafe IK move: {move}")
        self._req("POST", f"/api/move/play/recorded-move-dataset/{EMOTIONS}/{move}", timeout=8.0)


class DryRunClient:
    """In-memory daemon stand-in for offline --dry-run and unit tests."""

    def __init__(self, tracking_enabled: bool = True) -> None:
        self.tracking_enabled, self.tracking_on = tracking_enabled, False
        self.events: list[tuple] = []

    def enable_tracking(self) -> bool:
        if not self.tracking_enabled:
            return False
        self.tracking_on = True
        self.events.append(("tracking", True))
        return True

    def disable_tracking(self) -> bool:
        self.tracking_on = False
        self.events.append(("tracking", False))
        return True

    def face_detected(self) -> bool: return False
    def move_running(self) -> bool: return False
    def set_pose(self, pose: Pose, duration: float = 0.04) -> None: self.events.append(("pose", pose))
    def neutral(self, duration: float = 0.8) -> None: self.events.append(("neutral",))
    def gaze_wander(self) -> None: self.events.append(("gaze",))
    def recover_backend(self) -> bool: self.events.append(("recover",)); return True

    def play_move(self, move: str) -> None:
        if move in UNSAFE_IK_MOVES:
            raise ValueError(f"refusing unsafe IK move: {move}")
        self.events.append(("move", move))


class MusicController:
    """Coordinates FFT rhythm, idle tracking mutual exclusion, and self-healing."""

    def __init__(self, cfg: MusicConfig, client: DaemonClient | DryRunClient) -> None:
        self.cfg, self.client = cfg, client
        self.analyzer, self.mapper = BandAnalyzer(cfg), RhythmMapper(cfg)
        self.mode, self.mode_override = "idle", "auto"
        self.tracking_on = self._tracking_paused_for_rhythm = False
        self._silent_since = self._rhythm_started_at = self._face_lost_at = None
        self._last_move_at = self._move_hold_until = self._last_idle_check = self._last_scan = self._last_gaze = -1e9
        self._last_heartbeat = 0.0
        self.failures = self.beat_count = self.move_count = self._deck_idx = 0
        self.last_features = BandFeatures(0.0, 0.0, 0.0, 0.0, 0.0, False, False, 0.0)
        self._deck = [m for m in SAFE_MOVES if m not in UNSAFE_IK_MOVES]
        self._lock = threading.Lock()

    def status_snapshot(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode, "mode_override": self.mode_override, "tracking_on": self.tracking_on,
                "input_mode": self.cfg.input_mode, "gain": self.cfg.gain, "silence_rms": self.cfg.silence_rms,
                "idle_timeout_s": self.cfg.idle_timeout_s, "beat_count": self.beat_count,
                "move_count": self.move_count, "failures": self.failures,
                "features": asdict(self.last_features), "pose": asdict(self.mapper.current_pose),
            }

    def update_runtime_config(self, payload: dict) -> dict:
        with self._lock:
            for k, lo in (("gain", 0.05), ("silence_rms", 1e-5), ("idle_timeout_s", 0.5)):
                if k in payload:
                    setattr(self.cfg, k, max(lo, float(payload[k])))
            if payload.get("input_mode") in ("line_in", "mic"):
                self.cfg.input_mode = str(payload["input_mode"])
            if payload.get("mode_override") in ("auto", "rhythm", "idle"):
                self.mode_override = str(payload["mode_override"])
        return self.status_snapshot()

    def _enter_rhythm(self, now: float) -> bool:
        if not self._tracking_paused_for_rhythm:
            if not self.client.disable_tracking():
                return False
            self.tracking_on, self._tracking_paused_for_rhythm, self._face_lost_at = False, True, None
        if self.mode != "rhythm":
            log.info("mode %s -> rhythm", self.mode)
            self.mode, self._rhythm_started_at = "rhythm", now
        return True

    def _enter_idle(self, now: float) -> None:
        if self.mode == "idle":
            return
        log.info("mode %s -> idle (silent >= %.1fs)", self.mode, self.cfg.idle_timeout_s)
        self.client.neutral(duration=0.8)
        self.mapper.reset_neutral()
        self.mode, self._tracking_paused_for_rhythm = "idle", False
        self._last_gaze = self._last_scan = self._last_idle_check = now
        if self.cfg.tracking_enabled:
            self.tracking_on = self.client.enable_tracking()
            self._face_lost_at = now if self.tracking_on else None

    def _step_idle_perception(self, now: float) -> None:
        if now - self._last_idle_check < 1.0:
            return
        self._last_idle_check = now
        if self.tracking_on:
            if self.client.face_detected():
                self._face_lost_at = None
            elif self._face_lost_at is None:
                self._face_lost_at = now
            elif now - self._face_lost_at >= self.cfg.tracking_face_lost_s:
                self.client.disable_tracking()
                self.tracking_on, self._face_lost_at = False, None
                self._last_scan = self._last_gaze = now
        elif self.cfg.tracking_enabled and (now - self._last_scan) >= self.cfg.scan_interval_s:
            self._last_scan = now
            if self.client.enable_tracking():
                self.tracking_on, self._face_lost_at = True, now
        elif (now - self._last_gaze) >= self.cfg.gaze_interval_s:
            self.client.gaze_wander()
            self._last_gaze = now

    def step(self, samples: np.ndarray, dt: float, now: float) -> StepReport:
        with self._lock:
            f = self.analyzer.analyze(samples, now)
            self.last_features = f
            self.beat_count += int(f.beat)
            triggered_move, pose = None, self.mapper.current_pose

            if now - self._last_heartbeat >= 60.0:
                log.info("heartbeat mode=%s tracking=%s rms=%.4f beats=%d moves=%d",
                         self.mode, self.tracking_on, f.rms, self.beat_count, self.move_count)
                self._last_heartbeat = now

            want_rhythm = (f.active or f.beat) if self.mode_override == "auto" else (self.mode_override == "rhythm")
            try:
                if want_rhythm:
                    self._silent_since = None
                    if self._enter_rhythm(now):
                        elapsed = 0.0 if self._rhythm_started_at is None else now - self._rhythm_started_at
                        if (
                            self.cfg.enable_moves and f.beat and f.beat_strength >= self.cfg.move_min_beat_strength
                            and elapsed >= self.cfg.move_warmup_s and (now - self._last_move_at) >= self.cfg.move_cooldown_s
                            and now >= self._move_hold_until and not self.client.move_running()
                        ):
                            move = self._deck[self._deck_idx % len(self._deck)]
                            self._deck_idx += 1
                            self.client.play_move(move)
                            self._last_move_at, self._move_hold_until = now, now + self.cfg.move_hold_s
                            self.move_count += 1
                            triggered_move = move
                        elif now >= self._move_hold_until and not self.client.move_running():
                            pose = self.mapper.step(f, dt, active=True)
                            self.client.set_pose(pose, duration=dt)
                else:
                    self._silent_since = now if self._silent_since is None else self._silent_since
                    move_busy = now < self._move_hold_until or self.client.move_running()
                    if move_busy:
                        pose = self.mapper.current_pose
                    elif self.mode_override == "idle" or (now - self._silent_since) >= self.cfg.idle_timeout_s:
                        self._enter_idle(now)
                        self._step_idle_perception(now)
                        pose = self.mapper.current_pose
                    elif self.mode == "rhythm":
                        pose = self.mapper.step(f, dt, active=False)
                        self.client.set_pose(pose, duration=dt)
                self.failures = 0
            except (TimeoutError, urllib.error.URLError, RuntimeError, OSError) as exc:
                self.failures += 1
                log.warning("music cycle failed (%d/%d): %s", self.failures, self.cfg.failure_limit, exc)
                if self.failures >= self.cfg.failure_limit:
                    self.tracking_on = self._tracking_paused_for_rhythm = False
                    self.client.recover_backend()
                    self.failures = 0
            return StepReport(now, self.mode, self.tracking_on, f, pose, triggered_move)


class AlsaMusicCapture:
    """Streaming ALSA PCM capture via arecord with overlapping FFT ring buffer."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg, self.device = cfg, self._pick_device(cfg.input_device)
        # Reachy Mini Wireless dsnoop (reachymini_audio_src) requires stereo capture (-c 2).
        self.channels = 2 if (self.device == "reachymini_audio_src" and cfg.channels == 1) else cfg.channels
        self.hop_bytes = max(128, int(round(cfg.sample_rate / cfg.fps))) * self.channels * 2
        self._ring = np.zeros(cfg.fft_size, dtype=np.float32)
        self.proc = subprocess.Popen(
            ["arecord", "-q", "-D", self.device, "-t", "raw", "-f", "S16_LE", "-r", str(cfg.sample_rate), "-c", str(self.channels)],
            stdout=subprocess.PIPE,
        )
        assert self.proc.stdout is not None
        self._sel = selectors.DefaultSelector()
        self._sel.register(self.proc.stdout, selectors.EVENT_READ)
        os.set_blocking(self.proc.stdout.fileno(), False)

    @staticmethod
    def _pick_device(preferred: str) -> str:
        if preferred and preferred != "auto":
            return preferred
        try:
            names = {ln.strip() for ln in subprocess.run(["arecord", "-L"], capture_output=True, text=True, timeout=5).stdout.splitlines()}
            return next((c for c in ("reachymini_audio_src", "default", "plughw:0,0") if c in names), "default")
        except Exception:
            return "default"

    def read_window(self, timeout_s: float = 5.0) -> np.ndarray:
        assert self.proc.stdout is not None
        buf, deadline = bytearray(), time.monotonic() + timeout_s
        while len(buf) < self.hop_bytes:
            rem = deadline - time.monotonic()
            if rem <= 0 or not self._sel.select(rem):
                raise TimeoutError("audio capture stalled")
            chunk = os.read(self.proc.stdout.fileno(), self.hop_bytes - len(buf))
            if not chunk:
                raise RuntimeError(f"arecord closed (exit={self.proc.poll()})")
            buf.extend(chunk)
        pcm = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
        if self.channels > 1:
            pcm = pcm.reshape(-1, self.channels).mean(axis=1)
        self._ring = pcm[-self._ring.size :].copy() if pcm.size >= self._ring.size else np.concatenate([self._ring[pcm.size :], pcm])
        return self._ring.copy()

    def close(self) -> None:
        self._sel.close()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        if self.proc.stdout:
            self.proc.stdout.close()


def _start_control_server(controller: MusicController, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            log.debug("control http: " + fmt, *args)

        def _send(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._send(200, controller.status_snapshot()) if self.path == "/status" else self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/config":
                return self._send(404, {"error": "not found"})
            try:
                body = json.loads((self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}").decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                self._send(200, {"ok": True, "status": controller.update_runtime_config(body)})
            except Exception as exc:
                self._send(400, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def load_wav_mono(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        rate, ch, width, raw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.readframes(wf.getnframes())
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width in (2, 4):
        samples = np.frombuffer(raw, dtype="<i2" if width == 2 else "<i4").astype(np.float32) / float(1 << (width * 8 - 1))
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")
    return rate, (samples.reshape(-1, ch).mean(axis=1) if ch > 1 else samples)


def _connect_daemon(cfg: MusicConfig) -> DaemonClient:
    client = DaemonClient(cfg)
    if not client.ensure_backend():
        raise SystemExit("daemon backend not ready")
    client.ensure_motors()
    if client.disable_tracking():
        try:
            client.neutral(duration=1.0)
        except Exception:
            log.warning("initial neutral pose failed", exc_info=True)
    return client


def run_wav_analysis(wav_path: Path, cfg: MusicConfig, dry_run: bool = True, print_every: int = 5, json_out: Path | None = None) -> dict:
    rate, samples = load_wav_mono(wav_path)
    cfg.sample_rate = rate
    hop = max(1, int(round(rate / cfg.fps)))
    dt = hop / float(rate)
    client: DaemonClient | DryRunClient = DryRunClient(tracking_enabled=cfg.tracking_enabled) if dry_run else _connect_daemon(cfg)

    ctrl, reports, ring = MusicController(cfg, client), [], np.zeros(cfg.fft_size, dtype=np.float32)
    for idx in range(max(1, (samples.size + hop - 1) // hop)):
        chunk = samples[idx * hop : (idx + 1) * hop]
        chunk = np.pad(chunk, (0, hop - chunk.size)) if chunk.size < hop else chunk
        ring = chunk[-ring.size :].copy() if hop >= ring.size else np.concatenate([ring[hop:], chunk])
        reports.append(ctrl.step(ring, dt=dt, now=idx * dt))
        if not dry_run:
            time.sleep(dt)

    arr = np.array([[r.pose.pitch, r.pose.roll, r.pose.yaw, r.pose.antenna_left, r.pose.antenna_right] for r in reports], dtype=np.float64)
    max_p, max_r, max_y, max_al, max_ar = (float(x) for x in np.max(np.abs(arr), axis=0))
    max_a = max(max_al, max_ar)
    diffs = np.abs(np.diff(arr, axis=0)) / dt if len(arr) > 1 else np.zeros((1, 5))
    max_hs, max_as = float(np.max(diffs[:, :3])), float(np.max(diffs[:, 3:]))
    ok = (max_p <= cfg.max_pitch_rad + 1e-6 and max_r <= cfg.max_roll_rad + 1e-6 and max_y <= cfg.max_yaw_rad + 1e-6
          and max_a <= cfg.max_antenna_rad + 1e-6 and max_hs <= cfg.max_head_speed_rad_s + 1e-3 and max_as <= cfg.max_antenna_speed_rad_s + 1e-3)

    summary = {
        "wav": str(wav_path), "sample_rate": rate, "duration_s": round(samples.size / float(rate), 3),
        "frames": len(reports), "fps": cfg.fps, "input_mode": cfg.input_mode,
        "rhythm_frames": sum(r.mode == "rhythm" for r in reports), "idle_frames": sum(r.mode == "idle" for r in reports),
        "beats": ctrl.beat_count, "moves_triggered": [r.triggered_move for r in reports if r.triggered_move],
        "max_pitch_rad": round(max_p, 5), "max_roll_rad": round(max_r, 5), "max_yaw_rad": round(max_y, 5),
        "max_antenna_rad": round(max_a, 5), "max_head_speed_rad_s": round(max_hs, 4),
        "max_antenna_speed_rad_s": round(max_as, 4), "within_limits": ok,
    }
    print(f"WAV={wav_path.name} rate={rate}Hz duration={summary['duration_s']}s frames={len(reports)} fps={cfg.fps:.1f} mode={cfg.input_mode}")
    print(f"{'t(s)':>6} {'mode':>6} {'rms':>6} {'low':>5} {'mid':>5} {'high':>5} {'pitch':>7} {'roll':>7} {'yaw':>7} {'antL':>7} {'antR':>7} evt")
    prev_mode = None
    for i, r in enumerate(reports):
        if i % max(1, print_every) == 0 or r.features.beat or r.triggered_move or r.mode != prev_mode:
            evts = [*(["BEAT"] if r.features.beat else []), *([f"MOVE:{r.triggered_move}"] if r.triggered_move else [])]
            print(f"{r.t:6.2f} {r.mode:>6} {r.features.rms:6.3f} {r.features.low:5.2f} {r.features.mid:5.2f} {r.features.high:5.2f} "
                  f"{r.pose.pitch:+7.3f} {r.pose.roll:+7.3f} {r.pose.yaw:+7.3f} {r.pose.antenna_left:+7.3f} {r.pose.antenna_right:+7.3f} {' '.join(evts)}")
        prev_mode = r.mode
    print(f"\nSUMMARY rhythm={summary['rhythm_frames']} idle={summary['idle_frames']} beats={summary['beats']} moves={len(summary['moves_triggered'])} "
          f"max(|pitch|={max_p:.3f}/{cfg.max_pitch_rad:.2f}, |roll|={max_r:.3f}/{cfg.max_roll_rad:.2f}, |yaw|={max_y:.3f}/{cfg.max_yaw_rad:.2f}, |ant|={max_a:.3f}/{cfg.max_antenna_rad:.2f}) "
          f"max_speed(head={max_hs:.2f}/{cfg.max_head_speed_rad_s:.2f}, ant={max_as:.2f}/{cfg.max_antenna_speed_rad_s:.2f}) LIMIT_CHECK={'PASS' if ok else 'FAIL'}")
    if json_out is not None:
        json_out.write_text(json.dumps({"summary": summary, "frames": [asdict(r) for r in reports]}, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_live(cfg: MusicConfig) -> None:
    ctrl = MusicController(cfg, _connect_daemon(cfg))
    if cfg.control_port > 0:
        _start_control_server(ctrl, cfg.control_host, cfg.control_port)
    cap, dt = AlsaMusicCapture(cfg), 1.0 / cfg.fps
    try:
        while True:
            ctrl.step(cap.read_window(), dt=dt, now=time.monotonic())
    finally:
        cap.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reachy Mini offline music rhythm controller")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", choices=("line_in", "mic"))
    ap.add_argument("--fps", type=float)
    ap.add_argument("--gain", type=float)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)
    cfg = MusicConfig.from_env()
    if args.mode: cfg.input_mode = args.mode
    if args.fps is not None: cfg.fps = _clamp(args.fps, 10.0, 30.0)
    if args.gain is not None: cfg.gain = max(0.05, args.gain)
    if args.wav is not None:
        return 0 if run_wav_analysis(args.wav, cfg, dry_run=args.dry_run, print_every=args.every, json_out=args.json_out)["within_limits"] else 1
    if args.dry_run:
        raise SystemExit("--dry-run requires --wav <file.wav>")
    run_live(cfg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
