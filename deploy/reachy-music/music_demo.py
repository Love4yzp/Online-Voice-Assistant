#!/usr/bin/env python3
"""Offline music / frequency rhythm controller for Reachy Mini.

Captures audio from a USB soundcard / line-in (recommended for noisy booths)
or an ambient microphone with adaptive EMA noise floor estimation, runs a
20-30 Hz real-time 3-band FFT, and drives Reachy Mini head + antennas over the
daemon HTTP API:

  - Low band  (60-200 Hz) + beat peaks -> head pitch nod + dual antenna tap
  - Mid band  (200-1200 Hz)            -> head roll sway
  - High band (1200-4000 Hz)           -> head yaw twist + antenna shimmer
  - Strong beat / clap peaks           -> throttled (>=4s) IK-safe short moves

Mutual exclusion with daemon face tracking:
  - After MUSIC_IDLE_TIMEOUT_S (default 5s) of silence, smoothly returns to
    neutral and enables native daemon face tracking.
  - Before resuming rhythm motion, ALWAYS explicitly disables daemon tracking
    (never relying only on local tracking_on cache) so head control is never
    contested.

Offline verification (no hardware or daemon required):
  python3 deploy/reachy-music/music_demo.py --wav tests/asr_zh_smart_retail.wav --dry-run
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import random
import selectors
import subprocess
import sys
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

# Known IK-failing moves observed on Reachy Mini hardware (skip unconditionally).
UNSAFE_IK_MOVES = frozenset({
    "dance1",
    "enthusiastic1",
    "understanding2",
    "come1",
})

# Verified zero-IK-error short moves from the emotions library.
SAFE_MOVES: tuple[str, ...] = (
    "inquiring2",
    "laughing2",
    "attentive2",
    "thoughtful2",
    "thoughtful1",
)

LOW_BAND_HZ = (60.0, 200.0)
MID_BAND_HZ = (200.0, 1200.0)
HIGH_BAND_HZ = (1200.0, 4000.0)
MIN_MOVE_COOLDOWN_S = 4.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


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
    # Hard safety bounds (radians and rad/s)
    max_pitch_rad: float = 0.18
    max_roll_rad: float = 0.20
    max_yaw_rad: float = 0.22
    max_antenna_rad: float = 0.45
    max_head_speed_rad_s: float = 2.2
    max_antenna_speed_rad_s: float = 5.0
    # Optional lightweight local tuning HTTP endpoint (0 disables)
    control_host: str = "127.0.0.1"
    control_port: int = 8091

    def __post_init__(self) -> None:
        self.daemon_url = self.daemon_url.rstrip("/")
        self.fps = _clamp(float(self.fps), 10.0, 30.0)
        self.fft_size = max(256, int(self.fft_size))
        self.gain = max(0.05, float(self.gain))
        self.silence_rms = max(1e-5, float(self.silence_rms))
        self.idle_timeout_s = max(0.5, float(self.idle_timeout_s))
        self.move_cooldown_s = max(MIN_MOVE_COOLDOWN_S, float(self.move_cooldown_s))
        self.failure_limit = max(1, int(self.failure_limit))
        self.max_pitch_rad = max(0.02, abs(float(self.max_pitch_rad)))
        self.max_roll_rad = max(0.02, abs(float(self.max_roll_rad)))
        self.max_yaw_rad = max(0.02, abs(float(self.max_yaw_rad)))
        self.max_antenna_rad = max(0.05, abs(float(self.max_antenna_rad)))
        self.max_head_speed_rad_s = max(0.1, abs(float(self.max_head_speed_rad_s)))
        self.max_antenna_speed_rad_s = max(0.2, abs(float(self.max_antenna_speed_rad_s)))
        if self.input_mode not in ("line_in", "mic"):
            self.input_mode = "line_in"
        if self.pose_endpoint not in ("auto", "set_target", "goto"):
            self.pose_endpoint = "auto"

    @classmethod
    def from_env(cls) -> "MusicConfig":
        mode = os.environ.get("MUSIC_INPUT_MODE", "line_in").strip().lower()
        default_silence = 0.025 if mode == "mic" else 0.012
        input_dev = (
            os.environ.get("MUSIC_INPUT_DEVICE")
            or os.environ.get("OVA_INPUT_DEVICE")
            or "auto"
        )
        return cls(
            daemon_url=os.environ.get("DEMO_DAEMON_URL", "http://127.0.0.1:8000"),
            pose_endpoint=os.environ.get("MUSIC_POSE_ENDPOINT", "auto").strip().lower(),
            input_mode=mode if mode in ("line_in", "mic") else "line_in",
            input_device=input_dev,
            sample_rate=_env_int("MUSIC_SAMPLE_RATE", 16000),
            channels=_env_int("MUSIC_CHANNELS", 1),
            fps=_env_float("MUSIC_FPS", 25.0),
            fft_size=_env_int("MUSIC_FFT_SIZE", 1024),
            gain=_env_float("MUSIC_GAIN", 1.0),
            silence_rms=_env_float("MUSIC_SILENCE_RMS", default_silence),
            idle_timeout_s=_env_float("MUSIC_IDLE_TIMEOUT_S", 5.0),
            beat_ratio=_env_float("MUSIC_BEAT_RATIO", 1.75),
            beat_min_energy=_env_float("MUSIC_BEAT_MIN_ENERGY", 0.25),
            move_cooldown_s=_env_float("MUSIC_MOVE_COOLDOWN_S", 4.0),
            enable_moves=_env_bool("MUSIC_ENABLE_MOVES", True),
            tracking_enabled=_env_bool("MUSIC_TRACKING", True),
            tracking_face_lost_s=_env_float("MUSIC_TRACKING_FACE_LOST_S", 10.0),
            scan_interval_s=_env_float("MUSIC_SCAN_INTERVAL_S", 15.0),
            gaze_interval_s=_env_float("MUSIC_GAZE_INTERVAL_S", 8.0),
            failure_limit=_env_int("MUSIC_FAILURE_LIMIT", 3),
            max_pitch_rad=_env_float("MUSIC_MAX_PITCH_RAD", 0.18),
            max_roll_rad=_env_float("MUSIC_MAX_ROLL_RAD", 0.20),
            max_yaw_rad=_env_float("MUSIC_MAX_YAW_RAD", 0.22),
            max_antenna_rad=_env_float("MUSIC_MAX_ANTENNA_RAD", 0.45),
            max_head_speed_rad_s=_env_float("MUSIC_MAX_HEAD_SPEED_RAD_S", 2.2),
            max_antenna_speed_rad_s=_env_float("MUSIC_MAX_ANTENNA_SPEED_RAD_S", 5.0),
            control_host=os.environ.get("MUSIC_CONTROL_HOST", "127.0.0.1"),
            control_port=_env_int("MUSIC_CONTROL_PORT", 8091),
        )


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
        self._window = np.hanning(cfg.fft_size).astype(np.float32)
        self._win_norm = float(np.sum(self._window)) or 1.0
        freqs = np.fft.rfftfreq(cfg.fft_size, d=1.0 / cfg.sample_rate)
        self._low_mask = (freqs >= LOW_BAND_HZ[0]) & (freqs < LOW_BAND_HZ[1])
        self._mid_mask = (freqs >= MID_BAND_HZ[0]) & (freqs < MID_BAND_HZ[1])
        self._high_mask = (freqs >= HIGH_BAND_HZ[0]) & (freqs <= HIGH_BAND_HZ[1])

        self._noise_rms = 0.0
        self._noise_bands = np.zeros(3, dtype=np.float64)
        self._band_peaks = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        self._low_ema = 0.0
        self._rms_ema = 0.0
        self._last_beat_at = -1e9
        self._frames = 0
        self._initialized = False

    def _band_rms(self, mag: np.ndarray, mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        vals = mag[mask]
        return float(np.sqrt(np.mean(vals * vals)))

    def analyze(self, samples: np.ndarray, now: float) -> BandFeatures:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = self.cfg.fft_size
        if arr.size < n:
            padded = np.zeros(n, dtype=np.float32)
            padded[n - arr.size :] = arr
            frame = padded
        elif arr.size > n:
            frame = arr[-n:]
        else:
            frame = arr

        # Remove DC offset before RMS / FFT.
        frame = frame - float(np.mean(frame))
        rms = float(np.sqrt(np.mean(frame * frame)))

        spec = np.fft.rfft(frame * self._window)
        mag = (2.0 / self._win_norm) * np.abs(spec)
        raw = np.array(
            [
                self._band_rms(mag, self._low_mask),
                self._band_rms(mag, self._mid_mask),
                self._band_rms(mag, self._high_mask),
            ],
            dtype=np.float64,
        )

        if not self._initialized:
            self._noise_rms = rms * (0.8 if self.cfg.input_mode == "mic" else 0.15)
            self._noise_bands = raw * (0.8 if self.cfg.input_mode == "mic" else 0.15)
            self._low_ema = max(raw[0], 0.02)
            self._rms_ema = max(rms, 0.03)
            self._initialized = True
        self._frames += 1

        # Update adaptive noise floor (mic mode tracks ambient noise more aggressively).
        if self.cfg.input_mode == "mic":
            if rms < self._noise_rms:
                self._noise_rms = 0.75 * self._noise_rms + 0.25 * rms
            elif rms < max(self.cfg.silence_rms * 2.0, self._noise_rms * 1.4):
                self._noise_rms = 0.96 * self._noise_rms + 0.04 * rms
            for i in range(3):
                if raw[i] < self._noise_bands[i]:
                    self._noise_bands[i] = 0.75 * self._noise_bands[i] + 0.25 * raw[i]
                elif raw[i] < self._noise_bands[i] * 1.4 + 1e-4:
                    self._noise_bands[i] = 0.96 * self._noise_bands[i] + 0.04 * raw[i]
            floor_mult = 1.35
            active_thresh = max(self.cfg.silence_rms, self._noise_rms * 1.55)
        else:
            if rms < self._noise_rms:
                self._noise_rms = 0.85 * self._noise_rms + 0.15 * rms
            else:
                self._noise_rms = 0.995 * self._noise_rms + 0.005 * min(rms, self.cfg.silence_rms)
            for i in range(3):
                if raw[i] < self._noise_bands[i]:
                    self._noise_bands[i] = 0.85 * self._noise_bands[i] + 0.15 * raw[i]
                else:
                    self._noise_bands[i] = 0.995 * self._noise_bands[i] + 0.005 * min(raw[i], 0.01)
            floor_mult = 0.5
            active_thresh = self.cfg.silence_rms

        net = np.maximum(0.0, raw - floor_mult * self._noise_bands)

        # Normalize bands using a shared cross-band peak scale so dominant bands
        # stay clearly separated while adapting to overall track loudness.
        peak_now = max(float(np.max(net)), 0.02)
        self._band_peaks = np.maximum(0.985 * self._band_peaks, 0.02)
        self._band_peaks = np.maximum(self._band_peaks, peak_now)
        shared_scale = float(np.max(self._band_peaks))

        norm = np.tanh((net / max(shared_scale, 1e-5)) * 1.65 * self.cfg.gain)
        low_n, mid_n, high_n = float(norm[0]), float(norm[1]), float(norm[2])

        active = rms >= active_thresh

        # Beat / clap onset detection against running EMA baselines.
        low_ratio = net[0] / max(self._low_ema, 1e-4)
        rms_ratio = rms / max(self._rms_ema, 1e-4)
        beat_strength = max(low_ratio / self.cfg.beat_ratio, rms_ratio / (self.cfg.beat_ratio * 1.35))
        can_beat = self._frames >= 4 and (now - self._last_beat_at) >= self.cfg.beat_refractory_s
        is_beat = False
        if active and can_beat:
            low_hit = low_ratio >= self.cfg.beat_ratio and low_n >= self.cfg.beat_min_energy
            clap_hit = rms_ratio >= (self.cfg.beat_ratio * 1.35) and rms >= active_thresh * 2.5
            if low_hit or clap_hit:
                is_beat = True
                self._last_beat_at = now

        # Update running energy EMAs after beat comparison.
        self._low_ema = 0.88 * self._low_ema + 0.12 * float(net[0])
        self._rms_ema = 0.88 * self._rms_ema + 0.12 * rms

        return BandFeatures(
            rms=rms,
            low=low_n,
            mid=mid_n,
            high=high_n,
            noise_floor=float(self._noise_rms),
            active=active,
            beat=is_beat,
            beat_strength=float(beat_strength),
        )


class PoseLimiter:
    """Enforces hard angle bounds and per-frame angular velocity limits."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg = cfg
        self.current = Pose()

    def reset(self, pose: Pose | None = None) -> None:
        self.current = pose if pose is not None else Pose()

    def apply(self, target: Pose, dt: float) -> Pose:
        dt = max(1e-3, float(dt))
        max_head_step = self.cfg.max_head_speed_rad_s * dt
        max_ant_step = self.cfg.max_antenna_speed_rad_s * dt

        def _limit(cur: float, tgt: float, max_abs: float, max_step: float) -> float:
            clamped_tgt = _clamp(tgt, -max_abs, max_abs)
            step = _clamp(clamped_tgt - cur, -max_step, max_step)
            return _clamp(cur + step, -max_abs, max_abs)

        next_pose = Pose(
            pitch=_limit(self.current.pitch, target.pitch, self.cfg.max_pitch_rad, max_head_step),
            roll=_limit(self.current.roll, target.roll, self.cfg.max_roll_rad, max_head_step),
            yaw=_limit(self.current.yaw, target.yaw, self.cfg.max_yaw_rad, max_head_step),
            antenna_left=_limit(
                self.current.antenna_left,
                target.antenna_left,
                self.cfg.max_antenna_rad,
                max_ant_step,
            ),
            antenna_right=_limit(
                self.current.antenna_right,
                target.antenna_right,
                self.cfg.max_antenna_rad,
                max_ant_step,
            ),
        )
        self.current = next_pose
        return next_pose


class RhythmMapper:
    """Maps 3-band FFT energy + beat pulses into smooth head/antenna targets."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg = cfg
        self._limiter = PoseLimiter(cfg)
        self._low_phase = 0.0
        self._mid_phase = 0.0
        self._high_phase = 0.0
        self._shimmer_phase = 0.0
        self._beat_env = 0.0
        self._smooth_low = 0.0
        self._smooth_mid = 0.0
        self._smooth_high = 0.0

    @property
    def current_pose(self) -> Pose:
        return self._limiter.current

    def reset_neutral(self) -> None:
        self._beat_env = 0.0
        self._smooth_low = 0.0
        self._smooth_mid = 0.0
        self._smooth_high = 0.0
        self._limiter.reset(Pose())

    def step(self, features: BandFeatures, dt: float, active: bool) -> Pose:
        dt = max(1e-3, float(dt))
        if not active:
            self._beat_env *= math.exp(-dt / 0.14)
            self._smooth_low *= math.exp(-dt / 0.25)
            self._smooth_mid *= math.exp(-dt / 0.25)
            self._smooth_high *= math.exp(-dt / 0.25)
            return self._limiter.apply(Pose(), dt)

        # Smooth band envelopes to remove single-frame jitter.
        alpha = 1.0 - math.exp(-dt / 0.08)
        self._smooth_low += alpha * (features.low - self._smooth_low)
        self._smooth_mid += alpha * (features.mid - self._smooth_mid)
        self._smooth_high += alpha * (features.high - self._smooth_high)

        if features.beat:
            self._beat_env = min(1.0, max(self._beat_env, 0.85))
        else:
            self._beat_env *= math.exp(-dt / 0.14)

        # Phase oscillators advance continuously to produce natural motion.
        self._low_phase += 2.0 * math.pi * (1.8 + 1.0 * self._smooth_low) * dt
        self._mid_phase += 2.0 * math.pi * (0.9 + 1.1 * self._smooth_mid) * dt
        self._high_phase += 2.0 * math.pi * (1.3 + 1.5 * self._smooth_high) * dt
        self._shimmer_phase += 2.0 * math.pi * 5.2 * dt

        # Low band + beat -> pitch nod + synchronous dual antenna tap.
        nod_wave = 0.45 * math.sin(self._low_phase) * self._smooth_low
        pitch_norm = _clamp(nod_wave + 0.75 * self._beat_env + 0.35 * self._smooth_low, -1.0, 1.0)
        pitch = pitch_norm * self.cfg.max_pitch_rad

        # Mid band -> roll left-right sway.
        roll = math.sin(self._mid_phase) * self._smooth_mid * self.cfg.max_roll_rad

        # High band -> yaw twist + differential antenna shimmer.
        yaw = math.sin(self._high_phase) * self._smooth_high * self.cfg.max_yaw_rad

        ant_beat = (0.45 * self._smooth_low + 0.55 * self._beat_env) * (0.75 * self.cfg.max_antenna_rad)
        ant_shimmer = math.sin(self._shimmer_phase) * self._smooth_high * (0.25 * self.cfg.max_antenna_rad)
        antenna_left = ant_beat + ant_shimmer
        antenna_right = ant_beat - ant_shimmer

        return self._limiter.apply(
            Pose(
                pitch=pitch,
                roll=roll,
                yaw=yaw,
                antenna_left=antenna_left,
                antenna_right=antenna_right,
            ),
            dt,
        )


class DaemonClient:
    """Thin HTTP client for reachy-mini-daemon, compatible with demo.py v2."""

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg = cfg
        self._use_set_target = cfg.pose_endpoint != "goto"

    def _req(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        timeout: float = 5.0,
    ) -> dict | list:
        url = f"{self.cfg.daemon_url}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"daemon {method} {path}: HTTP {exc.code}") from exc

    def backend_ready(self) -> bool:
        try:
            self._req("GET", "/api/state/full", timeout=3.0)
            return True
        except Exception:
            return False

    def ensure_backend(self, wait_cycles: int = 60) -> bool:
        for _ in range(wait_cycles):
            try:
                with urllib.request.urlopen(f"{self.cfg.daemon_url}/", timeout=3.0) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2.0)

        try:
            self._req("POST", "/api/daemon/start?wake_up=true", timeout=8.0)
        except Exception as exc:
            log.debug("daemon start request: %s", exc)

        for _ in range(wait_cycles):
            if self.backend_ready():
                return True
            time.sleep(2.0)
        return False

    def ensure_motors(self) -> None:
        try:
            status = self._req("GET", "/api/motors/status", timeout=5.0)
            if isinstance(status, dict) and status.get("mode") in (
                "enabled",
                "MotorControlMode.Enabled",
            ):
                return
            self._req("POST", "/api/motors/set_mode/enabled", timeout=8.0)
            log.info("motors enabled")
        except Exception as exc:
            log.warning("motor enable failed: %s", exc)

    def recover_backend(self) -> bool:
        log.warning("daemon backend unhealthy; requesting backend restart")
        try:
            self._req("POST", "/api/daemon/restart", timeout=8.0)
        except Exception as exc:
            log.warning("daemon restart request failed: %s", exc)
        if not self.ensure_backend(wait_cycles=45):
            return False
        self.ensure_motors()
        log.info("daemon backend recovered")
        return True

    def enable_tracking(self) -> bool:
        if not self.cfg.tracking_enabled:
            return False
        try:
            resp = self._req("POST", "/api/media/tracking/enable", {"weight": 1.0}, timeout=5.0)
            return isinstance(resp, dict) and bool(resp.get("enabled"))
        except Exception as exc:
            log.warning("tracking enable failed: %s", exc)
            return False

    def disable_tracking(self) -> bool:
        try:
            self._req("POST", "/api/media/tracking/disable", timeout=5.0)
            return True
        except Exception as exc:
            log.warning("tracking disable failed: %s", exc)
            return False

    def face_detected(self) -> bool:
        try:
            resp = self._req("GET", "/api/media/tracking/face", timeout=3.0)
            return isinstance(resp, dict) and bool((resp.get("face_target") or {}).get("detected"))
        except Exception:
            return False

    def move_running(self) -> bool:
        try:
            running = self._req("GET", "/api/move/running", timeout=3.0)
            return bool(running) if isinstance(running, list) else False
        except Exception:
            return False

    def set_pose(self, pose: Pose, duration: float = 0.04) -> None:
        head = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": round(pose.roll, 5),
            "pitch": round(pose.pitch, 5),
            "yaw": round(pose.yaw, 5),
        }
        antennas = [round(pose.antenna_left, 5), round(pose.antenna_right, 5)]
        if self._use_set_target:
            try:
                self._req(
                    "POST",
                    "/api/move/set_target",
                    {"target_head_pose": head, "target_antennas": antennas},
                    timeout=1.5,
                )
                return
            except RuntimeError as exc:
                if self.cfg.pose_endpoint == "auto" and any(
                    code in str(exc) for code in ("HTTP 404", "HTTP 405", "HTTP 422")
                ):
                    log.info("falling back from /api/move/set_target to /api/move/goto")
                    self._use_set_target = False
                else:
                    raise
        self._req(
            "POST",
            "/api/move/goto",
            {
                "head_pose": head,
                "antennas": antennas,
                "duration": max(0.04, round(duration, 4)),
                "interpolation": "linear",
            },
            timeout=2.0,
        )

    def neutral(self, duration: float = 0.8) -> None:
        self._req(
            "POST",
            "/api/move/goto",
            {
                "head_pose": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "antennas": [0.0, 0.0],
                "body_yaw": 0.0,
                "duration": duration,
                "interpolation": "minjerk",
            },
            timeout=5.0,
        )

    def gaze_wander(self) -> None:
        self._req(
            "POST",
            "/api/move/goto",
            {
                "head_pose": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "roll": random.uniform(-0.03, 0.03),
                    "pitch": random.uniform(-0.02, 0.03),
                    "yaw": random.uniform(-0.05, 0.05),
                },
                "antennas": [random.uniform(-0.06, 0.06), random.uniform(-0.06, 0.06)],
                "duration": 1.4,
                "interpolation": "minjerk",
            },
            timeout=5.0,
        )

    def play_move(self, move: str) -> None:
        if move in UNSAFE_IK_MOVES:
            raise ValueError(f"refusing unsafe IK move: {move}")
        self._req(
            "POST",
            f"/api/move/play/recorded-move-dataset/{EMOTIONS}/{move}",
            timeout=8.0,
        )
        log.info("playing IK-safe music accent move=%s", move)


class DryRunClient:
    """In-memory stand-in for offline --dry-run and unit verification."""

    def __init__(self, tracking_enabled: bool = True) -> None:
        self.tracking_enabled = tracking_enabled
        self.events: list[tuple] = []
        self.poses: list[Pose] = []
        self.moves: list[str] = []
        self.tracking_on = False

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

    def face_detected(self) -> bool:
        return False

    def move_running(self) -> bool:
        return False

    def set_pose(self, pose: Pose, duration: float = 0.04) -> None:
        self.poses.append(pose)
        self.events.append(("pose", pose))

    def neutral(self, duration: float = 0.8) -> None:
        self.poses.append(Pose())
        self.events.append(("neutral",))

    def gaze_wander(self) -> None:
        self.events.append(("gaze",))

    def play_move(self, move: str) -> None:
        if move in UNSAFE_IK_MOVES:
            raise ValueError(f"refusing unsafe IK move: {move}")
        self.moves.append(move)
        self.events.append(("move", move))

    def recover_backend(self) -> bool:
        self.events.append(("recover",))
        return True


class MusicController:
    """Coordinates FFT rhythm, idle tracking mutual exclusion, and self-healing."""

    def __init__(self, cfg: MusicConfig, client: DaemonClient | DryRunClient) -> None:
        self.cfg = cfg
        self.client = client
        self.analyzer = BandAnalyzer(cfg)
        self.mapper = RhythmMapper(cfg)

        self.mode = "idle"
        self.mode_override = "auto"  # auto | rhythm | idle
        self.tracking_on = False
        self._tracking_paused_for_rhythm = False
        self._silent_since: float | None = None
        self._rhythm_started_at: float | None = None
        self._last_move_at = -1e9
        self._move_hold_until = -1e9
        self._last_idle_check = -1e9
        self._last_scan = -1e9
        self._last_gaze = -1e9
        self._face_lost_at: float | None = None
        self._last_heartbeat = 0.0
        self.failures = 0
        self.beat_count = 0
        self.move_count = 0
        self.last_features = BandFeatures(0.0, 0.0, 0.0, 0.0, 0.0, False, False, 0.0)

        self._deck = [m for m in SAFE_MOVES if m not in UNSAFE_IK_MOVES]
        self._deck_idx = 0
        self._lock = threading.Lock()

    def _next_safe_move(self) -> str:
        move = self._deck[self._deck_idx % len(self._deck)]
        self._deck_idx += 1
        return move

    def status_snapshot(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "mode_override": self.mode_override,
                "tracking_on": self.tracking_on,
                "input_mode": self.cfg.input_mode,
                "gain": self.cfg.gain,
                "silence_rms": self.cfg.silence_rms,
                "idle_timeout_s": self.cfg.idle_timeout_s,
                "beat_count": self.beat_count,
                "move_count": self.move_count,
                "failures": self.failures,
                "features": asdict(self.last_features),
                "pose": asdict(self.mapper.current_pose),
            }

    def update_runtime_config(self, payload: dict) -> dict:
        with self._lock:
            if "gain" in payload:
                self.cfg.gain = max(0.05, float(payload["gain"]))
            if "silence_rms" in payload:
                self.cfg.silence_rms = max(1e-5, float(payload["silence_rms"]))
            if "idle_timeout_s" in payload:
                self.cfg.idle_timeout_s = max(0.5, float(payload["idle_timeout_s"]))
            if "input_mode" in payload and payload["input_mode"] in ("line_in", "mic"):
                self.cfg.input_mode = str(payload["input_mode"])
            if "mode_override" in payload and payload["mode_override"] in ("auto", "rhythm", "idle"):
                self.mode_override = str(payload["mode_override"])
        return self.status_snapshot()

    def _enter_rhythm(self, now: float) -> bool:
        """Explicitly disable daemon tracking before any rhythm head command."""
        if not self._tracking_paused_for_rhythm:
            if not self.client.disable_tracking():
                log.warning("cannot enter rhythm: daemon tracking disable failed")
                return False
            self.tracking_on = False
            self._tracking_paused_for_rhythm = True
            self._face_lost_at = None
        if self.mode != "rhythm":
            log.info("mode %s -> rhythm", self.mode)
            self.mode = "rhythm"
            self._rhythm_started_at = now
        return True

    def _enter_idle(self, now: float) -> None:
        if self.mode != "idle":
            log.info("mode %s -> idle (silent >= %.1fs)", self.mode, self.cfg.idle_timeout_s)
            self.client.neutral(duration=0.8)
            self.mapper.reset_neutral()
            self.mode = "idle"
            self._tracking_paused_for_rhythm = False
            self._last_gaze = now
            self._last_scan = now
            self._last_idle_check = now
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
            else:
                if self._face_lost_at is None:
                    self._face_lost_at = now
                elif now - self._face_lost_at >= self.cfg.tracking_face_lost_s:
                    self.client.disable_tracking()
                    self.tracking_on = False
                    self._face_lost_at = None
                    self._last_scan = now
                    self._last_gaze = now
        else:
            if self.cfg.tracking_enabled and (now - self._last_scan) >= self.cfg.scan_interval_s:
                self._last_scan = now
                if self.client.enable_tracking():
                    self.tracking_on = True
                    self._face_lost_at = now
            elif (now - self._last_gaze) >= self.cfg.gaze_interval_s:
                self.client.gaze_wander()
                self._last_gaze = now

    def step(self, samples: np.ndarray, dt: float, now: float) -> StepReport:
        with self._lock:
            features = self.analyzer.analyze(samples, now)
            self.last_features = features
            if features.beat:
                self.beat_count += 1

            triggered_move: str | None = None
            pose = self.mapper.current_pose

            if now - self._last_heartbeat >= 60.0:
                log.info(
                    "heartbeat mode=%s tracking=%s rms=%.4f beats=%d moves=%d",
                    self.mode,
                    self.tracking_on,
                    features.rms,
                    self.beat_count,
                    self.move_count,
                )
                self._last_heartbeat = now

            if self.mode_override == "rhythm":
                want_rhythm = True
            elif self.mode_override == "idle":
                want_rhythm = False
            else:
                want_rhythm = features.active or features.beat

            try:
                if want_rhythm:
                    self._silent_since = None
                    if self._enter_rhythm(now):
                        rhythm_elapsed = (
                            0.0
                            if self._rhythm_started_at is None
                            else now - self._rhythm_started_at
                        )
                        strong_hit = (
                            features.beat
                            and features.beat_strength >= self.cfg.move_min_beat_strength
                        )
                        move_ready = (
                            self.cfg.enable_moves
                            and strong_hit
                            and rhythm_elapsed >= self.cfg.move_warmup_s
                            and (now - self._last_move_at) >= self.cfg.move_cooldown_s
                            and now >= self._move_hold_until
                            and not self.client.move_running()
                        )
                        if move_ready:
                            move = self._next_safe_move()
                            self.client.play_move(move)
                            self._last_move_at = now
                            self._move_hold_until = now + self.cfg.move_hold_s
                            self.move_count += 1
                            triggered_move = move
                        elif now >= self._move_hold_until and not self.client.move_running():
                            pose = self.mapper.step(features, dt, active=True)
                            self.client.set_pose(pose, duration=dt)
                else:
                    if self._silent_since is None:
                        self._silent_since = now
                    silent_for = now - self._silent_since
                    if self.mode_override == "idle" or silent_for >= self.cfg.idle_timeout_s:
                        self._enter_idle(now)
                        self._step_idle_perception(now)
                        pose = self.mapper.current_pose
                    elif self.mode == "rhythm":
                        # Smoothly settle toward neutral while waiting out idle timeout.
                        pose = self.mapper.step(features, dt, active=False)
                        self.client.set_pose(pose, duration=dt)

                self.failures = 0
            except (TimeoutError, urllib.error.URLError, RuntimeError, OSError) as exc:
                self.failures += 1
                log.warning(
                    "music cycle failed (%d/%d): %s",
                    self.failures,
                    self.cfg.failure_limit,
                    exc,
                )
                if self.failures >= self.cfg.failure_limit:
                    self.tracking_on = False
                    self._tracking_paused_for_rhythm = False
                    self.client.recover_backend()
                    self.failures = 0

            return StepReport(
                t=now,
                mode=self.mode,
                tracking_on=self.tracking_on,
                features=features,
                pose=pose,
                triggered_move=triggered_move,
            )


class AlsaMusicCapture:
    """Streaming ALSA PCM capture via arecord with overlapping FFT ring buffer."""

    INPUT_FALLBACKS = ("reachymini_audio_src", "default", "plughw:0,0")

    def __init__(self, cfg: MusicConfig) -> None:
        self.cfg = cfg
        self.device = self._pick_device(cfg.input_device)
        self.hop_samples = max(128, int(round(cfg.sample_rate / cfg.fps)))
        self.hop_bytes = self.hop_samples * cfg.channels * 2
        self._ring = np.zeros(cfg.fft_size, dtype=np.float32)
        self.proc = subprocess.Popen(
            [
                "arecord",
                "-q",
                "-D",
                self.device,
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-r",
                str(cfg.sample_rate),
                "-c",
                str(cfg.channels),
            ],
            stdout=subprocess.PIPE,
        )
        self._sel = selectors.DefaultSelector()
        assert self.proc.stdout is not None
        self._sel.register(self.proc.stdout, selectors.EVENT_READ)
        os.set_blocking(self.proc.stdout.fileno(), False)
        log.info(
            "audio capture started: device=%s rate=%d ch=%d fps=%.1f mode=%s",
            self.device,
            cfg.sample_rate,
            cfg.channels,
            cfg.fps,
            cfg.input_mode,
        )

    @classmethod
    def _pick_device(cls, preferred: str) -> str:
        if preferred and preferred != "auto":
            return preferred
        try:
            listing = subprocess.run(
                ["arecord", "-L"], capture_output=True, text=True, timeout=5
            ).stdout
            names = {line.strip() for line in listing.splitlines()}
            for cand in cls.INPUT_FALLBACKS:
                if cand in names:
                    return cand
        except Exception:
            pass
        return "default"

    def read_window(self, timeout_s: float = 5.0) -> np.ndarray:
        assert self.proc.stdout is not None
        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        while len(buf) < self.hop_bytes:
            rem = deadline - time.monotonic()
            if rem <= 0 or not self._sel.select(rem):
                raise TimeoutError("audio capture stalled")
            chunk = os.read(self.proc.stdout.fileno(), self.hop_bytes - len(buf))
            if not chunk:
                raise RuntimeError(f"arecord closed (exit={self.proc.poll()})")
            buf.extend(chunk)

        pcm = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
        if self.cfg.channels > 1:
            pcm = pcm.reshape(-1, self.cfg.channels).mean(axis=1)

        hop = pcm.size
        if hop >= self._ring.size:
            self._ring[:] = pcm[-self._ring.size :]
        else:
            self._ring = np.roll(self._ring, -hop)
            self._ring[-hop:] = pcm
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

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/status":
                self._send_json(200, controller.status_snapshot())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/config":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                snap = controller.update_runtime_config(body)
                self._send_json(200, {"ok": True, "status": snap})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("music control API listening on http://%s:%d (/status, /config)", host, port)
    return server


def load_wav_mono(path: Path) -> tuple[int, np.ndarray]:
    """Load PCM WAV file into float32 mono samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        samples = vals.astype(np.float32) / 8388608.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return rate, samples


def run_wav_analysis(
    wav_path: Path,
    cfg: MusicConfig,
    dry_run: bool = True,
    print_every: int = 5,
    json_out: Path | None = None,
) -> dict:
    """Replay a WAV file through MusicController (offline dry-run or live daemon)."""
    rate, samples = load_wav_mono(wav_path)
    cfg.sample_rate = rate
    hop = max(1, int(round(rate / cfg.fps)))
    dt = hop / float(rate)

    if dry_run:
        client: DaemonClient | DryRunClient = DryRunClient(tracking_enabled=cfg.tracking_enabled)
    else:
        client = DaemonClient(cfg)
        if not client.ensure_backend():
            raise SystemExit("daemon backend not ready")
        client.ensure_motors()
        client.disable_tracking()
        client.neutral()

    controller = MusicController(cfg, client)
    reports: list[StepReport] = []
    ring = np.zeros(cfg.fft_size, dtype=np.float32)
    total_frames = max(1, (samples.size + hop - 1) // hop)

    for idx in range(total_frames):
        start = idx * hop
        chunk = samples[start : start + hop]
        if chunk.size < hop:
            padded = np.zeros(hop, dtype=np.float32)
            padded[: chunk.size] = chunk
            chunk = padded
        if hop >= ring.size:
            ring[:] = chunk[-ring.size :]
        else:
            ring = np.roll(ring, -hop)
            ring[-hop:] = chunk

        t = idx * dt
        report = controller.step(ring, dt=dt, now=t)
        reports.append(report)
        if not dry_run:
            time.sleep(dt)

    # Compute motion & safety statistics.
    max_pitch = max((abs(r.pose.pitch) for r in reports), default=0.0)
    max_roll = max((abs(r.pose.roll) for r in reports), default=0.0)
    max_yaw = max((abs(r.pose.yaw) for r in reports), default=0.0)
    max_ant = max(
        (max(abs(r.pose.antenna_left), abs(r.pose.antenna_right)) for r in reports),
        default=0.0,
    )

    max_head_speed = 0.0
    max_ant_speed = 0.0
    for prev, cur in zip(reports, reports[1:]):
        max_head_speed = max(
            max_head_speed,
            abs(cur.pose.pitch - prev.pose.pitch) / dt,
            abs(cur.pose.roll - prev.pose.roll) / dt,
            abs(cur.pose.yaw - prev.pose.yaw) / dt,
        )
        max_ant_speed = max(
            max_ant_speed,
            abs(cur.pose.antenna_left - prev.pose.antenna_left) / dt,
            abs(cur.pose.antenna_right - prev.pose.antenna_right) / dt,
        )

    eps = 1e-6
    within_limits = (
        max_pitch <= cfg.max_pitch_rad + eps
        and max_roll <= cfg.max_roll_rad + eps
        and max_yaw <= cfg.max_yaw_rad + eps
        and max_ant <= cfg.max_antenna_rad + eps
        and max_head_speed <= cfg.max_head_speed_rad_s + 1e-3
        and max_ant_speed <= cfg.max_antenna_speed_rad_s + 1e-3
    )

    summary = {
        "wav": str(wav_path),
        "sample_rate": rate,
        "duration_s": round(samples.size / float(rate), 3),
        "frames": len(reports),
        "fps": cfg.fps,
        "input_mode": cfg.input_mode,
        "rhythm_frames": sum(1 for r in reports if r.mode == "rhythm"),
        "idle_frames": sum(1 for r in reports if r.mode == "idle"),
        "beats": controller.beat_count,
        "moves_triggered": [r.triggered_move for r in reports if r.triggered_move],
        "max_pitch_rad": round(max_pitch, 5),
        "max_roll_rad": round(max_roll, 5),
        "max_yaw_rad": round(max_yaw, 5),
        "max_antenna_rad": round(max_ant, 5),
        "max_head_speed_rad_s": round(max_head_speed, 4),
        "max_antenna_speed_rad_s": round(max_ant_speed, 4),
        "within_limits": within_limits,
    }

    print(
        f"WAV={wav_path.name} rate={rate}Hz duration={summary['duration_s']}s "
        f"frames={len(reports)} fps={cfg.fps:.1f} mode={cfg.input_mode}"
    )
    print(
        f"{'t(s)':>6} {'mode':>6} {'rms':>6} {'low':>5} {'mid':>5} {'high':>5} "
        f"{'pitch':>7} {'roll':>7} {'yaw':>7} {'antL':>7} {'antR':>7} {'evt'}"
    )
    prev_mode = None
    for i, r in enumerate(reports):
        important = r.features.beat or r.triggered_move is not None or r.mode != prev_mode
        prev_mode = r.mode
        if i % max(1, print_every) == 0 or important:
            evts = []
            if r.features.beat:
                evts.append("BEAT")
            if r.triggered_move:
                evts.append(f"MOVE:{r.triggered_move}")
            print(
                f"{r.t:6.2f} {r.mode:>6} {r.features.rms:6.3f} "
                f"{r.features.low:5.2f} {r.features.mid:5.2f} {r.features.high:5.2f} "
                f"{r.pose.pitch:+7.3f} {r.pose.roll:+7.3f} {r.pose.yaw:+7.3f} "
                f"{r.pose.antenna_left:+7.3f} {r.pose.antenna_right:+7.3f} "
                f"{' '.join(evts)}"
            )

    print(
        f"\nSUMMARY rhythm={summary['rhythm_frames']} idle={summary['idle_frames']} "
        f"beats={summary['beats']} moves={len(summary['moves_triggered'])} "
        f"max(|pitch|={max_pitch:.3f}/{cfg.max_pitch_rad:.2f}, "
        f"|roll|={max_roll:.3f}/{cfg.max_roll_rad:.2f}, "
        f"|yaw|={max_yaw:.3f}/{cfg.max_yaw_rad:.2f}, "
        f"|ant|={max_ant:.3f}/{cfg.max_antenna_rad:.2f}) "
        f"max_speed(head={max_head_speed:.2f}/{cfg.max_head_speed_rad_s:.2f}, "
        f"ant={max_ant_speed:.2f}/{cfg.max_antenna_speed_rad_s:.2f}) "
        f"LIMIT_CHECK={'PASS' if within_limits else 'FAIL'}"
    )

    if json_out is not None:
        payload = {
            "summary": summary,
            "frames": [
                {
                    "t": round(r.t, 4),
                    "mode": r.mode,
                    "tracking_on": r.tracking_on,
                    "features": asdict(r.features),
                    "pose": asdict(r.pose),
                    "triggered_move": r.triggered_move,
                }
                for r in reports
            ],
        }
        json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def run_live(cfg: MusicConfig) -> None:
    client = DaemonClient(cfg)
    log.info("waiting for daemon backend at %s ...", cfg.daemon_url)
    if not client.ensure_backend():
        raise SystemExit("daemon backend not ready")
    client.ensure_motors()

    if client.disable_tracking():
        try:
            client.neutral(duration=1.0)
        except Exception:
            log.warning("initial neutral pose failed", exc_info=True)
    else:
        log.warning("skipping initial neutral pose: tracking could not be paused")

    controller = MusicController(cfg, client)
    if cfg.control_port > 0:
        _start_control_server(controller, cfg.control_host, cfg.control_port)

    capture = AlsaMusicCapture(cfg)
    dt = 1.0 / cfg.fps
    try:
        while True:
            window = capture.read_window()
            controller.step(window, dt=dt, now=time.monotonic())
    finally:
        capture.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Reachy Mini offline music rhythm controller")
    ap.add_argument("--wav", type=Path, help="Offline WAV file to analyze or replay")
    ap.add_argument("--dry-run", action="store_true", help="Run without talking to daemon or ALSA")
    ap.add_argument("--mode", choices=("line_in", "mic"), help="Override MUSIC_INPUT_MODE")
    ap.add_argument("--fps", type=float, help="Override MUSIC_FPS (10-30 Hz)")
    ap.add_argument("--gain", type=float, help="Override MUSIC_GAIN")
    ap.add_argument("--every", type=int, default=5, help="Print every N frames in --wav mode")
    ap.add_argument("--json-out", type=Path, help="Optional JSON output path in --wav mode")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = MusicConfig.from_env()
    if args.mode:
        cfg.input_mode = args.mode
    if args.fps is not None:
        cfg.fps = _clamp(args.fps, 10.0, 30.0)
    if args.gain is not None:
        cfg.gain = max(0.05, args.gain)

    if args.wav is not None:
        summary = run_wav_analysis(
            args.wav,
            cfg,
            dry_run=args.dry_run,
            print_every=args.every,
            json_out=args.json_out,
        )
        return 0 if summary["within_limits"] else 1

    if args.dry_run:
        raise SystemExit("--dry-run requires --wav <file.wav>")

    run_live(cfg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
