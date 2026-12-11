"""Tests for Reachy Mini offline music rhythm controller and Maker Faire dual-host setup."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MUSIC_PATH = ROOT / "deploy/reachy-music/music_demo.py"
_spec = importlib.util.spec_from_file_location("reachy_music_demo", MUSIC_PATH)
music = importlib.util.module_from_spec(_spec)
sys.modules["reachy_music_demo"] = music
_spec.loader.exec_module(music)


def _sine_frame(freq_hz: float, amp: float = 0.5, rate: int = 16000, n: int = 1024, phase: float = 0.0) -> np.ndarray:
    t = (np.arange(n, dtype=np.float32) / float(rate)) + phase
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class RecordingClient(music.DryRunClient):
    """Fake daemon client with configurable tracking/failure hooks."""

    def __init__(self, disable_ok: bool = True, fail_poses: int = 0) -> None:
        super().__init__(tracking_enabled=True)
        self.disable_ok = disable_ok
        self.fail_poses = fail_poses
        self.pose_errors_raised = 0

    def disable_tracking(self) -> bool:
        self.events.append(("tracking", False))
        if not self.disable_ok:
            return False
        self.tracking_on = False
        return True

    def set_pose(self, pose: music.Pose, duration: float = 0.04) -> None:
        if self.pose_errors_raised < self.fail_poses:
            self.pose_errors_raised += 1
            raise RuntimeError("daemon POST /api/move/set_target: HTTP 500")
        super().set_pose(pose, duration=duration)


class MusicRhythmTests(unittest.TestCase):
    def test_fft_three_band_mapping_drives_expected_axes(self):
        # Pure low (120 Hz) -> low dominates -> pitch & synchronous antennas move most.
        cfg_low = music.MusicConfig(enable_moves=False, tracking_enabled=False)
        ctrl_low = music.MusicController(cfg_low, RecordingClient())
        dt = 1.0 / cfg_low.fps
        low_reports = [
            ctrl_low.step(_sine_frame(120.0, amp=0.55, phase=i * dt), dt=dt, now=i * dt)
            for i in range(30)
        ]
        last_low = low_reports[-1].features
        self.assertGreater(last_low.low, last_low.mid * 3.0)
        self.assertGreater(last_low.low, last_low.high * 3.0)
        max_pitch_low = max(abs(r.pose.pitch) for r in low_reports)
        max_roll_low = max(abs(r.pose.roll) for r in low_reports)
        max_ant_low = max(abs(r.pose.antenna_left) for r in low_reports)
        self.assertGreater(max_pitch_low, 0.04)
        self.assertGreater(max_ant_low, 0.08)
        self.assertLess(max_roll_low, max_pitch_low * 0.25)

        # Pure mid (500 Hz) -> mid dominates -> roll sways most.
        cfg_mid = music.MusicConfig(enable_moves=False, tracking_enabled=False)
        ctrl_mid = music.MusicController(cfg_mid, RecordingClient())
        mid_reports = [
            ctrl_mid.step(_sine_frame(500.0, amp=0.55, phase=i * dt), dt=dt, now=i * dt)
            for i in range(30)
        ]
        last_mid = mid_reports[-1].features
        self.assertGreater(last_mid.mid, last_mid.low * 3.0)
        self.assertGreater(last_mid.mid, last_mid.high * 3.0)
        max_roll_mid = max(abs(r.pose.roll) for r in mid_reports)
        max_yaw_mid = max(abs(r.pose.yaw) for r in mid_reports)
        self.assertGreater(max_roll_mid, 0.06)
        self.assertLess(max_yaw_mid, max_roll_mid * 0.25)

        # Pure high (2500 Hz) -> high dominates -> yaw + differential antenna shimmer move.
        cfg_high = music.MusicConfig(enable_moves=False, tracking_enabled=False)
        ctrl_high = music.MusicController(cfg_high, RecordingClient())
        high_reports = [
            ctrl_high.step(_sine_frame(2500.0, amp=0.55, phase=i * dt), dt=dt, now=i * dt)
            for i in range(30)
        ]
        last_high = high_reports[-1].features
        self.assertGreater(last_high.high, last_high.low * 3.0)
        self.assertGreater(last_high.high, last_high.mid * 3.0)
        max_yaw_high = max(abs(r.pose.yaw) for r in high_reports)
        max_ant_diff = max(abs(r.pose.antenna_left - r.pose.antenna_right) for r in high_reports)
        self.assertGreater(max_yaw_high, 0.06)
        self.assertGreater(max_ant_diff, 0.04)

    def test_mic_mode_ema_noise_floor_suppresses_steady_hum(self):
        cfg = music.MusicConfig(input_mode="mic", silence_rms=0.015, enable_moves=False)
        analyzer = music.BandAnalyzer(cfg)
        hum = _sine_frame(100.0, amp=0.04)
        for i in range(60):
            feat = analyzer.analyze(hum, now=i * 0.04)
        # Steady background hum converges into noise_floor and stops reading as active music.
        self.assertFalse(feat.active)
        # Stronger music above hum is detected cleanly.
        music_frame = hum + _sine_frame(500.0, amp=0.25)
        feat_loud = analyzer.analyze(music_frame, now=60 * 0.04)
        self.assertTrue(feat_loud.active)
        self.assertGreater(feat_loud.mid, 0.3)

    def test_tracking_disabled_explicitly_before_rhythm_and_reenabled_after_idle_timeout(self):
        cfg = music.MusicConfig(
            idle_timeout_s=5.0,
            enable_moves=False,
            tracking_enabled=True,
        )
        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        dt = 0.04
        tone = _sine_frame(150.0, amp=0.45)
        silence = np.zeros(cfg.fft_size, dtype=np.float32)

        # 1) Music starts from initial state (local tracking_on=False): must still explicitly disable tracking first.
        ctrl.step(tone, dt=dt, now=0.0)
        self.assertEqual(ctrl.mode, "rhythm")
        self.assertGreaterEqual(len(client.events), 2)
        self.assertEqual(client.events[0], ("tracking", False))
        self.assertEqual(client.events[1][0], "pose")

        # 2) Silence < 5s stays in rhythm settle tail without enabling tracking yet.
        ctrl.step(silence, dt=dt, now=1.0)
        ctrl.step(silence, dt=dt, now=5.5)  # 4.5s silent
        self.assertEqual(ctrl.mode, "rhythm")
        self.assertNotIn(("tracking", True), client.events)

        # 3) Silence >= 5s returns neutral and enables daemon face tracking.
        ctrl.step(silence, dt=dt, now=6.1)  # 5.1s silent
        self.assertEqual(ctrl.mode, "idle")
        self.assertTrue(ctrl.tracking_on)
        idx_neutral = client.events.index(("neutral",))
        idx_enable = client.events.index(("tracking", True))
        self.assertLess(idx_neutral, idx_enable)

        # 4) Music resumes -> tracking MUST be explicitly disabled BEFORE any new rhythm pose.
        before_len = len(client.events)
        ctrl.step(tone, dt=dt, now=7.0)
        resume_events = client.events[before_len:]
        self.assertEqual(ctrl.mode, "rhythm")
        self.assertFalse(ctrl.tracking_on)
        self.assertEqual(resume_events[0], ("tracking", False))
        self.assertEqual(resume_events[1][0], "pose")

    def test_failed_tracking_disable_blocks_rhythm_motion(self):
        cfg = music.MusicConfig(enable_moves=False, tracking_enabled=True)
        client = RecordingClient(disable_ok=False)
        ctrl = music.MusicController(cfg, client)
        ctrl.step(_sine_frame(140.0, amp=0.6), dt=0.04, now=0.0)
        self.assertEqual(client.events, [("tracking", False)])
        self.assertEqual(client.poses, [])
        self.assertEqual(client.moves, [])

    def test_hard_amplitude_and_speed_bounds_never_exceeded(self):
        cfg = music.MusicConfig(
            gain=20.0,
            max_pitch_rad=0.14,
            max_roll_rad=0.16,
            max_yaw_rad=0.18,
            max_antenna_rad=0.35,
            max_head_speed_rad_s=1.8,
            max_antenna_speed_rad_s=4.0,
            enable_moves=False,
        )
        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        dt = 0.04

        rng = np.random.default_rng(42)
        prev = music.Pose()
        for i in range(100):
            if i % 6 == 0:
                frame = np.clip(rng.normal(0.0, 1.0, cfg.fft_size), -1.0, 1.0).astype(np.float32)
            else:
                frame = np.clip(
                    _sine_frame(110.0, 0.9, phase=i * dt)
                    + _sine_frame(600.0, 0.9, phase=i * dt)
                    + _sine_frame(2800.0, 0.9, phase=i * dt),
                    -1.0,
                    1.0,
                )
            rep = ctrl.step(frame, dt=dt, now=i * dt)
            p = rep.pose
            self.assertLessEqual(abs(p.pitch), cfg.max_pitch_rad + 1e-6)
            self.assertLessEqual(abs(p.roll), cfg.max_roll_rad + 1e-6)
            self.assertLessEqual(abs(p.yaw), cfg.max_yaw_rad + 1e-6)
            self.assertLessEqual(abs(p.antenna_left), cfg.max_antenna_rad + 1e-6)
            self.assertLessEqual(abs(p.antenna_right), cfg.max_antenna_rad + 1e-6)

            self.assertLessEqual(abs(p.pitch - prev.pitch) / dt, cfg.max_head_speed_rad_s + 1e-3)
            self.assertLessEqual(abs(p.roll - prev.roll) / dt, cfg.max_head_speed_rad_s + 1e-3)
            self.assertLessEqual(abs(p.yaw - prev.yaw) / dt, cfg.max_head_speed_rad_s + 1e-3)
            self.assertLessEqual(
                abs(p.antenna_left - prev.antenna_left) / dt, cfg.max_antenna_speed_rad_s + 1e-3
            )
            self.assertLessEqual(
                abs(p.antenna_right - prev.antenna_right) / dt, cfg.max_antenna_speed_rad_s + 1e-3
            )
            prev = p

    def test_beat_move_throttle_and_ik_safe_pool(self):
        self.assertTrue(set(music.SAFE_MOVES).isdisjoint(music.UNSAFE_IK_MOVES))
        cfg = music.MusicConfig(
            move_cooldown_s=4.0,
            move_warmup_s=0.4,
            move_hold_s=0.2,
            move_min_beat_strength=1.0,
            enable_moves=True,
        )
        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        dt = 0.04
        quiet_bed = _sine_frame(400.0, amp=0.05)
        kick_burst = _sine_frame(110.0, amp=0.95)

        move_times: list[float] = []
        t = 0.0
        for i in range(250):  # 10 seconds
            # Inject strong bass hits every 1.0s after warmup.
            is_hit_window = i >= 15 and (i % 25 == 0)
            frame = kick_burst if is_hit_window else quiet_bed
            rep = ctrl.step(frame, dt=dt, now=t)
            if rep.triggered_move:
                self.assertNotIn(rep.triggered_move, music.UNSAFE_IK_MOVES)
                self.assertIn(rep.triggered_move, music.SAFE_MOVES)
                move_times.append(t)
            t += dt

        self.assertGreaterEqual(len(move_times), 2)
        for t1, t2 in zip(move_times, move_times[1:]):
            self.assertGreaterEqual(t2 - t1, 4.0 - 1e-6)

        with self.assertRaises(ValueError):
            client.play_move("dance1")

    def test_consecutive_http_failures_trigger_backend_recovery(self):
        cfg = music.MusicConfig(failure_limit=3, enable_moves=False)
        client = RecordingClient(fail_poses=3)
        ctrl = music.MusicController(cfg, client)
        tone = _sine_frame(180.0, amp=0.4)
        for i in range(3):
            ctrl.step(tone, dt=0.04, now=i * 0.04)
        self.assertIn(("recover",), client.events)
        self.assertEqual(ctrl.failures, 0)

    def test_offline_wav_dry_run_passes_limits(self):
        wav = ROOT / "tests/asr_zh_smart_retail.wav"
        cfg = music.MusicConfig(fps=25.0)
        summary = music.run_wav_analysis(wav, cfg, dry_run=True, print_every=100)
        self.assertTrue(summary["within_limits"])
        self.assertGreater(summary["rhythm_frames"], 0)
        self.assertGreaterEqual(summary["frames"], 50)


class DualReachyHostAndConfigTests(unittest.TestCase):
    def test_wired_linux_host_config_and_ova_env_aliases(self):
        cfg_path = ROOT / "config/hardware/wired-linux-host.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(data["input_device"], "auto")
        self.assertEqual(data["output_device"], "auto")
        self.assertEqual(data["vad_backend"], "silero")

        if "openwakeword" not in sys.modules:
            oww = types.ModuleType("openwakeword")
            oww_model = types.ModuleType("openwakeword.model")
            oww_model.Model = object
            oww.model = oww_model
            sys.modules["openwakeword"] = oww
            sys.modules["openwakeword.model"] = oww_model

        from ova import wake as ova_wake

        saved = {k: os.environ.get(k) for k in ("OVA_INPUT_DEVICE", "OVA_OUTPUT_DEVICE", "WAKE_INPUT_DEVICE", "WAKE_OUTPUT_DEVICE")}
        try:
            os.environ.pop("WAKE_INPUT_DEVICE", None)
            os.environ.pop("WAKE_OUTPUT_DEVICE", None)
            os.environ["OVA_INPUT_DEVICE"] = "plughw:CARD=Array,DEV=0"
            os.environ["OVA_OUTPUT_DEVICE"] = "default"
            args = argparse.Namespace(config=cfg_path)
            resolved = ova_wake.resolve_config(args)
            self.assertEqual(resolved["input_device"], "plughw:CARD=Array,DEV=0")
            self.assertEqual(resolved["output_device"], "default")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_makerfaire_solutions_config_matches_all_three_topics_bilingual(self):
        from ova.solutions import load_solution_intros, match_solution_intro

        cfg_path = ROOT / "config/solutions.makerfaire.json"
        intros = load_solution_intros(cfg_path)
        self.assertEqual(len(intros), 6)  # 3 exhibits x (zh, en)

        cases = [
            ("介绍一下基地车0号", "mcv0_overview", "zh"),
            ("introduce mobile command vehicle", "mcv0_overview", "en"),
            ("讲讲具身智能机械臂", "embodied_arm", "zh"),
            ("tell me about the robotic arm", "embodied_arm", "en"),
            ("介绍一下边缘AI套件", "edge_ai_iot", "zh"),
            ("edge ai showcase", "edge_ai_iot", "en"),
        ]
        for query, expected_id, expected_lang in cases:
            matched = match_solution_intro(query, config_path=cfg_path)
            self.assertIsNotNone(matched, msg=f"unmatched query: {query}")
            self.assertEqual(matched.id, expected_id)
            self.assertEqual(matched.language, expected_lang)

    def test_install_service_dry_run_renders_both_roles_without_placeholders(self):
        script = ROOT / "scripts/install_service.sh"
        with tempfile.TemporaryDirectory() as tmp:
            for role, expected_units in (
                ("music", ("reachy-music.service", "reachy-demo-watchdog.service")),
                (
                    "dialogue",
                    (
                        "ova-wake.service",
                        "ova-console.service",
                        "reachy-demo.service",
                        "reachy-demo-watchdog.service",
                    ),
                ),
            ):
                out_dir = Path(tmp) / role
                env = dict(os.environ)
                env.update(
                    {
                        "DRY_RUN": "1",
                        "SYSTEMD_DIR": str(out_dir),
                        "TARGET_USER": "recomputer",
                        "DEMO_DAEMON_URL": "http://127.0.0.1:8001",
                        "OVA_CONSOLE_PORT": "8081",
                        "WAKE_INJECT_PORT": "8091",
                    }
                )
                res = subprocess.run(
                    ["sh", str(script), role, "/home/recomputer/ova", "recomputer"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(res.returncode, 0)
                for unit_name in expected_units:
                    unit_path = out_dir / unit_name
                    self.assertTrue(unit_path.is_file(), msg=f"missing {unit_name}")
                    content = unit_path.read_text(encoding="utf-8")
                    self.assertNotIn("__", content, msg=f"unreplaced placeholder in {unit_name}")
                    if unit_name != "reachy-demo-watchdog.service":
                        self.assertIn("User=recomputer", content)
                    if unit_name in ("reachy-music.service", "reachy-demo.service", "reachy-demo-watchdog.service"):
                        self.assertIn("http://127.0.0.1:8001", content)
                    if unit_name == "ova-console.service":
                        self.assertIn("8081", content)
                    if unit_name == "ova-wake.service":
                        self.assertIn("8091", content)


if __name__ == "__main__":
    unittest.main()
