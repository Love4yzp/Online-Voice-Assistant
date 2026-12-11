"""Unit tests for Reachy Mini offline music rhythm controller (deploy/reachy-music/music_demo.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MUSIC_PATH = ROOT / "deploy/reachy-music/music_demo.py"
_spec = importlib.util.spec_from_file_location("reachy_music_demo", MUSIC_PATH)
music = importlib.util.module_from_spec(_spec)
sys.modules["reachy_music_demo"] = music
_spec.loader.exec_module(music)


def _sine_frame(
    freq_hz: float,
    amp: float = 0.5,
    rate: int = 16000,
    n: int = 1024,
    phase: float = 0.0,
) -> np.ndarray:
    t = (np.arange(n, dtype=np.float32) / float(rate)) + phase
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class RecordingClient(music.DryRunClient):
    """Fake daemon client with configurable tracking, face detection, and failure hooks."""

    def __init__(self, disable_ok: bool = True, fail_poses: int = 0) -> None:
        super().__init__(tracking_enabled=True)
        self.disable_ok = disable_ok
        self.fail_poses = fail_poses
        self.pose_errors_raised = 0
        self.face_present = False

    def disable_tracking(self) -> bool:
        self.events.append(("tracking", False))
        if not self.disable_ok:
            return False
        self.tracking_on = False
        return True

    def face_detected(self) -> bool:
        return self.face_present

    def set_pose(self, pose: music.Pose, duration: float = 0.04) -> None:
        if self.pose_errors_raised < self.fail_poses:
            self.pose_errors_raised += 1
            raise RuntimeError("daemon POST /api/move/set_target: HTTP 500")
        super().set_pose(pose, duration=duration)


class MusicRhythmTests(unittest.TestCase):
    def _run_tone(self, freq_hz: float, frames: int = 30) -> list[music.StepReport]:
        cfg = music.MusicConfig(enable_moves=False, tracking_enabled=False)
        ctrl = music.MusicController(cfg, RecordingClient())
        dt = 1.0 / cfg.fps
        return [
            ctrl.step(_sine_frame(freq_hz, amp=0.55, phase=i * dt), dt=dt, now=i * dt)
            for i in range(frames)
        ]

    def test_fft_three_band_mapping_drives_expected_axes(self):
        # Low (120 Hz) -> pitch nod + synchronous dual antenna tap.
        low_reports = self._run_tone(120.0)
        low_feat = low_reports[-1].features
        self.assertGreater(low_feat.low, low_feat.mid * 3.0)
        self.assertGreater(low_feat.low, low_feat.high * 3.0)
        max_pitch_low = max(abs(r.pose.pitch) for r in low_reports)
        max_roll_low = max(abs(r.pose.roll) for r in low_reports)
        max_ant_low = max(abs(r.pose.antenna_left) for r in low_reports)
        max_ant_diff_low = max(abs(r.pose.antenna_left - r.pose.antenna_right) for r in low_reports)
        self.assertGreater(max_pitch_low, 0.04)
        self.assertGreater(max_ant_low, 0.08)
        self.assertLess(max_roll_low, max_pitch_low * 0.25)
        self.assertLess(max_ant_diff_low, 0.02)

        # Mid (500 Hz) -> roll left-right sway.
        mid_reports = self._run_tone(500.0)
        mid_feat = mid_reports[-1].features
        self.assertGreater(mid_feat.mid, mid_feat.low * 3.0)
        self.assertGreater(mid_feat.mid, mid_feat.high * 3.0)
        max_roll_mid = max(abs(r.pose.roll) for r in mid_reports)
        max_yaw_mid = max(abs(r.pose.yaw) for r in mid_reports)
        self.assertGreater(max_roll_mid, 0.06)
        self.assertLess(max_yaw_mid, max_roll_mid * 0.25)

        # High (2500 Hz) -> yaw twist + differential antenna shimmer.
        high_reports = self._run_tone(2500.0)
        high_feat = high_reports[-1].features
        self.assertGreater(high_feat.high, high_feat.low * 3.0)
        self.assertGreater(high_feat.high, high_feat.mid * 3.0)
        max_yaw_high = max(abs(r.pose.yaw) for r in high_reports)
        max_ant_diff_high = max(abs(r.pose.antenna_left - r.pose.antenna_right) for r in high_reports)
        self.assertGreater(max_yaw_high, 0.06)
        self.assertGreater(max_ant_diff_high, 0.04)

    def test_mic_mode_ema_noise_floor_suppresses_steady_hum(self):
        cfg = music.MusicConfig(input_mode="mic", silence_rms=0.015, enable_moves=False)
        analyzer = music.BandAnalyzer(cfg)
        hum = _sine_frame(100.0, amp=0.04)
        for i in range(60):
            feat = analyzer.analyze(hum, now=i * 0.04)
        self.assertFalse(feat.active)

        loud = analyzer.analyze(hum + _sine_frame(500.0, amp=0.25), now=60 * 0.04)
        self.assertTrue(loud.active)
        self.assertGreater(loud.mid, 0.3)

    def test_tracking_mutual_exclusion_across_rhythm_and_idle_transitions(self):
        cfg = music.MusicConfig(idle_timeout_s=5.0, enable_moves=False, tracking_enabled=True)
        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        dt = 0.04
        tone = _sine_frame(150.0, amp=0.45)
        silence = np.zeros(cfg.fft_size, dtype=np.float32)

        # 1) First rhythm frame must explicitly disable tracking even if local tracking_on=False.
        ctrl.step(tone, dt=dt, now=0.0)
        self.assertEqual(ctrl.mode, "rhythm")
        self.assertEqual(client.events[0], ("tracking", False))
        self.assertEqual(client.events[1][0], "pose")

        # 2) Silence shorter than idle_timeout_s settles gently without enabling tracking.
        ctrl.step(silence, dt=dt, now=1.0)
        ctrl.step(silence, dt=dt, now=5.5)
        self.assertEqual(ctrl.mode, "rhythm")
        self.assertNotIn(("tracking", True), client.events)

        # 3) Silence >= idle_timeout_s returns to neutral first, then enables face tracking.
        ctrl.step(silence, dt=dt, now=6.1)
        self.assertEqual(ctrl.mode, "idle")
        self.assertTrue(ctrl.tracking_on)
        self.assertLess(client.events.index(("neutral",)), client.events.index(("tracking", True)))

        # 4) Music resumes -> tracking disabled explicitly before any new rhythm pose.
        before = len(client.events)
        ctrl.step(tone, dt=dt, now=7.0)
        resumed = client.events[before:]
        self.assertEqual(ctrl.mode, "rhythm")
        self.assertFalse(ctrl.tracking_on)
        self.assertEqual(resumed[0], ("tracking", False))
        self.assertEqual(resumed[1][0], "pose")

    def test_idle_perception_face_loss_gaze_wander_and_periodic_scan(self):
        cfg = music.MusicConfig(
            idle_timeout_s=1.0,
            tracking_face_lost_s=3.0,
            gaze_interval_s=2.0,
            scan_interval_s=6.0,
            enable_moves=False,
            tracking_enabled=True,
        )
        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        tone = _sine_frame(160.0, amp=0.4)
        silence = np.zeros(cfg.fft_size, dtype=np.float32)

        # Enter rhythm, then enter idle with tracking active.
        ctrl.step(tone, dt=0.04, now=0.0)
        ctrl.step(silence, dt=0.04, now=1.0)
        ctrl.step(silence, dt=0.04, now=2.1)
        self.assertEqual(ctrl.mode, "idle")
        self.assertTrue(ctrl.tracking_on)

        # Face visible keeps tracking alive past tracking_face_lost_s.
        client.face_present = True
        ctrl.step(silence, dt=0.04, now=6.0)
        self.assertTrue(ctrl.tracking_on)

        # Face disappears -> after tracking_face_lost_s (3s), tracking turns off.
        client.face_present = False
        ctrl.step(silence, dt=0.04, now=7.1)
        self.assertTrue(ctrl.tracking_on)
        ctrl.step(silence, dt=0.04, now=10.2)
        self.assertFalse(ctrl.tracking_on)

        # While tracking is off, gaze_wander triggers on gaze_interval_s and scan re-enables tracking on scan_interval_s.
        ctrl.step(silence, dt=0.04, now=12.5)
        self.assertIn(("gaze",), client.events)

        before_scan = len(client.events)
        ctrl.step(silence, dt=0.04, now=19.0)
        self.assertIn(("tracking", True), client.events[before_scan:])
        self.assertTrue(ctrl.tracking_on)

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
        ctrl = music.MusicController(cfg, RecordingClient())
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
            p = ctrl.step(frame, dt=dt, now=i * dt).pose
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
            move_cooldown_s=2.0,  # clamped up to MIN_MOVE_COOLDOWN_S (4.0s)
            move_warmup_s=0.4,
            move_hold_s=0.2,
            move_min_beat_strength=1.0,
            enable_moves=True,
        )
        self.assertEqual(cfg.move_cooldown_s, 4.0)

        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        dt = 0.04
        quiet_bed = _sine_frame(400.0, amp=0.05)
        kick_burst = _sine_frame(110.0, amp=0.95)

        move_times: list[float] = []
        for i in range(250):
            t = i * dt
            frame = kick_burst if (i >= 15 and i % 25 == 0) else quiet_bed
            rep = ctrl.step(frame, dt=dt, now=t)
            if rep.triggered_move:
                self.assertNotIn(rep.triggered_move, music.UNSAFE_IK_MOVES)
                self.assertIn(rep.triggered_move, music.SAFE_MOVES)
                move_times.append(t)

        self.assertGreaterEqual(len(move_times), 2)
        for t1, t2 in zip(move_times, move_times[1:]):
            self.assertGreaterEqual(t2 - t1, 4.0 - 1e-6)

        with self.assertRaises(ValueError):
            client.play_move("dance1")

    def test_consecutive_http_failures_recover_and_repause_tracking(self):
        cfg = music.MusicConfig(failure_limit=3, enable_moves=False)
        client = RecordingClient(fail_poses=3)
        ctrl = music.MusicController(cfg, client)
        tone = _sine_frame(180.0, amp=0.4)

        for i in range(3):
            ctrl.step(tone, dt=0.04, now=i * 0.04)
        self.assertIn(("recover",), client.events)
        self.assertEqual(ctrl.failures, 0)

        # After daemon recovery, the next rhythm frame must explicitly disable tracking again.
        before_resume = len(client.events)
        ctrl.step(tone, dt=0.04, now=0.20)
        resumed = client.events[before_resume:]
        self.assertEqual(resumed[0], ("tracking", False))
        self.assertEqual(resumed[1][0], "pose")

    def test_daemon_client_set_target_falls_back_to_goto_on_404_and_raises_on_500(self):
        cfg = music.MusicConfig(daemon_url="http://127.0.0.1:8000", pose_endpoint="auto")
        client = music.DaemonClient(cfg)
        seen_paths: list[str] = []

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(req, timeout=5.0):
            path = req.full_url.removeprefix("http://127.0.0.1:8000")
            seen_paths.append(path)
            if path == "/api/move/set_target":
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return FakeResp()

        with patch.object(music.urllib.request, "urlopen", side_effect=fake_urlopen):
            client.set_pose(music.Pose(pitch=0.05), duration=0.04)
            client.set_pose(music.Pose(pitch=0.06), duration=0.04)

        # First call falls back from set_target -> goto; second call goes straight to goto.
        self.assertEqual(seen_paths, ["/api/move/set_target", "/api/move/goto", "/api/move/goto"])

        # HTTP 500 must propagate instead of silently falling back.
        client_500 = music.DaemonClient(cfg)

        def fail_500(req, timeout=5.0):
            raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, None)

        with patch.object(music.urllib.request, "urlopen", side_effect=fail_500):
            with self.assertRaises(RuntimeError):
                client_500.set_pose(music.Pose(pitch=0.05), duration=0.04)

    def test_control_http_status_config_and_mode_override(self):
        cfg = music.MusicConfig(enable_moves=False, tracking_enabled=True)
        client = RecordingClient()
        ctrl = music.MusicController(cfg, client)
        server = music._start_control_server(ctrl, "127.0.0.1", 0)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/status", timeout=2.0) as resp:
                status = json.loads(resp.read())
            self.assertEqual(status["mode"], "idle")
            self.assertEqual(status["gain"], 1.0)

            # Force idle override via POST /config even when loud audio arrives.
            req = urllib.request.Request(
                f"{base}/config",
                data=json.dumps({"gain": 1.5, "mode_override": "idle"}).encode(),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                body = json.loads(resp.read())
            self.assertTrue(body["ok"])
            self.assertEqual(body["status"]["gain"], 1.5)

            ctrl.step(_sine_frame(140.0, amp=0.6), dt=0.04, now=0.0)
            self.assertEqual(ctrl.mode, "idle")

            # Restore auto override -> loud audio resumes rhythm.
            ctrl.update_runtime_config({"mode_override": "auto"})
            ctrl.step(_sine_frame(140.0, amp=0.6), dt=0.04, now=0.04)
            self.assertEqual(ctrl.mode, "rhythm")

            # Bad JSON returns 400.
            bad_req = urllib.request.Request(f"{base}/config", data=b"{not-json", method="POST")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=2.0)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()

    def test_offline_wav_dry_run_speech_silence_and_cli_validation(self):
        speech_wav = ROOT / "tests/asr_zh_smart_retail.wav"
        silence_wav = ROOT / "tests/silence.wav"

        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "curve.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = music.main([
                    "--wav",
                    str(speech_wav),
                    "--dry-run",
                    "--every",
                    "50",
                    "--json-out",
                    str(json_out),
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(payload["summary"]["within_limits"])
            self.assertGreater(payload["summary"]["rhythm_frames"], 0)
            self.assertEqual(len(payload["frames"]), payload["summary"]["frames"])

            with contextlib.redirect_stdout(io.StringIO()):
                silent_summary = music.run_wav_analysis(
                    silence_wav,
                    music.MusicConfig(fps=25.0),
                    dry_run=True,
                    print_every=100,
                )
            self.assertTrue(silent_summary["within_limits"])
            self.assertEqual(silent_summary["rhythm_frames"], 0)
            self.assertEqual(silent_summary["beats"], 0)
            self.assertEqual(silent_summary["moves_triggered"], [])

        with self.assertRaises(SystemExit):
            music.main(["--dry-run"])


if __name__ == "__main__":
    unittest.main()
