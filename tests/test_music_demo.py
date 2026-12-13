"""Unit tests for Reachy Mini offline music rhythm controller."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("reachy_music_demo", ROOT / "deploy/reachy-music/music_demo.py")
music = importlib.util.module_from_spec(_spec)
sys.modules["reachy_music_demo"] = music
_spec.loader.exec_module(music)


def _tone(hz: float, amp: float = 0.55, phase: float = 0.0, n: int = 1024, rate: int = 16000) -> np.ndarray:
    return (amp * np.sin(2.0 * np.pi * hz * (np.arange(n, dtype=np.float32) / rate + phase))).astype(np.float32)


class FakeClient(music.DryRunClient):
    def __init__(self, disable_ok: bool = True, fail_poses: int = 0) -> None:
        super().__init__(tracking_enabled=True)
        self.disable_ok, self.fail_poses, self.raised, self.face_present = disable_ok, fail_poses, 0, False
        self.busy_move = False

    def disable_tracking(self) -> bool:
        self.events.append(("tracking", False))
        if not self.disable_ok:
            return False
        self.tracking_on = False
        return True

    def face_detected(self) -> bool:
        return self.face_present

    def move_running(self) -> bool:
        return self.busy_move

    def set_pose(self, pose: music.Pose, duration: float = 0.04) -> None:
        if self.raised < self.fail_poses:
            self.raised += 1
            raise RuntimeError("daemon POST /api/move/set_target: HTTP 500")
        super().set_pose(pose, duration)


def _run_tone(hz: float, frames: int = 30) -> list[music.StepReport]:
    cfg = music.MusicConfig(enable_moves=False, tracking_enabled=False)
    ctrl, dt = music.MusicController(cfg, FakeClient()), 1.0 / cfg.fps
    return [ctrl.step(_tone(hz, phase=i * dt), dt=dt, now=i * dt) for i in range(frames)]


def test_fft_three_band_mapping_drives_expected_axes():
    low = _run_tone(120.0)
    assert low[-1].features.low > low[-1].features.mid * 3 and low[-1].features.low > low[-1].features.high * 3
    assert max(abs(r.pose.pitch) for r in low) > 0.04
    assert max(abs(r.pose.antenna_left) for r in low) > 0.08
    assert max(abs(r.pose.roll) for r in low) < max(abs(r.pose.pitch) for r in low) * 0.25
    assert max(abs(r.pose.antenna_left - r.pose.antenna_right) for r in low) < 0.02

    mid = _run_tone(500.0)
    assert mid[-1].features.mid > mid[-1].features.low * 3 and mid[-1].features.mid > mid[-1].features.high * 3
    assert max(abs(r.pose.roll) for r in mid) > 0.06
    assert max(abs(r.pose.yaw) for r in mid) < max(abs(r.pose.roll) for r in mid) * 0.25

    high = _run_tone(2500.0)
    assert high[-1].features.high > high[-1].features.low * 3 and high[-1].features.high > high[-1].features.mid * 3
    assert max(abs(r.pose.yaw) for r in high) > 0.06
    assert max(abs(r.pose.antenna_left - r.pose.antenna_right) for r in high) > 0.04


def test_mic_mode_ema_noise_floor_suppresses_steady_hum():
    analyzer = music.BandAnalyzer(music.MusicConfig(input_mode="mic", silence_rms=0.015, enable_moves=False))
    hum = _tone(100.0, amp=0.04)
    for i in range(60):
        feat = analyzer.analyze(hum, now=i * 0.04)
    assert not feat.active
    loud = analyzer.analyze(hum + _tone(500.0, amp=0.25), now=2.4)
    assert loud.active and loud.mid > 0.3


def test_tracking_mutual_exclusion_across_rhythm_and_idle_transitions():
    cfg = music.MusicConfig(idle_timeout_s=5.0, enable_moves=False, tracking_enabled=True)
    client = FakeClient()
    ctrl = music.MusicController(cfg, client)
    tone, silence = _tone(150.0, amp=0.45), np.zeros(cfg.fft_size, dtype=np.float32)

    ctrl.step(tone, 0.04, 0.0)
    assert ctrl.mode == "rhythm" and client.events[:2] == [("tracking", False), client.events[1]] and client.events[1][0] == "pose"

    ctrl.step(silence, 0.04, 1.0)
    ctrl.step(silence, 0.04, 5.5)
    assert ctrl.mode == "rhythm" and ("tracking", True) not in client.events

    ctrl.step(silence, 0.04, 6.1)
    assert ctrl.mode == "idle" and ctrl.tracking_on
    assert client.events.index(("neutral",)) < client.events.index(("tracking", True))

    n = len(client.events)
    ctrl.step(tone, 0.04, 7.0)
    assert ctrl.mode == "rhythm" and not ctrl.tracking_on
    assert client.events[n] == ("tracking", False) and client.events[n + 1][0] == "pose"


def test_idle_perception_face_loss_gaze_wander_and_periodic_scan():
    cfg = music.MusicConfig(idle_timeout_s=1.0, tracking_face_lost_s=3.0, gaze_interval_s=2.0, scan_interval_s=6.0, enable_moves=False)
    client = FakeClient()
    ctrl = music.MusicController(cfg, client)
    silence = np.zeros(cfg.fft_size, dtype=np.float32)

    ctrl.step(_tone(160.0, 0.4), 0.04, 0.0)
    ctrl.step(silence, 0.04, 1.0)
    ctrl.step(silence, 0.04, 2.1)
    assert ctrl.mode == "idle" and ctrl.tracking_on

    client.face_present = True
    ctrl.step(silence, 0.04, 6.0)
    assert ctrl.tracking_on

    client.face_present = False
    ctrl.step(silence, 0.04, 7.1)
    assert ctrl.tracking_on
    ctrl.step(silence, 0.04, 10.2)
    assert not ctrl.tracking_on

    ctrl.step(silence, 0.04, 12.5)
    assert ("gaze",) in client.events

    n = len(client.events)
    ctrl.step(silence, 0.04, 19.0)
    assert ("tracking", True) in client.events[n:] and ctrl.tracking_on


def test_failed_tracking_disable_blocks_rhythm_motion():
    client = FakeClient(disable_ok=False)
    ctrl = music.MusicController(music.MusicConfig(enable_moves=False), client)
    ctrl.step(_tone(140.0, 0.6), 0.04, 0.0)
    assert client.events == [("tracking", False)]


def test_hard_amplitude_and_speed_bounds_never_exceeded():
    cfg = music.MusicConfig(gain=20.0, max_pitch_rad=0.14, max_roll_rad=0.16, max_yaw_rad=0.18, max_antenna_rad=0.35, max_head_speed_rad_s=1.8, max_antenna_speed_rad_s=4.0, enable_moves=False)
    ctrl, rng, prev, dt = music.MusicController(cfg, FakeClient()), np.random.default_rng(42), music.Pose(), 0.04
    for i in range(100):
        frame = np.clip(rng.normal(0.0, 1.0, cfg.fft_size), -1.0, 1.0).astype(np.float32) if i % 6 == 0 else np.clip(_tone(110.0, 0.9, i * dt) + _tone(600.0, 0.9, i * dt) + _tone(2800.0, 0.9, i * dt), -1.0, 1.0)
        p = ctrl.step(frame, dt, i * dt).pose
        assert abs(p.pitch) <= cfg.max_pitch_rad + 1e-6 and abs(p.roll) <= cfg.max_roll_rad + 1e-6 and abs(p.yaw) <= cfg.max_yaw_rad + 1e-6
        assert abs(p.antenna_left) <= cfg.max_antenna_rad + 1e-6 and abs(p.antenna_right) <= cfg.max_antenna_rad + 1e-6
        assert max(abs(p.pitch - prev.pitch), abs(p.roll - prev.roll), abs(p.yaw - prev.yaw)) / dt <= cfg.max_head_speed_rad_s + 1e-3
        assert max(abs(p.antenna_left - prev.antenna_left), abs(p.antenna_right - prev.antenna_right)) / dt <= cfg.max_antenna_speed_rad_s + 1e-3
        prev = p


def test_beat_move_throttle_and_ik_safe_pool():
    assert set(music.SAFE_MOVES).isdisjoint(music.UNSAFE_IK_MOVES)
    cfg = music.MusicConfig(move_cooldown_s=2.0, move_warmup_s=0.4, move_hold_s=0.2, move_min_beat_strength=1.0)
    assert cfg.move_cooldown_s == 4.0
    client = FakeClient()
    ctrl, bed, kick = music.MusicController(cfg, client), _tone(400.0, 0.05), _tone(110.0, 0.95)
    times = []
    for i in range(250):
        rep = ctrl.step(kick if (i >= 15 and i % 25 == 0) else bed, 0.04, i * 0.04)
        if rep.triggered_move:
            assert rep.triggered_move in music.SAFE_MOVES and rep.triggered_move not in music.UNSAFE_IK_MOVES
            times.append(i * 0.04)
    assert len(times) >= 2 and all(b - a >= 4.0 - 1e-6 for a, b in zip(times, times[1:]))
    with pytest.raises(ValueError):
        client.play_move("dance1")


def test_consecutive_http_failures_recover_and_repause_tracking():
    client = FakeClient(fail_poses=3)
    ctrl = music.MusicController(music.MusicConfig(failure_limit=3, enable_moves=False), client)
    tone = _tone(180.0, 0.4)
    for i in range(3):
        ctrl.step(tone, 0.04, i * 0.04)
    assert ("recover",) in client.events and ctrl.failures == 0
    n = len(client.events)
    ctrl.step(tone, 0.04, 0.2)
    assert client.events[n] == ("tracking", False) and client.events[n + 1][0] == "pose"


def test_daemon_client_set_target_falls_back_to_goto_on_404_and_raises_on_500(monkeypatch):
    cfg = music.MusicConfig(daemon_url="http://127.0.0.1:8000", pose_endpoint="auto")
    seen: list[str] = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"

    def fake_open(req, timeout=5.0):
        path = req.full_url.removeprefix("http://127.0.0.1:8000")
        seen.append(path)
        if path == "/api/move/set_target":
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return Resp()

    monkeypatch.setattr(music.urllib.request, "urlopen", fake_open)
    client = music.DaemonClient(cfg)
    client.set_pose(music.Pose(pitch=0.05))
    client.set_pose(music.Pose(pitch=0.06))
    assert seen == ["/api/move/set_target", "/api/move/goto", "/api/move/goto"]

    monkeypatch.setattr(music.urllib.request, "urlopen", lambda req, timeout=5.0: (_ for _ in ()).throw(urllib.error.HTTPError(req.full_url, 500, "Err", {}, None)))
    with pytest.raises(RuntimeError):
        music.DaemonClient(cfg).set_pose(music.Pose(pitch=0.05))


def test_control_http_status_config_and_mode_override():
    ctrl = music.MusicController(music.MusicConfig(enable_moves=False), FakeClient())
    srv = music._start_control_server(ctrl, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert json.loads(urllib.request.urlopen(f"{base}/status", timeout=2).read())["mode"] == "idle"
        req = urllib.request.Request(f"{base}/config", data=json.dumps({"gain": 1.5, "mode_override": "idle"}).encode(), method="POST", headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req, timeout=2).read())["status"]["gain"] == 1.5
        ctrl.step(_tone(140.0, 0.6), 0.04, 0.0)
        assert ctrl.mode == "idle"
        ctrl.update_runtime_config({"mode_override": "auto"})
        ctrl.step(_tone(140.0, 0.6), 0.04, 0.04)
        assert ctrl.mode == "rhythm"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(urllib.request.Request(f"{base}/config", data=b"{bad", method="POST"), timeout=2)
        assert exc.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_offline_wav_dry_run_speech_silence_and_cli_validation(tmp_path):
    json_out = tmp_path / "curve.json"
    with contextlib.redirect_stdout(io.StringIO()):
        assert music.main(["--wav", str(ROOT / "tests/asr_zh_smart_retail.wav"), "--dry-run", "--every", "50", "--json-out", str(json_out)]) == 0
        silent = music.run_wav_analysis(ROOT / "tests/silence.wav", music.MusicConfig(fps=25.0), dry_run=True, print_every=100)
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["summary"]["within_limits"] and data["summary"]["rhythm_frames"] > 0 and len(data["frames"]) == data["summary"]["frames"]
    assert silent["within_limits"] and silent["rhythm_frames"] == 0 and silent["beats"] == 0 and silent["moves_triggered"] == []
    with pytest.raises(SystemExit):
        music.main(["--dry-run"])


def test_active_recorded_move_is_never_interrupted_by_silence_or_idle():
    cfg = music.MusicConfig(idle_timeout_s=1.0, enable_moves=False, tracking_enabled=True)
    client = FakeClient()
    ctrl = music.MusicController(cfg, client)
    tone, silence = _tone(150.0, amp=0.45), np.zeros(cfg.fft_size, dtype=np.float32)

    ctrl.step(tone, 0.04, 0.0)
    assert ctrl.mode == "rhythm"

    # Simulate an official recorded move currently playing on daemon.
    client.busy_move = True
    n = len(client.events)
    ctrl.step(silence, 0.04, 0.5)
    ctrl.step(silence, 0.04, 2.5)  # past idle_timeout_s
    ctrl.update_runtime_config({"mode_override": "idle"})
    ctrl.step(silence, 0.04, 3.0)
    # Neither set_pose nor neutral/tracking may interrupt the active move.
    assert client.events[n:] == []
    assert ctrl.mode == "rhythm" and not ctrl.tracking_on

    # Once the move finishes naturally, idle transition proceeds cleanly.
    client.busy_move = False
    ctrl.step(silence, 0.04, 3.5)
    assert ctrl.mode == "idle" and ctrl.tracking_on
    assert ("neutral",) in client.events[n:]
    assert ("tracking", True) in client.events[n:]
