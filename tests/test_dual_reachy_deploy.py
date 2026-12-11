"""Tests for wired Linux host adaptation, role-based deployment, and Maker Faire booth config."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("OVA_HOME", str(ROOT))

if "openwakeword" not in sys.modules:
    _oww = types.ModuleType("openwakeword")
    _oww_model = types.ModuleType("openwakeword.model")

    class _StubModel:
        def __init__(self, *a, **k):
            pass

        def predict(self, *a, **k):
            return {}

        def reset(self):
            pass

    _oww_model.Model = _StubModel
    _oww.model = _oww_model
    sys.modules["openwakeword"] = _oww
    sys.modules["openwakeword.model"] = _oww_model


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = shlex.split(value)[0] if value.strip() else ""
    return out


class WiredLinuxHostTests(unittest.TestCase):
    def test_wired_linux_host_config_and_env_precedence(self):
        from ova import wake as ova_wake

        cfg_path = ROOT / "config/hardware/wired-linux-host.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(data["input_device"], "auto")
        self.assertEqual(data["output_device"], "auto")

        keys = ("OVA_INPUT_DEVICE", "OVA_OUTPUT_DEVICE", "WAKE_INPUT_DEVICE", "WAKE_OUTPUT_DEVICE")
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)

            # 1) OVA_* aliases override JSON config.
            os.environ["OVA_INPUT_DEVICE"] = "plughw:CARD=Array,DEV=0"
            os.environ["OVA_OUTPUT_DEVICE"] = "default"
            resolved = ova_wake.resolve_config(argparse.Namespace(config=cfg_path))
            self.assertEqual(resolved["input_device"], "plughw:CARD=Array,DEV=0")
            self.assertEqual(resolved["output_device"], "default")

            # 2) Legacy WAKE_* env vars still take precedence over OVA_* aliases.
            os.environ["WAKE_INPUT_DEVICE"] = "reachymini_audio_src"
            resolved = ova_wake.resolve_config(argparse.Namespace(config=cfg_path))
            self.assertEqual(resolved["input_device"], "reachymini_audio_src")

            # 3) Explicit CLI arg overrides all env vars.
            resolved = ova_wake.resolve_config(
                argparse.Namespace(config=cfg_path, input_device="plughw:2,0")
            )
            self.assertEqual(resolved["input_device"], "plughw:2,0")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_console_port_prefers_ova_console_port_over_console_port(self):
        from ova import console as ova_console

        captured: list[tuple[str, int]] = []

        class FakeServer:
            def __init__(self, addr, _handler):
                captured.append(addr)

            def serve_forever(self):
                raise KeyboardInterrupt

        saved = {k: os.environ.get(k) for k in ("OVA_CONSOLE_PORT", "CONSOLE_PORT")}
        try:
            os.environ["CONSOLE_PORT"] = "8088"
            os.environ["OVA_CONSOLE_PORT"] = "8081"
            with (
                patch.object(ova_console, "ThreadingHTTPServer", FakeServer),
                patch.object(ova_console.threading, "Thread"),
            ):
                ova_console.console_main([])
            self.assertEqual(captured[-1][1], 8081)

            os.environ.pop("OVA_CONSOLE_PORT", None)
            with (
                patch.object(ova_console, "ThreadingHTTPServer", FakeServer),
                patch.object(ova_console.threading, "Thread"),
            ):
                ova_console.console_main([])
            self.assertEqual(captured[-1][1], 8088)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_watchdog_supports_music_target_and_external_daemon(self):
        wd_path = ROOT / "deploy/reachy-demo/watchdog.py"
        saved = {
            k: os.environ.get(k)
            for k in (
                "WATCHDOG_DAEMON_URL",
                "DEMO_DAEMON_URL",
                "WATCHDOG_TARGET_SERVICE",
                "WATCHDOG_DAEMON_SERVICE",
            )
        }
        try:
            os.environ.pop("WATCHDOG_DAEMON_URL", None)
            os.environ["DEMO_DAEMON_URL"] = "http://127.0.0.1:8001/"
            os.environ["WATCHDOG_TARGET_SERVICE"] = "reachy-music"
            os.environ["WATCHDOG_DAEMON_SERVICE"] = "none"

            spec = importlib.util.spec_from_file_location("reachy_watchdog_param", wd_path)
            wd = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(wd)

            self.assertEqual(wd.DAEMON, "http://127.0.0.1:8001")
            self.assertEqual(wd.TARGET_SERVICE, "reachy-music")

            calls: list[tuple[str, ...]] = []
            with patch.object(wd, "_run_systemctl", side_effect=lambda *a: calls.append(a) or True):
                t1 = wd._restart_demo(1000.0, 0.0)
                self.assertEqual(t1, 1000.0)
                # Cooldown suppresses immediate repeat.
                t2 = wd._restart_demo(1010.0, t1)
                self.assertEqual(t2, 1000.0)
                # External daemon ("none") restarts only the target service, never reachy-mini-daemon.
                wd._restart_daemon_and_demo(2000.0, 0.0)

            self.assertEqual(calls, [("restart", "reachy-music"), ("restart", "reachy-music")])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_install_service_renders_both_roles_and_watchdog_targets(self):
        script = ROOT / "scripts/install_service.sh"
        with tempfile.TemporaryDirectory() as tmp:
            role_expectations = (
                (
                    "music",
                    ("reachy-music.service", "reachy-demo-watchdog.service"),
                    "WATCHDOG_TARGET_SERVICE=reachy-music",
                    "/home/recomputer/ova/logs/music.log",
                ),
                (
                    "dialogue",
                    (
                        "ova-wake.service",
                        "ova-console.service",
                        "reachy-demo.service",
                        "reachy-demo-watchdog.service",
                    ),
                    "WATCHDOG_TARGET_SERVICE=reachy-demo",
                    "/home/recomputer/ova/logs/demo.log",
                ),
            )
            for role, expected_units, expected_wd_target, expected_wd_log in role_expectations:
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
                subprocess.run(
                    ["sh", str(script), role, "/home/recomputer/ova", "recomputer"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                for unit_name in expected_units:
                    unit_path = out_dir / unit_name
                    self.assertTrue(unit_path.is_file(), msg=f"missing {unit_name}")
                    content = unit_path.read_text(encoding="utf-8")
                    self.assertNotIn("__", content, msg=f"unreplaced placeholder in {unit_name}")
                    if unit_name != "reachy-demo-watchdog.service":
                        self.assertIn("User=recomputer", content)
                    if unit_name == "reachy-demo-watchdog.service":
                        self.assertIn(expected_wd_target, content)
                        self.assertIn(expected_wd_log, content)
                    if unit_name in ("reachy-music.service", "reachy-demo.service", "reachy-demo-watchdog.service"):
                        self.assertIn("http://127.0.0.1:8001", content)
                    if unit_name == "ova-console.service":
                        self.assertIn("8081", content)
                    if unit_name == "ova-wake.service":
                        self.assertIn("8091", content)

    def test_deploy_script_rejects_invalid_role_without_ssh(self):
        script = ROOT / "scripts/deploy_to_robot.sh"
        env = dict(os.environ, ROLE="invalid-role")
        res = subprocess.run(
            ["sh", str(script)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("invalid ROLE", res.stderr)


class MakerFaireDialogueConfigTests(unittest.TestCase):
    def test_makerfaire_solutions_bilingual_matching_and_keypad_aliases(self):
        from ova.solutions import load_solution_intros, match_solution_intro

        cfg_path = ROOT / "config/solutions.makerfaire.json"
        intros = load_solution_intros(cfg_path)
        self.assertEqual(len(intros), 6)
        self.assertEqual(len({str(item.audio_path) for item in intros}), 6)

        cases = [
            ("介绍一下基地车0号", "mcv0_overview", "zh"),
            ("主题1", "mcv0_overview", "zh"),
            ("introduce mobile command vehicle", "mcv0_overview", "en"),
            ("讲讲具身智能机械臂", "embodied_arm", "zh"),
            ("主题2", "embodied_arm", "zh"),
            ("tell me about the robotic arm", "embodied_arm", "en"),
            ("介绍一下边缘AI套件", "edge_ai_iot", "zh"),
            ("主题3", "edge_ai_iot", "zh"),
            ("edge ai showcase", "edge_ai_iot", "en"),
        ]
        for query, expected_id, expected_lang in cases:
            matched = match_solution_intro(query, config_path=cfg_path)
            self.assertIsNotNone(matched, msg=f"unmatched query: {query}")
            self.assertEqual(matched.id, expected_id)
            self.assertEqual(matched.language, expected_lang)

    def test_makerfaire_offline_intro_routes_without_calling_cloud_engine(self):
        from ova.dialogue import _playback_from_text

        class OfflineBackend:
            def __init__(self):
                self.played: list[Path] = []

            def play_file(self, path, timeout=None):
                self.played.append(Path(path))

        class FailingCloudEngine:
            name = "offline-cloud"
            needs_transcript = True

            def __init__(self):
                self.calls = 0

            def respond(self, samples, text, cfg):
                self.calls += 1
                raise RuntimeError("network down")

        src_cfg = ROOT / "config/solutions.makerfaire.json"
        data = json.loads(src_cfg.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg_copy = tmp_root / "config/solutions.makerfaire.json"
            cfg_copy.parent.mkdir(parents=True, exist_ok=True)
            cfg_copy.write_text(src_cfg.read_text(encoding="utf-8"), encoding="utf-8")

            # Create stub local wav files matching the config paths.
            for item in data["solutions"]:
                for key in ("audio_zh", "audio_en"):
                    wav_file = tmp_root / item[key]
                    wav_file.parent.mkdir(parents=True, exist_ok=True)
                    wav_file.write_bytes(b"RIFFstub")

            saved_home = os.environ.get("OVA_HOME")
            saved_sol = os.environ.get("OVA_SOLUTIONS_CONFIG")
            try:
                os.environ["OVA_HOME"] = str(tmp_root)
                os.environ["OVA_SOLUTIONS_CONFIG"] = "config/solutions.makerfaire.json"

                engine = FailingCloudEngine()
                backend = OfflineBackend()
                for query, expected_wav in (
                    ("介绍基地车0号", "mcv0_overview_zh.wav"),
                    ("介绍具身智能机械臂", "embodied_arm_zh.wav"),
                    ("edge ai showcase", "edge_ai_iot_en.wav"),
                ):
                    route: dict = {}
                    state = _playback_from_text(
                        backend,
                        ROOT / "assets",
                        asr=None,
                        cfg={},
                        text=query,
                        samples=np.zeros(1600, dtype=np.int16),
                        engine=engine,
                        route=route,
                    )
                    self.assertIsNotNone(state)
                    self.assertEqual(state.path.name, expected_wav)
                    self.assertEqual(route.get("routed"), "solution_intro")

                self.assertEqual(engine.calls, 0)
            finally:
                if saved_home is None:
                    os.environ.pop("OVA_HOME", None)
                else:
                    os.environ["OVA_HOME"] = saved_home
                if saved_sol is None:
                    os.environ.pop("OVA_SOLUTIONS_CONFIG", None)
                else:
                    os.environ["OVA_SOLUTIONS_CONFIG"] = saved_sol

    def test_makerfaire_env_examples_enforce_noisy_venue_and_music_defaults(self):
        dlg_env = _parse_env_file(ROOT / "config/makerfaire-dialogue.env.example")
        self.assertEqual(dlg_env["OVA_ROLE"], "dialogue")
        self.assertEqual(dlg_env["WAKE_THRESHOLD"], "0.50")
        self.assertEqual(dlg_env["WAKE_HITS"], "4")
        self.assertEqual(dlg_env["WAKE_VAD_THRESHOLD"], "0.62")
        self.assertEqual(dlg_env["WAKE_ACK_BEFORE_REPLY"], "0")
        self.assertEqual(dlg_env["OVA_SOLUTIONS_CONFIG"], "config/solutions.makerfaire.json")
        self.assertIn("60字", dlg_env["QWEN_SYSTEM_PROMPT"])
        self.assertIn("MCV-0", dlg_env["QWEN_SYSTEM_PROMPT_EN"])

        mus_env = _parse_env_file(ROOT / "config/makerfaire-music.env.example")
        self.assertEqual(mus_env["OVA_ROLE"], "music")
        self.assertEqual(mus_env["MUSIC_INPUT_MODE"], "line_in")
        self.assertEqual(float(mus_env["MUSIC_IDLE_TIMEOUT_S"]), 5.0)
        self.assertGreaterEqual(float(mus_env["MUSIC_MOVE_COOLDOWN_S"]), 4.0)


if __name__ == "__main__":
    unittest.main()
