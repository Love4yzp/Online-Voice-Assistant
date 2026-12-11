"""Tests for wired Linux host adaptation, role deployment, and Maker Faire booth config."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OVA_HOME", str(ROOT))

if "openwakeword" not in sys.modules:
    _oww, _mod = types.ModuleType("openwakeword"), types.ModuleType("openwakeword.model")
    _mod.Model = type("Model", (), {"__init__": lambda *a, **k: None, "predict": lambda *a, **k: {}, "reset": lambda self: None})
    _oww.model = _mod
    sys.modules.update({"openwakeword": _oww, "openwakeword.model": _mod})


def _parse_env(path: Path) -> dict[str, str]:
    out = {}
    for line in (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()):
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = shlex.split(v)[0] if v.strip() else ""
    return out


def test_wired_linux_host_config_and_env_precedence(monkeypatch):
    from ova import wake as ova_wake

    cfg_path = ROOT / "config/hardware/wired-linux-host.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert (data["input_device"], data["output_device"]) == ("auto", "auto")
    for k in ("OVA_INPUT_DEVICE", "OVA_OUTPUT_DEVICE", "WAKE_INPUT_DEVICE", "WAKE_OUTPUT_DEVICE"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("OVA_INPUT_DEVICE", "plughw:CARD=Array,DEV=0")
    monkeypatch.setenv("OVA_OUTPUT_DEVICE", "default")
    res = ova_wake.resolve_config(argparse.Namespace(config=cfg_path))
    assert (res["input_device"], res["output_device"]) == ("plughw:CARD=Array,DEV=0", "default")

    monkeypatch.setenv("WAKE_INPUT_DEVICE", "reachymini_audio_src")
    assert ova_wake.resolve_config(argparse.Namespace(config=cfg_path))["input_device"] == "reachymini_audio_src"
    assert ova_wake.resolve_config(argparse.Namespace(config=cfg_path, input_device="plughw:2,0"))["input_device"] == "plughw:2,0"


def test_console_port_prefers_ova_console_port_over_console_port(monkeypatch):
    from ova import console as ova_console

    ports: list[int] = []

    class FakeServer:
        def __init__(self, addr, _h): ports.append(addr[1])
        def serve_forever(self): raise KeyboardInterrupt

    monkeypatch.setattr(ova_console, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(ova_console.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    monkeypatch.setenv("CONSOLE_PORT", "8088")
    monkeypatch.setenv("OVA_CONSOLE_PORT", "8081")
    ova_console.console_main([])
    monkeypatch.delenv("OVA_CONSOLE_PORT", raising=False)
    ova_console.console_main([])
    assert ports == [8081, 8088]


def test_watchdog_supports_music_target_and_external_daemon(monkeypatch):
    monkeypatch.delenv("WATCHDOG_DAEMON_URL", raising=False)
    monkeypatch.setenv("DEMO_DAEMON_URL", "http://127.0.0.1:8001/")
    monkeypatch.setenv("WATCHDOG_TARGET_SERVICE", "reachy-music")
    monkeypatch.setenv("WATCHDOG_DAEMON_SERVICE", "none")

    spec = importlib.util.spec_from_file_location("reachy_watchdog_param", ROOT / "deploy/reachy-demo/watchdog.py")
    wd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wd)
    assert (wd.DAEMON, wd.TARGET_SERVICE) == ("http://127.0.0.1:8001", "reachy-music")

    calls = []
    monkeypatch.setattr(wd, "_run_systemctl", lambda *a: calls.append(a) or True)
    t1 = wd._restart_demo(1000.0, 0.0)
    assert t1 == 1000.0 and wd._restart_demo(1010.0, t1) == 1000.0
    wd._restart_daemon_and_demo(2000.0, 0.0)
    assert calls == [("restart", "reachy-music"), ("restart", "reachy-music")]


def test_install_service_renders_both_roles_and_watchdog_targets(tmp_path):
    script = ROOT / "scripts/install_service.sh"
    cases = (
        ("music", ("reachy-music.service", "reachy-demo-watchdog.service"), "WATCHDOG_TARGET_SERVICE=reachy-music", "music.log"),
        ("dialogue", ("ova-wake.service", "ova-console.service", "reachy-demo.service", "reachy-demo-watchdog.service"), "WATCHDOG_TARGET_SERVICE=reachy-demo", "demo.log"),
    )
    for role, units, wd_target, wd_log in cases:
        out = tmp_path / role
        env = {**os.environ, "DRY_RUN": "1", "SYSTEMD_DIR": str(out), "TARGET_USER": "recomputer",
               "DEMO_DAEMON_URL": "http://127.0.0.1:8001", "OVA_CONSOLE_PORT": "8081", "WAKE_INJECT_PORT": "8091"}
        subprocess.run(["sh", str(script), role, "/home/recomputer/ova", "recomputer"], env=env, capture_output=True, text=True, check=True)
        for name in units:
            text = (out / name).read_text(encoding="utf-8")
            assert "__" not in text
            if name != "reachy-demo-watchdog.service":
                assert "User=recomputer" in text
            if name == "reachy-demo-watchdog.service":
                assert wd_target in text and wd_log in text
            if name in ("reachy-music.service", "reachy-demo.service", "reachy-demo-watchdog.service"):
                assert "http://127.0.0.1:8001" in text
            if name == "ova-console.service":
                assert "8081" in text
            if name == "ova-wake.service":
                assert "8091" in text


def test_deploy_script_rejects_invalid_role_without_ssh():
    res = subprocess.run(["sh", str(ROOT / "scripts/deploy_to_robot.sh")], env={**os.environ, "ROLE": "invalid"}, capture_output=True, text=True, check=False)
    assert res.returncode == 2 and "invalid ROLE" in res.stderr


def test_install_wired_daemon_dry_run_pins_v1_16_0_and_renders_unit(tmp_path):
    script = ROOT / "scripts/install_wired_daemon.sh"
    out = tmp_path / "systemd"
    env = {
        **os.environ,
        "DRY_RUN": "1",
        "SYSTEMD_DIR": str(out),
        "TARGET_USER": "recomputer",
        "INSTALL_DIR": "/home/recomputer/ova",
        "DEMO_DAEMON_URL": "http://127.0.0.1:8001",
        "DAEMON_SERIALPORT": "/dev/reachy-mini",
    }
    res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True, check=True)
    assert "reachy-mini==1.16.0" in res.stdout
    unit = (out / "reachy-mini-daemon.service").read_text(encoding="utf-8")
    assert "__" not in unit
    assert "User=recomputer" in unit
    assert "--serialport /dev/reachy-mini" in unit
    assert "--fastapi-port 8001" in unit
    assert "--dataset-update-interval 0" in unit


def test_makerfaire_solutions_bilingual_matching_and_keypad_aliases():
    from ova.solutions import load_solution_intros, match_solution_intro

    cfg = ROOT / "config/solutions.makerfaire.json"
    intros = load_solution_intros(cfg)
    assert len(intros) == 6 and len({str(i.audio_path) for i in intros}) == 6
    for q, exp_id, exp_lang in (
        ("介绍一下基地车0号", "mcv0_overview", "zh"), ("主题1", "mcv0_overview", "zh"), ("introduce mobile command vehicle", "mcv0_overview", "en"),
        ("讲讲具身智能机械臂", "embodied_arm", "zh"), ("主题2", "embodied_arm", "zh"), ("tell me about the robotic arm", "embodied_arm", "en"),
        ("介绍一下边缘AI套件", "edge_ai_iot", "zh"), ("主题3", "edge_ai_iot", "zh"), ("edge ai showcase", "edge_ai_iot", "en"),
    ):
        m = match_solution_intro(q, config_path=cfg)
        assert m is not None and (m.id, m.language) == (exp_id, exp_lang)


def test_makerfaire_offline_intro_routes_without_calling_cloud_engine(tmp_path, monkeypatch):
    from ova.dialogue import _playback_from_text

    src = ROOT / "config/solutions.makerfaire.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    (tmp_path / "config").mkdir()
    (tmp_path / "config/solutions.makerfaire.json").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    for item in data["solutions"]:
        for key in ("audio_zh", "audio_en"):
            p = tmp_path / item[key]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"RIFFstub")

    monkeypatch.setenv("OVA_HOME", str(tmp_path))
    monkeypatch.setenv("OVA_SOLUTIONS_CONFIG", "config/solutions.makerfaire.json")

    calls = 0
    class OfflineCloud:
        name, needs_transcript = "offline-cloud", True
        def respond(self, *a):
            nonlocal calls
            calls += 1
            raise RuntimeError("network down")

    backend = type("B", (), {"play_file": lambda self, *a, **k: None})()
    for q, wav in (("介绍基地车0号", "mcv0_overview_zh.wav"), ("介绍具身智能机械臂", "embodied_arm_zh.wav"), ("edge ai showcase", "edge_ai_iot_en.wav")):
        route: dict = {}
        state = _playback_from_text(backend, ROOT / "assets", asr=None, cfg={}, text=q, samples=np.zeros(1600, dtype=np.int16), engine=OfflineCloud(), route=route)
        assert state is not None and state.path.name == wav and route.get("routed") == "solution_intro"
    assert calls == 0


def test_makerfaire_env_examples_enforce_noisy_venue_and_music_defaults():
    dlg = _parse_env(ROOT / "config/makerfaire-dialogue.env.example")
    assert (dlg["OVA_ROLE"], dlg["WAKE_THRESHOLD"], dlg["WAKE_HITS"], dlg["WAKE_VAD_THRESHOLD"], dlg["WAKE_ACK_BEFORE_REPLY"]) == ("dialogue", "0.50", "4", "0.62", "0")
    assert dlg["OVA_SOLUTIONS_CONFIG"] == "config/solutions.makerfaire.json" and "60字" in dlg["QWEN_SYSTEM_PROMPT"] and "MCV-0" in dlg["QWEN_SYSTEM_PROMPT_EN"]

    mus = _parse_env(ROOT / "config/makerfaire-music.env.example")
    assert mus["OVA_ROLE"] == "music" and mus["MUSIC_INPUT_MODE"] == "line_in"
    assert float(mus["MUSIC_IDLE_TIMEOUT_S"]) == 5.0 and float(mus["MUSIC_MOVE_COOLDOWN_S"]) >= 4.0
