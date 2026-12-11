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


def test_scenario_packs_decouple_generic_makerfaire_and_showroom(monkeypatch):
    from ova import wake as ova_wake
    from ova.dialogue import _playback_from_text
    from ova.engines.base import Reply
    from ova.engines.glm_voice import GlmVoiceEngine
    from ova.llm import system_prompt
    from ova.solutions import load_solution_intros, match_solution_intro

    for k in ("OVA_SCENARIO", "OVA_SOLUTIONS_CONFIG", "QWEN_SYSTEM_PROMPT", "QWEN_SYSTEM_PROMPT_EN", "GLM_VOICE_PERSONA"):
        monkeypatch.delenv(k, raising=False)

    # 1. Default (generic): neutral persona, zero showroom WAVs, showroom words reach LLM
    assert load_solution_intros() == []
    assert match_solution_intro("介绍智慧空间") is None
    assert "10 楼" not in system_prompt("zh") and "10th floor" not in system_prompt("en")
    assert "展厅" not in GlmVoiceEngine({}).persona

    calls: list[str] = []
    class FakeLlm:
        name, needs_transcript = "fake-llm", True
        def respond(self, _samples, text, _cfg):
            calls.append(text)
            return Reply(audio_path=ROOT / "tests/asr_zh_smart_retail.wav", text="ok")

    backend = type("B", (), {"play_file": lambda self, *a, **k: None})()
    route: dict = {}
    state = _playback_from_text(backend, ROOT / "assets", asr=None, cfg={}, text="介绍智慧空间",
                                samples=np.zeros(1600, dtype=np.int16), engine=FakeLlm(), route=route)
    assert state is not None and route.get("routed") == "chat" and calls == ["介绍智慧空间"]

    # 2. makerfaire-mcv0: MCV-0 persona + noisy-venue defaults, zero pre-recorded WAVs
    monkeypatch.setenv("OVA_SCENARIO", "makerfaire-mcv0")
    assert load_solution_intros() == []
    assert "基地车0号" in system_prompt("zh") and "MCV-0" in system_prompt("en")
    assert "基地车0号" in GlmVoiceEngine({}).persona
    cfg = ova_wake.resolve_config(argparse.Namespace(config=ROOT / "config/hardware/wired-linux-host.json"))
    assert (cfg["threshold"], cfg["hits"], cfg["vad_threshold"], cfg["ack_before_reply"], cfg["barge_in_vad"]) == (0.50, 4, 0.62, False, False)
    route2: dict = {}
    _playback_from_text(backend, ROOT / "assets", asr=None, cfg=cfg, text="介绍基地车0号",
                        samples=np.zeros(1600, dtype=np.int16), engine=FakeLlm(), route=route2)
    assert route2.get("routed") == "chat" and calls[-1] == "介绍基地车0号"

    # 3. showroom-10f: loads 6 showroom WAV intros; OVA_SOLUTIONS_CONFIG=off overrides it
    monkeypatch.setenv("OVA_SCENARIO", "showroom-10f")
    assert len(load_solution_intros()) == 6
    assert "10 楼" in system_prompt("zh") and "10th floor" in system_prompt("en")
    assert match_solution_intro("介绍智慧空间") is not None
    monkeypatch.setenv("OVA_SOLUTIONS_CONFIG", "off")
    assert load_solution_intros() == [] and match_solution_intro("介绍智慧空间") is None


def test_scenario_overrides_custom_path_fallback_and_pipeline_passthrough(tmp_path, monkeypatch):
    from ova import wake as ova_wake
    from ova.engines import pipeline as pipe
    from ova.engines.glm_voice import GlmVoiceEngine
    from ova.llm import DEFAULT_EN_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT, system_prompt
    from ova.solutions import load_solution_intros

    for k in (
        "OVA_SCENARIO", "OVA_SOLUTIONS_CONFIG",
        "QWEN_SYSTEM_PROMPT", "QWEN_SYSTEM_PROMPT_EN", "GLM_VOICE_PERSONA",
        "WAKE_THRESHOLD",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1. Explicit env prompt overrides beat scenario pack prompts
    monkeypatch.setenv("OVA_SCENARIO", "makerfaire-mcv0")
    monkeypatch.setenv("QWEN_SYSTEM_PROMPT", "自定义中文人设")
    monkeypatch.setenv("QWEN_SYSTEM_PROMPT_EN", "Custom English persona")
    monkeypatch.setenv("GLM_VOICE_PERSONA", "自定义端到端人设")
    assert system_prompt("zh") == "自定义中文人设"
    assert system_prompt("en") == "Custom English persona"
    assert GlmVoiceEngine({}).persona == "自定义端到端人设"

    # 2. Explicit env and CLI threshold beat scenario defaults (makerfaire-mcv0 = 0.50)
    monkeypatch.setenv("WAKE_THRESHOLD", "0.42")
    hw = ROOT / "config/hardware/wired-linux-host.json"
    assert ova_wake.resolve_config(argparse.Namespace(config=hw))["threshold"] == 0.42
    assert ova_wake.resolve_config(argparse.Namespace(config=hw, threshold=0.33))["threshold"] == 0.33

    # 3. Custom scenario JSON path works; missing scenario fails safe to neutral defaults
    for k in ("QWEN_SYSTEM_PROMPT", "QWEN_SYSTEM_PROMPT_EN", "GLM_VOICE_PERSONA", "WAKE_THRESHOLD"):
        monkeypatch.delenv(k, raising=False)
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({
        "id": "custom",
        "solutions_config": None,
        "system_prompt_zh": "定制场景中文提示",
        "system_prompt_en": "Custom scenario EN prompt",
        "defaults": {"threshold": 0.47},
    }), encoding="utf-8")
    monkeypatch.setenv("OVA_SCENARIO", str(custom))
    assert system_prompt("zh") == "定制场景中文提示"
    assert system_prompt("en") == "Custom scenario EN prompt"
    assert ova_wake.resolve_config(argparse.Namespace(config=hw))["threshold"] == 0.47

    monkeypatch.setenv("OVA_SCENARIO", "does-not-exist-scenario")
    assert load_solution_intros() == []
    assert system_prompt("zh") == DEFAULT_SYSTEM_PROMPT
    assert system_prompt("en") == DEFAULT_EN_SYSTEM_PROMPT

    # 4. PipelineEngine.respond() passes cfg["scenario"] through to chat_once system message
    monkeypatch.delenv("OVA_SCENARIO", raising=False)
    seen_systems: list[str] = []
    monkeypatch.setattr(pipe, "chat_once", lambda msgs, **kw: seen_systems.append(msgs[0]["content"]) or {"content": "你好"})
    monkeypatch.setattr(pipe, "synthesize", lambda _txt: b"RIFFstub")
    engine = pipe.PipelineEngine()
    engine.respond(np.zeros(1600, dtype=np.int16), "介绍基地车", {"scenario": "makerfaire-mcv0", "reply_lang": "zh"})
    engine.respond(np.zeros(1600, dtype=np.int16), "hello", {"scenario": "generic", "reply_lang": "en"})
    assert "基地车0号" in seen_systems[0]
    assert "10th floor" not in seen_systems[1] and "desktop voice assistant" in seen_systems[1]


def test_makerfaire_env_examples_enforce_scenario_and_music_defaults():
    dlg = _parse_env(ROOT / "config/makerfaire-dialogue.env.example")
    assert (dlg["OVA_ROLE"], dlg["OVA_SCENARIO"], dlg["WAKE_ENGINE"]) == ("dialogue", "makerfaire-mcv0", "pipeline")
    assert "OVA_SOLUTIONS_CONFIG" not in dlg

    mus = _parse_env(ROOT / "config/makerfaire-music.env.example")
    assert mus["OVA_ROLE"] == "music" and mus["MUSIC_INPUT_MODE"] == "line_in"
    assert float(mus["MUSIC_IDLE_TIMEOUT_S"]) == 5.0 and float(mus["MUSIC_MOVE_COOLDOWN_S"]) >= 4.0
