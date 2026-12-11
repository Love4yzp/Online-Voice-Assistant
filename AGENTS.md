# AGENTS.md

Multi-host voice assistant and offline music-rhythm controller for **Reachy Mini** (both wired Linux hosts such as `mcv-r2x`/`mcv-j50` and wireless CM4). Supports two switchable dialogue engines (`pipeline`: local ASR -> Qwen LLM -> Qwen TTS; `e2e`: GLM-4-Voice speech-to-speech), a local web console, an offline FFT music-rhythm service, and scenario packs selected via `OVA_SCENARIO`.

## Commands

```bash
# Run full offline test suite (no hardware, models, or network required)
uv run --no-project --python 3.12 --with pytest --with numpy --with scipy pytest -q tests/

# Validate shell deployment scripts
sh -n scripts/deploy_to_robot.sh scripts/install_service.sh scripts/install_wired_daemon.sh

# Run offline FFT music-rhythm dry-run against a WAV file
python3 deploy/reachy-music/music_demo.py --wav tests/asr_zh_smart_retail.wav --dry-run

# Local wake / dialogue / debug console (Linux + ALSA)
.venv/bin/python -m ova wake
.venv/bin/python -m ova console
```

## Context Pointers

- Read `docs/architecture.md` for module layout, latency budget, and event log keys.
- Read `docs/dual-engine-architecture.md` when working on `pipeline` vs `e2e` (`src/ova/engines/`).
- Read `docs/makerfaire-dual-reachy-ops.md` and `docs/makerfaire-dual-reachy-plan.md` for wired Linux host deployment, `reachy-mini==1.16.0` daemon setup, and dual-unit booth operations.

## Three-Layer Layout

Keep core runtime, hardware hosts, and business scenarios strictly separated:

1. **Core runtime (`src/ova/`, `deploy/`)**: hardware-agnostic and scenario-agnostic. Never embed showroom copy or pre-recorded WAV paths inside `src/ova/`.
2. **Hardware profiles (`config/hardware/`)**: `wired-linux-host.json` (any Linux host), `reachy-mini.json` (wireless CM4), `generic-usb.json`.
3. **Scenario packs (`config/scenarios/<name>/scenario.json`)**: selected by `OVA_SCENARIO` (default `generic`), loaded by `src/ova/scenario.py`.
   - `generic`: neutral bilingual assistant, `solutions_config: null` (no pre-recorded WAVs).
   - `makerfaire-mcv0`: Maker Faire GBA / MCV-0 bilingual persona + noisy-venue acoustic defaults, `solutions_config: null`.
   - `showroom-10f`: 10F Solution Showroom persona + `config/scenarios/showroom-10f/solutions.json` (`assets/solutions/*.wav`).

Config precedence: CLI > environment (`WAKE_*`, `OVA_*`, `QWEN_SYSTEM_PROMPT*`) > scenario pack `defaults` > hardware JSON > built-in neutral defaults. Setting `OVA_SOLUTIONS_CONFIG=off` explicitly disables pre-recorded WAV routing under any scenario.

## Technical Invariants

- **Wired Reachy Mini daemon**: pin `reachy-mini==1.16.0` on Python 3.12 in an isolated venv via `scripts/install_wired_daemon.sh` (`deploy/reachy-mini-daemon.service`). Earlier `1.4.1` lacks `/api/media/tracking/*`.
- **GStreamer + ALSA audio isolation**: `v1.16.0` face tracking requires `GstMediaServer` (do not pass `--no-media`), which holds Reachy Mini's built-in USB camera and audio. Assign OVA / music capture to a separate USB reSpeaker or USB Line-in card.
- **Wake model filtering**: `models/` holds wake, VAD, and ASR ONNX files together; keep non-wake ONNX filenames excluded in `FEATURE_MODELS` so openWakeWord only loads wake models.
- **Wake acknowledgement pool**: `assets/*.wav` is scanned as the random wake-ack pool; keep fallback and scenario WAVs inside subdirectories (`assets/fallback/`, `assets/solutions/`).
- **GLM-4-Voice audio defaults**: keep `glm_voice_pcm_rate=24000` (raw mono PCM; 44100 plays 1.84x too fast), `glm_voice_target_rms=0.09`, and `glm_voice_timeout_s=10`. `e2e` has no function calling and skips pre-recorded keyword routing; local ASR loads lazily only for barge-in stop/continue commands.
- **Single audio owner**: never run `pipeline` and `e2e` services concurrently against the same capture device.
- **Local external trigger HTTP API**: `ova-wake` serves loopback `POST /inject`, `POST /wake`, and `GET|POST /lang` (`WAKE_INJECT_HOST=127.0.0.1`, `WAKE_INJECT_PORT=8090`, `0` disables). Language state persists in `WAKE_DIALOGUE_LANG_FILE` (`/tmp/ova_lang.state`).
- **Physical motion safety**: never trigger live robot motion via daemon APIs without on-site supervision; run tests offline with mocks or `--dry-run`.
