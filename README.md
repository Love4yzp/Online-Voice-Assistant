# Online Voice Assistant

面向 Reachy Mini（有线版外部 Linux 主机与无线版 CM4）及通用 Linux 主机的语音交互与离线音乐律动套件：本地唤醒与识别 + 在线大模型/TTS + 可选场景包 + 离线 FFT 律动控制。

## 核心能力

- **本地唤醒与拾音**：openWakeWord ONNX 离线唤醒 + ALSA 拾音 + Silero VAD（sherpa-onnx，可回退能量阈值）。
- **本地双语 ASR**：sherpa-onnx SenseVoice int8（中/英/粤/日/韩），支持自动判别并回退中文 Paraformer。
- **双对话引擎（单配置切换）**：`pipeline`（本地 ASR -> 千问 LLM + 天气工具 -> 千问流式/批量 TTS）与 `e2e`（GLM-4-Voice 端到端语音直进直出），详见 [docs/dual-engine-architecture.md](docs/dual-engine-architecture.md)。
- **三层解耦场景包（`OVA_SCENARIO`）**：核心代码不绑定任何展厅文案或预录 WAV，通过 `config/scenarios/<name>/scenario.json` 按需切换 `generic`（默认通用助手）、`makerfaire-mcv0`（创客峰会基地车 0 号，无预录 WAV）或 `showroom-10f`（10 楼方案展厅，启用预录三主题 WAV）。
- **离线音乐律动角色（`ROLE=music`）**：`deploy/reachy-music/music_demo.py` 基于实时 FFT 驱动头部与天线律动，静音自动回中并切换 daemon 人脸追踪，全离线运行。
- **外部控制与调试台**：`ova-wake` 内置本机 HTTP 入口（`POST /inject`、`POST /wake`、`GET|POST /lang`）；`ova-console` 提供网页分环节调试台与全链路时间线。

架构说明见 [docs/architecture.md](docs/architecture.md)，双机与有线宿主部署见 [docs/makerfaire-dual-reachy-ops.md](docs/makerfaire-dual-reachy-ops.md)。

## 快速开始（Linux + 麦克风/音箱）

```bash
# 1. 创建虚拟环境并安装依赖（Python 3.10+，需 arecord/aplay）
python3 -m venv .venv
.venv/bin/pip install -e .
# 注：Linux aarch64 + Python 3.12 上 openwakeword==0.6.0 会声明无轮子的 tflite-runtime，
# 本项目使用 onnxruntime，可先装 onnxruntime/numpy/scipy/sherpa-onnx/tqdm/scikit-learn/requests，
# 再执行 `.venv/bin/pip install --no-deps openwakeword==0.6.0 && .venv/bin/pip install --no-deps -e .`。

# 2. 下载本地模型（openWakeWord + Silero VAD + SenseVoice int8）
./scripts/download_models.sh

# 3. 选择硬件配置（可按需修改音频设备）
cp config/hardware/wired-linux-host.json config.json

# 4. 启动语音对话（需 DASHSCOPE_API_KEY；可选 OVA_SCENARIO=generic|makerfaire-mcv0|showroom-10f）
export DASHSCOPE_API_KEY=sk-xxxx
export WAKE_DIALOGUE=1
.venv/bin/python -m ova wake

# 5. 启动网页调试台（默认 :8080）
.venv/bin/python -m ova console
```

模型许可说明见 [MODEL_NOTICE.md](MODEL_NOTICE.md)。

## 场景包与部署

### 有线版 Linux 宿主（如 `mcv-r2x` / `mcv-j50`）

先安装锁定版 `reachy-mini==1.16.0` daemon（Python 3.12 + GStreamer，确保 `/api/media/tracking/*` 可用）：

```bash
sudo TARGET_USER=recomputer DAEMON_SERIALPORT=/dev/reachy-mini \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 \
  sh scripts/install_wired_daemon.sh
```

再按角色部署：

```bash
# 对话交互台（创客峰会场景包，无预录 WAV）
TARGET_HOST=mcv-j50 TARGET_USER=seeed ROLE=dialogue OVA_SCENARIO=makerfaire-mcv0 \
  ENGINE=pipeline DEMO_DAEMON_URL=http://127.0.0.1:8000 \
  OVA_INPUT_DEVICE=plughw:CARD=Array,DEV=0 OVA_OUTPUT_DEVICE=default \
  INSTALL_SERVICES=1 ./scripts/deploy_to_robot.sh

# 音乐律动台（全离线，跳过模型下载）
TARGET_HOST=mcv-r2x TARGET_USER=recomputer ROLE=music \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 MUSIC_INPUT_MODE=line_in \
  OVA_INPUT_DEVICE=plughw:CARD=Device,DEV=0 INSTALL_SERVICES=1 \
  ./scripts/deploy_to_robot.sh
```

### 10 楼方案展厅（无线版 CM4）

```bash
OVA_SCENARIO=showroom-10f ENGINE=pipeline ./scripts/deploy_to_robot.sh
```

部署脚本会在远端自动备份代码与 `/etc/ova.env`，并通过 `rsync --delete` 同步 `src/`、`scripts/`、`config/`、`docs/`、`deploy/`、`tests/`（保留远端 `assets/`、`models/`、`tools/`）。

## 外部文本与语言入口（本机 `:8090`）

```bash
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍一下基地车0号"}'
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"停止"}'
curl -s -X POST http://127.0.0.1:8090/wake
curl -s -X POST http://127.0.0.1:8090/lang -d '{"lang":"en"}'
curl -s http://127.0.0.1:8090/lang
```

## 常用环境变量

配置优先级：`CLI > 环境变量 > 场景包 defaults > 硬件配置 JSON > 内置默认值`。

| 变量 | 默认 | 说明 |
|---|---|---|
| `OVA_SCENARIO` | `generic` | 场景包名称或 JSON 路径（`generic` / `makerfaire-mcv0` / `showroom-10f`） |
| `OVA_SOLUTIONS_CONFIG` | 跟随场景包 | 显式覆盖预录讲解 JSON 路径；设 `off` 强制关闭 |
| `OVA_INPUT_DEVICE` / `OVA_OUTPUT_DEVICE` | `auto` | 有线 Linux 宿主音频输入/输出设备（`WAKE_*` 优先级更高） |
| `WAKE_DIALOGUE` | `0` | `1` 开启唤醒后完整语音对话 |
| `WAKE_ENGINE` | `pipeline` | `pipeline`（本地 ASR -> 千问 -> TTS）或 `e2e`（GLM-4-Voice） |
| `WAKE_THRESHOLD` / `WAKE_HITS` | `0.2` / `3` | 唤醒分数阈值与连续命中帧数 |
| `WAKE_VAD_BACKEND` / `WAKE_VAD_THRESHOLD` | `energy` / `0.50` | VAD 后端（`silero` 或 `energy`）与语音概率阈值 |
| `WAKE_INJECT_HOST` / `WAKE_INJECT_PORT` | `127.0.0.1` / `8090` | 外部触发 HTTP 入口，`0` 关闭 |
| `WAKE_DIALOGUE_LANG` | `zh` | 默认对话语言（`zh` / `en`） |
| `DEMO_DAEMON_URL` | `http://127.0.0.1:8000` | `reachy-mini-daemon` 地址 |
| `OVA_CONSOLE_PORT` | `8080` | 调试台端口 |

## 测试

```bash
uv run --no-project --python 3.12 --with pytest --with numpy --with scipy pytest -q tests/
sh -n scripts/deploy_to_robot.sh scripts/install_service.sh scripts/install_wired_daemon.sh
```

## 目录结构

```text
src/ova/                  # 通用语音核心（wake / vad / asr / llm / tts / dialogue / scenario / console）
src/ova/engines/          # 可切换对话引擎（pipeline / glm_voice）
config/hardware/          # 硬件宿主配置（wired-linux-host / reachy-mini / generic-usb）
config/scenarios/         # 业务场景包（generic / makerfaire-mcv0 / showroom-10f）
deploy/                   # systemd 单元模板、reachy-demo、reachy-music
scripts/                  # 模型下载、有线 daemon 安装、服务安装、远端部署
assets/                   # 唤醒应答音、兜底音频、showroom-10f 专用讲解音频
tools/                    # remaster_wav.py 响度归一工具
tests/                    # 全量离线单元测试与样本音频
docs/                     # architecture / dual-engine-architecture / makerfaire-dual-reachy-*
```

## License

Code: MIT (`LICENSE`). Models: see [MODEL_NOTICE.md](MODEL_NOTICE.md).
