# 大湾区创客峰会 Reachy Mini 双机部署与展馆操作手册

本文说明如何在任意 Linux 主机（有线版 Reachy Mini）或内置 CM4（无线版）上部署音乐律动台（`ROLE=music`）与对话交互台（`ROLE=dialogue`），以及展馆嘈杂环境下的按键补位与排障方法。

## 1. 宿主无关部署

两台有线版 Reachy Mini 可以分接两台主机（如 `mcv-r2x` 和 `mcv-j50`），也可以接在同一台 Linux 主机上按端口隔离。

### 场景 A：分机部署（推荐）

音乐律动台（全离线，无需模型下载或云端 Key）：

```bash
TARGET_HOST=mcv-r2x TARGET_USER=recomputer ROLE=music \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 \
  MUSIC_INPUT_MODE=line_in \
  OVA_INPUT_DEVICE=plughw:CARD=Device,DEV=0 \
  INSTALL_SERVICES=1 \
  ./scripts/deploy_to_robot.sh
```

对话交互台（峰会主题讲解 + 展馆抗噪参数）：

```bash
TARGET_HOST=mcv-j50 TARGET_USER=seeed ROLE=dialogue ENGINE=pipeline \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 \
  OVA_CONSOLE_PORT=8080 WAKE_INJECT_PORT=8090 \
  OVA_INPUT_DEVICE=plughw:CARD=Array,DEV=0 OVA_OUTPUT_DEVICE=default \
  OVA_SOLUTIONS_CONFIG=config/solutions.makerfaire.json \
  WAKE_THRESHOLD=0.50 WAKE_HITS=4 WAKE_VAD_THRESHOLD=0.62 WAKE_ACK_BEFORE_REPLY=0 \
  INSTALL_SERVICES=1 \
  ./scripts/deploy_to_robot.sh
```

### 场景 B：单台 Linux 主机带两台有线版

给两台 daemon 分配不同端口（`:8000` 与 `:8001`），服务参数按端口隔离：

- 1 号机（音乐台）：`DEMO_DAEMON_URL=http://127.0.0.1:8000`、`MUSIC_CONTROL_PORT=8091`
- 2 号机（对话台）：`DEMO_DAEMON_URL=http://127.0.0.1:8001`、`OVA_CONSOLE_PORT=8081`、`WAKE_INJECT_PORT=8090`

无线版 CM4（`pollen@reachy-mini.local`）保持原有默认参数不变：

```bash
ENGINE=pipeline ./scripts/deploy_to_robot.sh
```

## 2. 音乐台（Reachy Mini #1）离线验证与现场微调

无真机时，用本地 WAV 验证频段响应与安全限幅：

```bash
python3 deploy/reachy-music/music_demo.py --wav tests/asr_zh_smart_retail.wav --dry-run
```

现场运行时可通过本机调试接口微调增益、静音门槛或手动切模式（无需重启服务）：

```bash
# 查看当前状态、三频段能量与姿态
curl -s http://127.0.0.1:8091/status

# 调高增益或收紧静音门槛
curl -s -X POST http://127.0.0.1:8091/config -d '{"gain":1.3,"silence_rms":0.018}'

# 强制切回空闲人脸追踪 / 恢复自动切换
curl -s -X POST http://127.0.0.1:8091/config -d '{"mode_override":"idle"}'
curl -s -X POST http://127.0.0.1:8091/config -d '{"mode_override":"auto"}'
```

## 3. 对话台（Reachy Mini #2）展馆配置与物理按键补位

推荐先参考 [config/makerfaire-dialogue.env.example](../config/makerfaire-dialogue.env.example) 写入 `/etc/ova.env`。核心展馆参数：

| 参数 | 推荐值 | 作用 |
|---|---|---|
| `WAKE_THRESHOLD` | `0.50` | 压低嘈杂场馆误唤醒 |
| `WAKE_HITS` | `4` | 需连续 4 帧（320ms）超阈值才触发 |
| `WAKE_VAD_THRESHOLD` | `0.62` | 过滤背景音乐和人声底噪 |
| `WAKE_ACK_BEFORE_REPLY` | `0` | 去掉缓冲提示音，降低首包感知延迟 |
| `WAKE_BARGE_VAD` | `0` | 关闭人声自动打断，避免邻台音乐打断播报 |
| `OVA_SOLUTIONS_CONFIG` | `config/solutions.makerfaire.json` | 启用峰会三主题本地音频兜底 |

### 物理按键 / 调试脚本补位（防现场太吵喊不醒）

`ova-wake` 默认监听 `http://127.0.0.1:8090`（`WAKE_INJECT_PORT`）。外接 USB 小键盘、旋钮或网页按钮可直接发 HTTP 请求，走与语音完全相同的路由和打断逻辑，断网时三主题讲解依然本地秒播：

```bash
# 按键 1：播放「基地车 0 号」本地讲解
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍基地车0号"}'

# 按键 2：播放「具身智能机械臂」本地讲解
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍具身智能机械臂"}'

# 按键 3：播放「边缘 AI 与 IoT」本地讲解
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍边缘AI"}'

# 按键 4：立即开始一轮听话（跳过唤醒词）
curl -s -X POST http://127.0.0.1:8090/wake

# 按键 5：立即停止当前播报
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"停止"}'

# 长按 / 按键 6：切换中英文（讲解选版与 LLM 回答同步切换）
curl -s -X POST http://127.0.0.1:8090/lang
curl -s http://127.0.0.1:8090/lang
```

### 准备本地兜底 `.wav` 音频

将录好或合成的讲解音频放到 `assets/solutions/makerfaire/` 下，对应 `config/solutions.makerfaire.json` 中的 6 个路径（3 主题 × 中英），并用现有工具统一为 16kHz 立体声和一致响度：

```bash
python3 tools/remaster_wav.py assets/solutions/makerfaire/mcv0_overview_zh.wav
```

## 4. 双机防串扰与回退

1. 音乐台与对话台间距保持 1.5 米以上，音乐台音箱背向对话台。
2. 音乐台优先使用 USB 声卡 Line-in 直采（`MUSIC_INPUT_MODE=line_in`），避免展馆人声触发律动。
3. 对话台异常需要快速切回半在线模式时，10 秒回退命令：

```bash
TARGET_HOST=<主机> TARGET_USER=<用户> ENGINE=pipeline ./scripts/deploy_to_robot.sh
```
