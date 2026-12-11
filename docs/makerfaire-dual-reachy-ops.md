# 大湾区创客峰会 Reachy Mini 双机部署与操作

## 0. 有线版 Linux 宿主前置：安装 `reachy-mini==1.16.0` Daemon

有线版 Reachy Mini 接外部 Linux 主机（`mcv-r2x` / `mcv-j50`）时，必须运行 **`reachy-mini==1.16.0`**（Python 3.12 + GStreamer），不能沿用旧版 `1.4.1` 容器（`1.4.1` 缺少 `/api/media/tracking/*` 人脸追踪接口，且非 systemd 托管会导致 watchdog 无法拉起）。

1. 如果主机（如 `mcv-r2x`）当前在跑旧版 `reachy-daemon` / `reachy-claw` 容器，先停掉避免抢占串口和 8000 端口：
```bash
docker compose -f /opt/reachy/docker-compose.runtime.yml down
```

2. 在有线宿主上安装隔离 venv 版 `reachy-mini==1.16.0`（不与 OVA `.venv` 争依赖），预缓存情绪动作集并注册 `reachy-mini-daemon.service`：
```bash
sudo TARGET_USER=recomputer DAEMON_SERIALPORT=/dev/reachy-mini \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 \
  sh scripts/install_wired_daemon.sh
```
验收：
```bash
curl -s http://127.0.0.1:8000/api/daemon/status
```

3. **音频设备隔离（关键）**：`v1.16.0` 的人脸追踪依赖 `GstMediaServer`（不要传 `--no-media`），它会占用 Reachy Mini 自带 USB 摄像头与音频管道。请把 Reachy 自带 USB 留给 daemon，对话台与律动台各自插一块独立 USB reSpeaker 或 USB Line-in 声卡，并通过 `arecord -l` / `aplay -l` 确认卡名后再填入 `OVA_INPUT_DEVICE` / `MUSIC_INPUT_DEVICE`，避免与 daemon 抢独占 `plughw:`。

## 1. 部署（有线版 Linux 主机 / 无线版 CM4）

音乐律动台（全离线，跳过模型下载）：
```bash
TARGET_HOST=mcv-r2x TARGET_USER=recomputer ROLE=music \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 MUSIC_INPUT_MODE=line_in \
  OVA_INPUT_DEVICE=plughw:CARD=Device,DEV=0 INSTALL_SERVICES=1 \
  ./scripts/deploy_to_robot.sh
```

对话交互台（嘈杂展馆参数 + 本地三主题兜底）：
```bash
TARGET_HOST=mcv-j50 TARGET_USER=seeed ROLE=dialogue ENGINE=pipeline \
  DEMO_DAEMON_URL=http://127.0.0.1:8000 OVA_CONSOLE_PORT=8080 WAKE_INJECT_PORT=8090 \
  OVA_INPUT_DEVICE=plughw:CARD=Array,DEV=0 OVA_OUTPUT_DEVICE=default \
  OVA_SOLUTIONS_CONFIG=config/solutions.makerfaire.json \
  WAKE_THRESHOLD=0.50 WAKE_HITS=4 WAKE_VAD_THRESHOLD=0.62 WAKE_ACK_BEFORE_REPLY=0 \
  INSTALL_SERVICES=1 ./scripts/deploy_to_robot.sh
```

- 同机带两台有线版：按 `DEMO_DAEMON_URL`（`:8000` / `:8001`）、`OVA_CONSOLE_PORT`、`WAKE_INJECT_PORT` 隔离。
- 无线版 CM4（`pollen@reachy-mini.local`）保持默认：`ENGINE=pipeline ./scripts/deploy_to_robot.sh`（10 秒回退）。

## 2. 音乐台离线验证与现场微调

```bash
python3 deploy/reachy-music/music_demo.py --wav tests/asr_zh_smart_retail.wav --dry-run
curl -s http://127.0.0.1:8091/status
curl -s -X POST http://127.0.0.1:8091/config -d '{"gain":1.3,"silence_rms":0.018}'
curl -s -X POST http://127.0.0.1:8091/config -d '{"mode_override":"idle"}'   # 或 auto
```

## 3. 对话台展馆配置与物理按键补位

完整环境模板见 [makerfaire-dialogue.env.example](../config/makerfaire-dialogue.env.example) 与 [makerfaire-music.env.example](../config/makerfaire-music.env.example)。
展馆嘈杂喊不醒唤醒词时，用外接小键盘或脚本请求本机 `:8090`（断网仍本地秒播三主题 `.wav`）：

```bash
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍基地车0号"}'
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍具身智能机械臂"}'
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"介绍边缘AI"}'
curl -s -X POST http://127.0.0.1:8090/wake                  # 立即开始听话
curl -s -X POST http://127.0.0.1:8090/inject -d '{"text":"停止"}'
curl -s -X POST http://127.0.0.1:8090/lang                  # 切换中英文
```

上展前确认已生成 6 个离线讲解音频并统一响度（缺失时断网将无法本地播放）：
- `assets/solutions/makerfaire/{mcv0_overview,embodied_arm,edge_ai_iot}_{zh,en}.wav`
- 响度归一化：`python3 tools/remaster_wav.py <wav>`。

## 4. 防串扰要点

两台间距保持 1.5 米以上，音乐台音箱背向对话台并优先用 `MUSIC_INPUT_MODE=line_in`；对话台设 `WAKE_BARGE_VAD=0` 避免邻台音乐打断播报。
