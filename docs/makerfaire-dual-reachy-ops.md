# 大湾区创客峰会 Reachy Mini 双机部署与操作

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

本地讲解音频放到 `assets/solutions/makerfaire/` 后统一响度：`python3 tools/remaster_wav.py <wav>`。

## 4. 防串扰要点

两台间距保持 1.5 米以上，音乐台音箱背向对话台并优先用 `MUSIC_INPUT_MODE=line_in`；对话台设 `WAKE_BARGE_VAD=0` 避免邻台音乐打断播报。
