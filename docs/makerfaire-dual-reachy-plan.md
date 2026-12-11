# 更新计划：Reachy Mini 双机展示（有线版通用主机部署 · 音乐律动 + 对话交互）

## 1. 背景与目标

在大湾区国际创客峰会等展会场景下，基地车（MCV-0）需要同时运行两台**有线版 Reachy Mini**（由外部 Linux 主机驱动，如 `mcv-r2x` / `mcv-j50`，同时保持兼容无线版内置 CM4）：

1. **Reachy Mini #1（音乐 / 频率律动互动台）**：随现场音乐或环境音频频段实时完成头部与天线律动，空闲时切回人脸追踪与观众轻量互动；**零云端依赖、弱网可用**。
2. **Reachy Mini #2（对话交互台）**：基于本仓库现有 `ova-wake` + `ova-console` + `reachy-demo`（Motion v2）主栈，定制峰会/基地车主题讲解与人设，并针对嘈杂展馆与弱网做硬兜底。

### 为什么支持任意 Linux 主机（不锁死无线版 CM4）
本仓库核心链路（openWakeWord + Silero VAD + SenseVoice ONNX + DashScope/GLM + `reachy-mini-daemon` HTTP API）完全基于标准 Python 3.10+、ALSA 与 HTTP 接口，无 CM4 私有硬件绑定。只需将原本硬编码在无线版部署脚本中的「用户 `pollen` / 本机音频别名 `reachymini_audio_*` / 单实例 `:8000` 端口」参数化，即可同一套代码部署到：
- 无线版 Reachy Mini 本体（CM4）
- 有线版 Reachy Mini + `mcv-r2x`（reComputer CM5）
- 有线版 Reachy Mini + `mcv-j50`（Jetson AGX Orin）或任意 Linux 盒子（甚至单台主机带两台有线版，按端口 `:8000` / `:8001` 隔离）

---

## 2. 总体架构与双角色划分

同一仓库通过「主机档案 + 角色服务」区分部署，不拆仓、不互相干扰：

| 角色 (`OVA_ROLE`) | 启用服务 | 依赖云端？ | 硬件与音频 | 控制入口 |
|---|---|---|---|---|
| `music`（律动台） | `reachy-music.service` + `reachy-demo-watchdog.service` | **否（全离线）** | Reachy Daemon (`DEMO_DAEMON_URL`) + USB 声卡/Line-in 或麦克风 | 本机/局域网轻量调试接口（调增益、静音门槛、手动切模式） |
| `dialogue`（对话台） | `ova-wake.service` + `ova-console.service` + `reachy-demo.service` + `reachy-demo-watchdog.service` | 开放问答走云端；**主题讲解全本地 `.wav` 兜底** | Reachy Daemon + USB 麦阵/reSpeaker + 扬声器 | 网页调试台 (`:8080`) + 外部注入入口 (`:8090/inject`, `/wake`, `/lang`) |

---

## 3. 工作项拆解

### W1. 通用 Linux 宿主适配（解耦 CM4 / `pollen` 硬编码）
- **新增通用硬件配置模板**：
  - `config/hardware/wired-linux-host.json`：支持有线版 Reachy Mini 接外部 Linux 主机（如 `mcv-r2x` / `mcv-j50`），音频输入/输出改为可通过环境变量 `OVA_INPUT_DEVICE`、`OVA_OUTPUT_DEVICE` 指定（如 `plughw:CARD=Array,DEV=0` 或 `default`）。
- **参数化部署脚本与 systemd 模板**：
  - 扩展 `scripts/deploy_to_robot.sh` 与 `scripts/install_service.sh`：
    - 支持 `TARGET_HOST`、`TARGET_USER`（默认 `pollen`，有线版主机可设为 `recomputer` / `seeed`）、`INSTALL_DIR`（默认 `/home/<user>/ova`）。
    - 支持 `ROLE=dialogue | music` 选择安装对应服务集。
    - 支持 `DEMO_DAEMON_URL`（默认 `http://127.0.0.1:8000`，多机同宿主机时可指定 `:8001`）与 `OVA_CONSOLE_PORT`、`WAKE_INJECT_PORT` 避免端口冲突。
    - 保留部署前自动打包 `backups/pre-deploy-*.tar.gz` 与 10 秒回退流程。

### W2. Reachy Mini #1：音乐 / 频率律动交互模块（新增 `deploy/reachy-music/`）
基于本仓库 `deploy/reachy-demo/demo.py`（daemon HTTP API + tracking 互斥逻辑）与 `watchdog.py` 扩展：

- **音频采集与实时 FFT 分析（20–30Hz）**：
  - 支持两种输入模式：
    1. **Line-in / USB 声卡直采（展台强烈推荐）**：从现场音箱分路直接采集音乐信号，完全不受展馆人声干扰。
    2. **环境麦克风收音**：带自适应噪声底噪估计（EMA noise floor），过滤恒定背景嗡嗡声。
  - 三频段映射：
    - **低频鼓点（60–200Hz）+ 节拍峰值检测** → 驱动头部 `pitch` 点头 + 双天线同步打拍；
    - **中频能量（200–1200Hz）** → 驱动 `roll` 左右律动摇摆；
    - **高频能量（1200–4000Hz）** → 驱动 `yaw` 轻微扭动与天线颤动。
  - **高潮节拍 / 拍手触发动作池**：节流间隔（如 ≥ 4s）触发已验证 IK 安全的官方/自定义短动作（跳过已在 `reachy-demo` 中确认 IK 不可达的动作）。
- **静音交互与感知切换**：
  - 音频低于静音阈值持续 `MUSIC_IDLE_TIMEOUT_S`（默认 5s）后，平滑回中位并开启 daemon 原生人脸追踪（有人靠近时转头看人；无人时每 8s 微幅 gaze 游移）。
  - 音乐一响或有拍手脉冲，**先显式关闭 daemon tracking 再切入律动控制**，杜绝与 daemon 争夺头部控制权。
- **硬安全限幅与自愈**：
  - 严格限制单帧角速度与最大偏转角（如 `MUSIC_MAX_PITCH/ROLL/YAW_RAD` 硬上限），连续通信失败 ≥ 3 次自动触发 daemon backend 恢复；配合 `watchdog.py` 兜底。
- **独立服务与离线测试模式**：
  - 新增 `deploy/reachy-music/music_demo.py` 与 `deploy/reachy-music/reachy-music.service`。
  - 支持 `--wav <file.wav> --dry-run` 离线回放本地音乐文件并打印实时姿态输出，方便无真机时在 Mac 本机调参验证。

### W3. Reachy Mini #2：场景包解耦与峰会对话台定制
将 10 楼方案展厅的硬编码人设和预录 `.wav`（`solutions.json`）从通用核心抽离为场景包 `config/scenarios/<name>/scenario.json`（通过 `OVA_SCENARIO` 选择，默认 `generic` 无预录 `.wav`）：

- **三套场景包**：
  - `generic`（默认）：中性通用桌面语音助手，不挂载任何预录 `.wav`。
  - `makerfaire-mcv0`：大湾区创客峰会 / 基地车 0 号向导人设（单轮 ≤ 60 字、口语化、双语）+ 展馆声学默认参数（`threshold=0.50`、`hits=4`、`vad_threshold=0.62`、`barge_in_vad=false`、`ack_before_reply=false`），**不依赖预录 `.wav`**，所有对话和按键注入直走 LLM + 流式 TTS。
  - `showroom-10f`：保留 10 楼方案展厅原有三主题人设与 `solutions.json` + `assets/solutions/*.wav` 绑定，零回归。
- **展馆按键补位**：
  - 利用现有 `POST :8090/inject` 与 `POST :8090/wake`，在网页调试台或外接 USB 小键盘上提供一键触发话题、「立即开始听话」「停止」「切换中英文」，防止展馆过吵喊不醒唤醒词。

### W4. 双机同场声学防串扰规范
- 音乐台与对话台物理间距尽量 ≥ 1.5m，音乐台外放背向对话台；优先采用音乐台 Line-in 直采。
- 对话台在强背景音乐下建议关闭无唤醒持续打断或提高 `barge_in_threshold`，确保音乐节拍不会误打断对话台播报。

---

## 4. 实施阶段与验收标准

- [x] **Phase 1 — 宿主无关化**：补齐 `config/hardware/wired-linux-host.json`、有线宿主 `reachy-mini==1.16.0` daemon 安装脚本与 systemd 模板（`scripts/install_wired_daemon.sh` / `deploy/reachy-mini-daemon.service`），参数化 `deploy_to_robot.sh` / `install_service.sh` 支持任意 Linux 主机与 `ROLE=dialogue|music`。
- [x] **Phase 2 — 音乐律动模块开发与离线验收**：实现 `deploy/reachy-music/music_demo.py` + 单元测试 + `--wav --dry-run` 离线律动曲线验证（确认频段响应、静音切 tracking 互斥、幅度硬上限）。
- [x] **Phase 3 — 场景包解耦与峰会配置**：拆分 `config/scenarios/{generic,makerfaire-mcv0,showroom-10f}/scenario.json`，核心默认切至无预录 WAV 的 `generic`，峰会对话台通过 `OVA_SCENARIO=makerfaire-mcv0` 启用，全量离线 pytest 通过。
- [ ] **Phase 4 — 真机部署与双机联调**：
  - 在目标 Linux 主机（`mcv-r2x` / `mcv-j50`）停掉旧版 `1.4.1` 容器，用 `scripts/install_wired_daemon.sh` 安装固定版 `reachy-mini==1.16.0`（Python 3.12 + GStreamer）并验证音频设备隔离，再分别部署 `ROLE=music` 与 `ROLE=dialogue OVA_SCENARIO=makerfaire-mcv0`。
  - 验收：音乐台持续播放 30 分钟无 IK 报错/无卡死，静音切人脸追踪正常；对话台在车载 5G 下 3 轮问答流畅，按键注入正常响应；断电重启 2 分钟内双机自动就绪。
