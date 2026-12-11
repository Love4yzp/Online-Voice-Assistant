#!/bin/sh
# Deploy this checkout to a Reachy Mini host (wireless CM4 or wired Linux box)
# and configure the selected role (dialogue | music).
#
# Wireless CM4 defaults (unchanged backwards-compatible behavior):
#   ZHIPUAI_API_KEY=xxx ./scripts/deploy_to_robot.sh            # switch to e2e
#   ENGINE=pipeline ./scripts/deploy_to_robot.sh                # 10s rollback to pipeline
#   DEPLOY_CODE=0 ./scripts/deploy_to_robot.sh                  # config only
#   DEPLOY_MODELS=0 ./scripts/deploy_to_robot.sh                # skip model check
#
# Wired Linux host examples (host-agnostic):
#   TARGET_HOST=mcv-r2x TARGET_USER=recomputer ROLE=music \
#     DEMO_DAEMON_URL=http://127.0.0.1:8000 ./scripts/deploy_to_robot.sh
#   TARGET_HOST=mcv-j50 TARGET_USER=seeed ROLE=dialogue ENGINE=pipeline \
#     DEMO_DAEMON_URL=http://127.0.0.1:8001 OVA_CONSOLE_PORT=8081 \
#     WAKE_INJECT_PORT=8091 OVA_INPUT_DEVICE=plughw:CARD=Array,DEV=0 \
#     OVA_SOLUTIONS_CONFIG=config/solutions.makerfaire.json ./scripts/deploy_to_robot.sh
#
# Key facts:
#   * Target INSTALL_DIR is synced via rsync -az --delete on src/ scripts/ config/ docs/ deploy/ tests/
#     (excluding __pycache__/*.pyc); assets/ models/ tools/ config.json are preserved.
#   * Step 1 always creates backups/pre-deploy-*.tar.gz and /etc/ova.env.bak-* before overwriting.
#   * WAKE_THRESHOLD keeps the device's existing /etc/ova.env value unless passed explicitly.
set -eu

TARGET_USER="${TARGET_USER:-pollen}"
TARGET_HOST="${TARGET_HOST:-reachy-mini.local}"
ROBOT="${ROBOT:-${TARGET_USER}@${TARGET_HOST}}"
INSTALL_DIR="${INSTALL_DIR:-${REMOTE:-/home/${TARGET_USER}/ova}}"
REMOTE="$INSTALL_DIR"
ROLE="${ROLE:-dialogue}"
ENGINE="${ENGINE:-e2e}"
DEPLOY_CODE="${DEPLOY_CODE:-1}"
DEPLOY_MODELS="${DEPLOY_MODELS:-1}"
INSTALL_SERVICES="${INSTALL_SERVICES:-0}"
GITHUB_PROXY="${GITHUB_PROXY:-}"

DEMO_DAEMON_URL="${DEMO_DAEMON_URL:-http://127.0.0.1:8000}"
OVA_CONSOLE_PORT="${OVA_CONSOLE_PORT:-8080}"
WAKE_INJECT_PORT="${WAKE_INJECT_PORT:-8090}"
OVA_INPUT_DEVICE="${OVA_INPUT_DEVICE:-}"
OVA_OUTPUT_DEVICE="${OVA_OUTPUT_DEVICE:-}"
OVA_SOLUTIONS_CONFIG="${OVA_SOLUTIONS_CONFIG:-}"

WAKE_THRESHOLD="${WAKE_THRESHOLD:-}"
WAKE_HITS="${WAKE_HITS:-4}"
WAKE_ACK_BEFORE_REPLY="${WAKE_ACK_BEFORE_REPLY:-0}"
WAKE_VAD_BACKEND="${WAKE_VAD_BACKEND:-silero}"
WAKE_VAD_MODEL_PATH="${WAKE_VAD_MODEL_PATH:-models/silero_vad.onnx}"
WAKE_VAD_THRESHOLD="${WAKE_VAD_THRESHOLD:-0.50}"
WAKE_VAD_MIN_SPEECH_S="${WAKE_VAD_MIN_SPEECH_S:-0.25}"
WAKE_ASR_MODEL_DIR="${WAKE_ASR_MODEL_DIR:-models/asr_sense_voice_zh_en_int8}"

MUSIC_INPUT_MODE="${MUSIC_INPUT_MODE:-}"
MUSIC_INPUT_DEVICE="${MUSIC_INPUT_DEVICE:-}"
MUSIC_CONTROL_PORT="${MUSIC_CONTROL_PORT:-}"

LOCAL="$(cd "$(dirname "$0")/.." && pwd)"

case "$ROLE" in
  dialogue|music) ;;
  *)
    echo "invalid ROLE='$ROLE' (expected: dialogue | music)" >&2
    exit 2
    ;;
esac

DEFAULT_SSH_KEY="$HOME/.ssh/id_ed25519_rebot_codex"
if [ -n "${SSH_KEY:-}" ]; then
  SSH_OPTS="-i $SSH_KEY -o ConnectTimeout=10 -o BatchMode=yes"
elif [ -f "$DEFAULT_SSH_KEY" ]; then
  SSH_KEY="$DEFAULT_SSH_KEY"
  SSH_OPTS="-i $SSH_KEY -o ConnectTimeout=10 -o BatchMode=yes"
else
  SSH_KEY=""
  SSH_OPTS="-o ConnectTimeout=10 -o BatchMode=yes"
fi

RSH="ssh $SSH_OPTS"
SSH="$RSH $ROBOT"

echo "Target: $ROBOT | dir=$REMOTE | role=$ROLE | daemon=$DEMO_DAEMON_URL"

if [ "$ROLE" = "dialogue" ] && [ -z "$WAKE_THRESHOLD" ]; then
  WAKE_THRESHOLD=$($SSH 'sudo grep -E "^WAKE_THRESHOLD=" /etc/ova.env 2>/dev/null | cut -d= -f2' || true)
  WAKE_THRESHOLD="${WAKE_THRESHOLD:-0.50}"
  echo "WAKE_THRESHOLD 未显式传入，沿用设备现值：$WAKE_THRESHOLD"
fi

echo "=== 0) 体检 ==="
if [ "$ROLE" = "dialogue" ]; then
  $SSH 'sudo grep -E "^(OVA_ROLE|DEMO_DAEMON_URL|OVA_CONSOLE_PORT|WAKE_(ENGINE|DIALOGUE|ASR_MODEL_DIR|THRESHOLD|HITS|ACK_BEFORE_REPLY|VAD_BACKEND|VAD_MODEL_PATH|VAD_THRESHOLD|VAD_MIN_SPEECH_S|INJECT_PORT))=" /etc/ova.env 2>/dev/null || true
    sudo grep -q "^ZHIPUAI_API_KEY=." /etc/ova.env 2>/dev/null && echo "ZHIPUAI_API_KEY: 已存在" || echo "ZHIPUAI_API_KEY: 缺失"
    echo "ova-wake: $(systemctl is-active ova-wake 2>/dev/null || true) | ova-console: $(systemctl is-active ova-console 2>/dev/null || true) | reachy-demo: $(systemctl is-active reachy-demo 2>/dev/null || true)"'
else
  $SSH 'sudo grep -E "^(OVA_ROLE|DEMO_DAEMON_URL|OVA_INPUT_DEVICE|MUSIC_)=" /etc/ova.env 2>/dev/null || true
    echo "reachy-music: $(systemctl is-active reachy-music 2>/dev/null || true) | reachy-demo-watchdog: $(systemctl is-active reachy-demo-watchdog 2>/dev/null || true)"'
fi

if [ "$DEPLOY_CODE" = "1" ]; then
  echo
  echo "=== 1) 备份 ==="
  $SSH "mkdir -p '$REMOTE/backups' && cd '$REMOTE' && \
    tar czf backups/pre-deploy-\$(date +%Y%m%d-%H%M%S).tar.gz src scripts config docs deploy tests 2>/dev/null || true; \
    [ -f /etc/ova.env ] && sudo cp /etc/ova.env /etc/ova.env.bak-\$(date +%Y%m%d-%H%M%S) || true; \
    echo 备份完成"

  echo
  echo "=== 2) 同步代码（不碰 models/assets/config.json）==="
  for d in src scripts config docs deploy tests; do
    [ -d "$LOCAL/$d" ] || continue
    rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' -e "$RSH" \
      "$LOCAL/$d/" "$ROBOT:$REMOTE/$d/"
  done
  for f in README.md MODEL_NOTICE.md requirements.txt AGENTS.md pyproject.toml; do
    [ -f "$LOCAL/$f" ] && rsync -az -e "$RSH" "$LOCAL/$f" "$ROBOT:$REMOTE/"
  done
  # 清理可能由 sudo 运行留下的 root 属主缓存（否则后续 rsync 报权限错）
  $SSH "sudo find '$REMOTE/src' -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true"
fi

if [ "$ROLE" = "dialogue" ] && [ "$DEPLOY_MODELS" = "1" ]; then
  echo
  echo "=== 2.5) 确认模型（Silero VAD + SenseVoice ASR）==="
  $SSH "cd '$REMOTE' && \
    if [ ! -f models/silero_vad.onnx ] || [ ! -f models/asr_sense_voice_zh_en_int8/model.int8.onnx ]; then \
      GITHUB_PROXY='$GITHUB_PROXY' sh scripts/download_models.sh sensevoice; \
    else \
      echo '模型已存在，跳过下载'; \
    fi"
elif [ "$ROLE" = "music" ]; then
  echo
  echo "=== 2.5) ROLE=music 全离线模式，跳过语音模型下载 ==="
fi

echo
echo "=== 3) 写入配置（/etc/ova.env，幂等）==="
if [ "$ROLE" = "dialogue" ]; then
  KEY_LINE=""
  if [ -n "${ZHIPUAI_API_KEY:-}" ]; then
    KEY_LINE="ZHIPUAI_API_KEY=$ZHIPUAI_API_KEY"
  fi
  $SSH "sudo ROLE='$ROLE' K='$ENGINE' TH='$WAKE_THRESHOLD' HT='$WAKE_HITS' ACK='$WAKE_ACK_BEFORE_REPLY' VAD='$WAKE_VAD_BACKEND' VADM='$WAKE_VAD_MODEL_PATH' VADT='$WAKE_VAD_THRESHOLD' VADMS='$WAKE_VAD_MIN_SPEECH_S' ASR='$WAKE_ASR_MODEL_DIR' DURL='$DEMO_DAEMON_URL' CPORT='$OVA_CONSOLE_PORT' IPORT='$WAKE_INJECT_PORT' INDEV='$OVA_INPUT_DEVICE' OUTDEV='$OVA_OUTPUT_DEVICE' SOLCFG='$OVA_SOLUTIONS_CONFIG' KL='$KEY_LINE' sh -c 'set -eu
    touch /etc/ova.env
    PATTERN=\"^(OVA_ROLE|DEMO_DAEMON_URL|OVA_CONSOLE_PORT|CONSOLE_PORT|WAKE_INJECT_PORT|WAKE_ENGINE|WAKE_THRESHOLD|WAKE_HITS|WAKE_ACK_BEFORE_REPLY|WAKE_VAD_BACKEND|WAKE_VAD_MODEL_PATH|WAKE_VAD_THRESHOLD|WAKE_VAD_MIN_SPEECH_S|WAKE_ASR_MODEL_DIR)=\"
    [ -n \"\$KL\" ] && PATTERN=\"^(ZHIPUAI_API_KEY)=|\$PATTERN\"
    [ -n \"\$INDEV\" ] && PATTERN=\"^(OVA_INPUT_DEVICE)=|\$PATTERN\"
    [ -n \"\$OUTDEV\" ] && PATTERN=\"^(OVA_OUTPUT_DEVICE)=|\$PATTERN\"
    [ -n \"\$SOLCFG\" ] && PATTERN=\"^(OVA_SOLUTIONS_CONFIG)=|\$PATTERN\"
    grep -v -E \"\$PATTERN\" /etc/ova.env > /tmp/.ova_env_new || true
    {
      echo \"OVA_ROLE=\$ROLE\"
      echo \"DEMO_DAEMON_URL=\$DURL\"
      echo \"OVA_CONSOLE_PORT=\$CPORT\"
      echo \"CONSOLE_PORT=\$CPORT\"
      echo \"WAKE_INJECT_PORT=\$IPORT\"
      echo \"WAKE_ENGINE=\$K\"
      echo \"WAKE_THRESHOLD=\$TH\"
      echo \"WAKE_HITS=\$HT\"
      echo \"WAKE_ACK_BEFORE_REPLY=\$ACK\"
      echo \"WAKE_VAD_BACKEND=\$VAD\"
      echo \"WAKE_VAD_MODEL_PATH=\$VADM\"
      echo \"WAKE_VAD_THRESHOLD=\$VADT\"
      echo \"WAKE_VAD_MIN_SPEECH_S=\$VADMS\"
      echo \"WAKE_ASR_MODEL_DIR=\$ASR\"
      [ -n \"\$INDEV\" ] && echo \"OVA_INPUT_DEVICE=\$INDEV\"
      [ -n \"\$OUTDEV\" ] && echo \"OVA_OUTPUT_DEVICE=\$OUTDEV\"
      [ -n \"\$SOLCFG\" ] && echo \"OVA_SOLUTIONS_CONFIG=\$SOLCFG\"
      [ -n \"\$KL\" ] && echo \"\$KL\"
      true
    } >> /tmp/.ova_env_new
    cat /tmp/.ova_env_new > /etc/ova.env
    rm -f /tmp/.ova_env_new
    chmod 600 /etc/ova.env
    echo \"role=\$ROLE engine=\$K threshold=\$TH hits=\$HT vad=\$VAD/\$VADT daemon=\$DURL console=\$CPORT inject=\$IPORT key=\$(grep -c ^ZHIPUAI_API_KEY= /etc/ova.env || true)\"'"
else
  $SSH "sudo ROLE='$ROLE' DURL='$DEMO_DAEMON_URL' INDEV='$OVA_INPUT_DEVICE' MMODE='$MUSIC_INPUT_MODE' MDEV='$MUSIC_INPUT_DEVICE' MCPORT='$MUSIC_CONTROL_PORT' sh -c 'set -eu
    touch /etc/ova.env
    PATTERN=\"^(OVA_ROLE|DEMO_DAEMON_URL)=\"
    [ -n \"\$INDEV\" ] && PATTERN=\"^(OVA_INPUT_DEVICE)=|\$PATTERN\"
    [ -n \"\$MMODE\" ] && PATTERN=\"^(MUSIC_INPUT_MODE)=|\$PATTERN\"
    [ -n \"\$MDEV\" ] && PATTERN=\"^(MUSIC_INPUT_DEVICE)=|\$PATTERN\"
    [ -n \"\$MCPORT\" ] && PATTERN=\"^(MUSIC_CONTROL_PORT)=|\$PATTERN\"
    grep -v -E \"\$PATTERN\" /etc/ova.env > /tmp/.ova_env_new || true
    {
      echo \"OVA_ROLE=\$ROLE\"
      echo \"DEMO_DAEMON_URL=\$DURL\"
      [ -n \"\$INDEV\" ] && echo \"OVA_INPUT_DEVICE=\$INDEV\"
      [ -n \"\$MMODE\" ] && echo \"MUSIC_INPUT_MODE=\$MMODE\"
      [ -n \"\$MDEV\" ] && echo \"MUSIC_INPUT_DEVICE=\$MDEV\"
      [ -n \"\$MCPORT\" ] && echo \"MUSIC_CONTROL_PORT=\$MCPORT\"
      true
    } >> /tmp/.ova_env_new
    cat /tmp/.ova_env_new > /etc/ova.env
    rm -f /tmp/.ova_env_new
    chmod 600 /etc/ova.env
    echo \"role=\$ROLE daemon=\$DURL input=\${MDEV:-\${INDEV:-default}}\"'"
fi

echo
echo "=== 3.5) 服务单元检查 / 安装 ==="
if [ "$ROLE" = "dialogue" ]; then
  $SSH "sudo sh -c 'set -eu
    unit=/etc/systemd/system/ova-wake.service
    if [ \"$INSTALL_SERVICES\" = \"1\" ] || [ ! -f \"\$unit\" ]; then
      TARGET_USER=\"$TARGET_USER\" INSTALL_DIR=\"$REMOTE\" DEMO_DAEMON_URL=\"$DEMO_DAEMON_URL\" OVA_CONSOLE_PORT=\"$OVA_CONSOLE_PORT\" WAKE_INJECT_PORT=\"$WAKE_INJECT_PORT\" \
        sh \"$REMOTE/scripts/install_service.sh\" dialogue \"$REMOTE\" \"$TARGET_USER\"
    elif grep -q -- \"--threshold\" \"\$unit\"; then
      sed -i \"s#^ExecStart=.*#ExecStart=$REMOTE/.venv/bin/python -m ova wake#\" \"\$unit\"
      systemctl daemon-reload
      echo 已移除 ExecStart 中写死的 --threshold/--hits
    else
      echo ExecStart 已由环境变量控制
    fi'"
else
  $SSH "sudo sh -c 'set -eu
    unit=/etc/systemd/system/reachy-music.service
    if [ \"$INSTALL_SERVICES\" = \"1\" ] || [ ! -f \"\$unit\" ]; then
      TARGET_USER=\"$TARGET_USER\" INSTALL_DIR=\"$REMOTE\" DEMO_DAEMON_URL=\"$DEMO_DAEMON_URL\" \
        sh \"$REMOTE/scripts/install_service.sh\" music \"$REMOTE\" \"$TARGET_USER\"
    else
      echo reachy-music.service 已就绪
    fi'"
fi

echo
echo "=== 4) 重启并验证 ==="
if [ "$ROLE" = "dialogue" ]; then
  $SSH "sudo systemctl restart ova-wake && sleep 6 && echo \"ova-wake: \$(systemctl is-active ova-wake)\" && \
    (systemctl is-enabled ova-console >/dev/null 2>&1 && sudo systemctl restart ova-console || true) && \
    (systemctl is-enabled reachy-demo >/dev/null 2>&1 && sudo systemctl restart reachy-demo || true) && \
    sudo journalctl -u ova-wake --since '-20s' --no-pager | grep -E 'AUDIO input=|MODEL wake=|E2E_READY|ASR_READY|ERROR|Traceback' | tail -6 || true"
  echo
  echo "完成：role=$ROLE host=$ROBOT engine=$ENGINE threshold=$WAKE_THRESHOLD hits=$WAKE_HITS ack_before_reply=$WAKE_ACK_BEFORE_REPLY vad=$WAKE_VAD_BACKEND asr=$WAKE_ASR_MODEL_DIR daemon=$DEMO_DAEMON_URL"
  echo "实时观察：$SSH 'sudo journalctl -u ova-wake -f | grep -E \"ENGINE |E2E_|REPLY_READY|PLAYBACK|ASR_RESULT\"'"
  echo "10秒回退：TARGET_HOST=$TARGET_HOST TARGET_USER=$TARGET_USER ENGINE=pipeline $0"
else
  $SSH "sudo systemctl restart reachy-music && sleep 3 && echo \"reachy-music: \$(systemctl is-active reachy-music)\" && \
    (systemctl is-enabled reachy-demo-watchdog >/dev/null 2>&1 && sudo systemctl restart reachy-demo-watchdog || true) && \
    sudo journalctl -u reachy-music --since '-20s' --no-pager | tail -8 || true"
  echo
  echo "完成：role=$ROLE host=$ROBOT daemon=$DEMO_DAEMON_URL"
  echo "实时观察：$SSH 'sudo journalctl -u reachy-music -f'"
  echo "回退备份：$SSH 'ls -lt $REMOTE/backups/pre-deploy-*.tar.gz | head -3'"
fi
