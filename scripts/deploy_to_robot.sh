#!/bin/sh
# Deploy to a wireless CM4 (default pollen@reachy-mini.local) or any wired Linux host.
#   ENGINE=pipeline ./scripts/deploy_to_robot.sh                                   # CM4 10s rollback
#   TARGET_HOST=mcv-r2x TARGET_USER=recomputer ROLE=music ./scripts/deploy_to_robot.sh
#   TARGET_HOST=mcv-j50 TARGET_USER=seeed ROLE=dialogue ENGINE=pipeline ./scripts/deploy_to_robot.sh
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
OVA_SCENARIO="${OVA_SCENARIO:-}"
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
  dialogue) MAIN_SVC="ova-wake"; EXTRA_SVCS="ova-console reachy-demo" ;;
  music)    MAIN_SVC="reachy-music"; EXTRA_SVCS="reachy-demo-watchdog" ;;
  *) echo "invalid ROLE='$ROLE' (expected: dialogue | music)" >&2; exit 2 ;;
esac

DEFAULT_SSH_KEY="$HOME/.ssh/id_ed25519_rebot_codex"
if [ -n "${SSH_KEY:-}" ]; then
  SSH_OPTS="-i $SSH_KEY -o ConnectTimeout=10 -o BatchMode=yes"
elif [ -f "$DEFAULT_SSH_KEY" ]; then
  SSH_OPTS="-i $DEFAULT_SSH_KEY -o ConnectTimeout=10 -o BatchMode=yes"
else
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

if [ "$ROLE" = "dialogue" ] && [ -z "$OVA_SCENARIO" ]; then
  EXISTING_SCENARIO=$($SSH 'sudo grep -E "^OVA_SCENARIO=" /etc/ova.env 2>/dev/null | cut -d= -f2' || true)
  if [ -z "$EXISTING_SCENARIO" ] && [ "$TARGET_HOST" = "reachy-mini.local" ] && [ "$TARGET_USER" = "pollen" ]; then
    echo "提示：未设置 OVA_SCENARIO，将默认使用 generic（不加载 10 楼展厅人设与预录 WAV）；若这是 10 楼展厅机请传 OVA_SCENARIO=showroom-10f" >&2
  fi
fi

echo "=== 0) 体检 ==="
$SSH "sudo grep -E '^(OVA_ROLE|OVA_SCENARIO|DEMO_DAEMON_URL|OVA_CONSOLE_PORT|OVA_INPUT_DEVICE|MUSIC_|WAKE_(ENGINE|THRESHOLD|HITS|VAD_THRESHOLD|INJECT_PORT))=' /etc/ova.env 2>/dev/null || true
  for s in $MAIN_SVC $EXTRA_SVCS; do printf '%s: %s | ' \"\$s\" \"\$(systemctl is-active \"\$s\" 2>/dev/null || true)\"; done; echo"

if [ "$DEPLOY_CODE" = "1" ]; then
  echo "=== 1) 备份 ==="
  $SSH "mkdir -p '$REMOTE/backups' && cd '$REMOTE' && \
    tar czf backups/pre-deploy-\$(date +%Y%m%d-%H%M%S).tar.gz src scripts config docs deploy tests 2>/dev/null || true; \
    [ -f /etc/ova.env ] && sudo cp /etc/ova.env /etc/ova.env.bak-\$(date +%Y%m%d-%H%M%S) || true; echo 备份完成"

  echo "=== 2) 同步代码（保留 models/assets/tools/config.json）==="
  for d in src scripts config docs deploy tests; do
    [ -d "$LOCAL/$d" ] && rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' -e "$RSH" "$LOCAL/$d/" "$ROBOT:$REMOTE/$d/"
  done
  for f in README.md MODEL_NOTICE.md requirements.txt AGENTS.md pyproject.toml; do
    [ -f "$LOCAL/$f" ] && rsync -az -e "$RSH" "$LOCAL/$f" "$ROBOT:$REMOTE/"
  done
  $SSH "sudo find '$REMOTE/src' -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true"
fi

if [ "$ROLE" = "dialogue" ] && [ "$DEPLOY_MODELS" = "1" ]; then
  echo "=== 2.5) 确认模型 ==="
  $SSH "cd '$REMOTE' && if [ ! -f models/silero_vad.onnx ] || [ ! -f models/asr_sense_voice_zh_en_int8/model.int8.onnx ]; then \
    GITHUB_PROXY='$GITHUB_PROXY' sh scripts/download_models.sh sensevoice; else echo '模型已存在，跳过'; fi"
elif [ "$ROLE" = "music" ]; then
  echo "=== 2.5) ROLE=music 全离线，跳过模型下载 ==="
fi

echo "=== 3) 写入配置（/etc/ova.env，幂等）==="
ENV_LINES="OVA_ROLE=$ROLE
DEMO_DAEMON_URL=$DEMO_DAEMON_URL"
if [ "$ROLE" = "dialogue" ]; then
  ENV_LINES="$ENV_LINES
OVA_CONSOLE_PORT=$OVA_CONSOLE_PORT
CONSOLE_PORT=$OVA_CONSOLE_PORT
WAKE_INJECT_PORT=$WAKE_INJECT_PORT
WAKE_ENGINE=$ENGINE
WAKE_THRESHOLD=$WAKE_THRESHOLD
WAKE_HITS=$WAKE_HITS
WAKE_ACK_BEFORE_REPLY=$WAKE_ACK_BEFORE_REPLY
WAKE_VAD_BACKEND=$WAKE_VAD_BACKEND
WAKE_VAD_MODEL_PATH=$WAKE_VAD_MODEL_PATH
WAKE_VAD_THRESHOLD=$WAKE_VAD_THRESHOLD
WAKE_VAD_MIN_SPEECH_S=$WAKE_VAD_MIN_SPEECH_S
WAKE_ASR_MODEL_DIR=$WAKE_ASR_MODEL_DIR"
  [ -n "${ZHIPUAI_API_KEY:-}" ] && ENV_LINES="$ENV_LINES
ZHIPUAI_API_KEY=$ZHIPUAI_API_KEY"
  [ -n "$OVA_OUTPUT_DEVICE" ] && ENV_LINES="$ENV_LINES
OVA_OUTPUT_DEVICE=$OVA_OUTPUT_DEVICE"
  [ -n "$OVA_SCENARIO" ] && ENV_LINES="$ENV_LINES
OVA_SCENARIO=$OVA_SCENARIO"
  [ -n "$OVA_SOLUTIONS_CONFIG" ] && ENV_LINES="$ENV_LINES
OVA_SOLUTIONS_CONFIG=$OVA_SOLUTIONS_CONFIG"
else
  [ -n "$MUSIC_INPUT_MODE" ] && ENV_LINES="$ENV_LINES
MUSIC_INPUT_MODE=$MUSIC_INPUT_MODE"
  [ -n "$MUSIC_INPUT_DEVICE" ] && ENV_LINES="$ENV_LINES
MUSIC_INPUT_DEVICE=$MUSIC_INPUT_DEVICE"
  [ -n "$MUSIC_CONTROL_PORT" ] && ENV_LINES="$ENV_LINES
MUSIC_CONTROL_PORT=$MUSIC_CONTROL_PORT"
fi
[ -n "$OVA_INPUT_DEVICE" ] && ENV_LINES="$ENV_LINES
OVA_INPUT_DEVICE=$OVA_INPUT_DEVICE"

KEYS_RE="$(printf '%s\n' "$ENV_LINES" | cut -d= -f1 | paste -sd'|' -)"
printf '%s\n' "$ENV_LINES" | $SSH "sudo sh -c 'set -eu
  touch /etc/ova.env
  grep -v -E \"^($KEYS_RE)=\" /etc/ova.env > /tmp/.ova_env_new || true
  cat >> /tmp/.ova_env_new
  mv /tmp/.ova_env_new /etc/ova.env
  chmod 600 /etc/ova.env'"

echo "=== 3.5) 服务单元检查 / 安装 ==="
$SSH "sudo sh -c 'set -eu
  unit=/etc/systemd/system/$MAIN_SVC.service
  if [ \"$INSTALL_SERVICES\" = \"1\" ] || [ ! -f \"\$unit\" ]; then
    TARGET_USER=\"$TARGET_USER\" INSTALL_DIR=\"$REMOTE\" DEMO_DAEMON_URL=\"$DEMO_DAEMON_URL\" \
      OVA_CONSOLE_PORT=\"$OVA_CONSOLE_PORT\" WAKE_INJECT_PORT=\"$WAKE_INJECT_PORT\" \
      sh \"$REMOTE/scripts/install_service.sh\" \"$ROLE\" \"$REMOTE\" \"$TARGET_USER\"
  elif [ \"$ROLE\" = \"dialogue\" ] && grep -q -- \"--threshold\" \"\$unit\"; then
    sed -i \"s#^ExecStart=.*#ExecStart=$REMOTE/.venv/bin/python -m ova wake#\" \"\$unit\"
    systemctl daemon-reload
  fi'"

echo "=== 4) 重启并验证 ==="
$SSH "sudo systemctl restart '$MAIN_SVC' && sleep 4 && echo \"$MAIN_SVC: \$(systemctl is-active '$MAIN_SVC')\" && \
  for s in $EXTRA_SVCS; do systemctl is-enabled \"\$s\" >/dev/null 2>&1 && sudo systemctl restart \"\$s\" || true; done && \
  sudo journalctl -u '$MAIN_SVC' --since '-20s' --no-pager | tail -8 || true"

echo "完成：role=$ROLE host=$ROBOT daemon=$DEMO_DAEMON_URL"
[ "$ROLE" = "dialogue" ] && echo "10秒回退：TARGET_HOST=$TARGET_HOST TARGET_USER=$TARGET_USER ENGINE=pipeline $0" || echo "回退备份：$SSH 'ls -lt $REMOTE/backups/pre-deploy-*.tar.gz | head -3'"
