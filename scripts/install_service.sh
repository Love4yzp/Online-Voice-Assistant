#!/bin/sh
# Install one systemd unit or role bundle (dialogue | music | daemon) from ./deploy.
# Usage: sudo scripts/install_service.sh wake|console|reachy-demo|reachy-music|watchdog|daemon|dialogue|music [DIR] [USER]
set -eu

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WHAT="${1:-${ROLE:-wake}}"
INSTALL_DIR="${2:-${INSTALL_DIR:-$REPO_ROOT}}"
SERVICE_USER="${3:-${TARGET_USER:-${SUDO_USER:-$(id -un)}}}"
DEMO_DAEMON_URL="${DEMO_DAEMON_URL:-http://127.0.0.1:8000}"
OVA_CONSOLE_PORT="${OVA_CONSOLE_PORT:-8080}"
WAKE_INJECT_PORT="${WAKE_INJECT_PORT:-8090}"
OVA_LOG_DIR="${OVA_LOG_DIR:-$INSTALL_DIR/logs}"
SYSTEMD_DIR="${SYSTEMD_DIR:-/etc/systemd/system}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-$([ -x "$INSTALL_DIR/.venv/bin/python" ] && echo "$INSTALL_DIR/.venv/bin/python" || echo /usr/bin/python3)}"
DAEMON_BIN="${DAEMON_BIN:-/home/$SERVICE_USER/reachy-daemon-venv/bin/reachy-mini-daemon}"
DAEMON_SERIALPORT="${DAEMON_SERIALPORT:-auto}"
DAEMON_HOST="${DAEMON_HOST:-127.0.0.1}"
DAEMON_PORT="${DAEMON_PORT:-$(printf '%s' "$DEMO_DAEMON_URL" | sed -n 's|.*:\([0-9][0-9]*\).*|\1|p')}"
DAEMON_PORT="${DAEMON_PORT:-8000}"
DAEMON_EXTRA_ARGS="${DAEMON_EXTRA_ARGS:---headless --no-nfc --dataset-update-interval 0}"

install_one() {
    svc="$1"
    wd_target="${2:-${WATCHDOG_TARGET_SERVICE:-reachy-demo}}"
    wd_log="${3:-${WATCHDOG_DEMO_LOG:-$OVA_LOG_DIR/demo.log}}"
    case "$svc" in
        wake)         NAME=ova-wake;             TPL="$REPO_ROOT/deploy/ova-wake.service" ;;
        console)      NAME=ova-console;          TPL="$REPO_ROOT/deploy/ova-console.service" ;;
        reachy-demo)  NAME=reachy-demo;          TPL="$REPO_ROOT/deploy/reachy-demo/reachy-demo.service" ;;
        reachy-music) NAME=reachy-music;         TPL="$REPO_ROOT/deploy/reachy-music/reachy-music.service" ;;
        watchdog)     NAME=reachy-demo-watchdog; TPL="$REPO_ROOT/deploy/reachy-demo/reachy-demo-watchdog.service" ;;
        daemon)       NAME=reachy-mini-daemon;   TPL="$REPO_ROOT/deploy/reachy-mini-daemon.service" ;;
        *) echo "usage: $0 wake|console|reachy-demo|reachy-music|watchdog|daemon|dialogue|music [DIR] [USER]" >&2; exit 2 ;;
    esac
    [ -f "$TPL" ] || { echo "missing template: $TPL" >&2; exit 1; }
    mkdir -p "$SYSTEMD_DIR"
    [ "$DRY_RUN" = "1" ] || { mkdir -p "$OVA_LOG_DIR"; chown "$SERVICE_USER:$SERVICE_USER" "$OVA_LOG_DIR" 2>/dev/null || true; }

    UNIT="$SYSTEMD_DIR/$NAME.service"
    sed -e "s|__INSTALL_DIR__|$INSTALL_DIR|g" -e "s|__SERVICE_USER__|$SERVICE_USER|g" \
        -e "s|__PYTHON_BIN__|$PYTHON_BIN|g" -e "s|__LOG_DIR__|$OVA_LOG_DIR|g" \
        -e "s|__DEMO_DAEMON_URL__|$DEMO_DAEMON_URL|g" -e "s|__OVA_CONSOLE_PORT__|$OVA_CONSOLE_PORT|g" \
        -e "s|__WAKE_INJECT_PORT__|$WAKE_INJECT_PORT|g" \
        -e "s|__DAEMON_BIN__|$DAEMON_BIN|g" -e "s|__DAEMON_SERIALPORT__|$DAEMON_SERIALPORT|g" \
        -e "s|__DAEMON_HOST__|$DAEMON_HOST|g" -e "s|__DAEMON_PORT__|$DAEMON_PORT|g" \
        -e "s|__DAEMON_EXTRA_ARGS__|$DAEMON_EXTRA_ARGS|g" \
        -e "s|__WATCHDOG_TARGET_SERVICE__|$wd_target|g" -e "s|__WATCHDOG_DEMO_LOG__|$wd_log|g" \
        "$TPL" > "$UNIT"
    echo "rendered $UNIT (user=$SERVICE_USER dir=$INSTALL_DIR daemon=$DEMO_DAEMON_URL)"

    if [ "$DRY_RUN" != "1" ]; then
        systemctl daemon-reload
        systemctl enable --now "$NAME"
        systemctl status "$NAME" --no-pager | head -8 || true
    fi
}

case "$WHAT" in
    dialogue)
        for s in wake console reachy-demo watchdog; do install_one "$s" reachy-demo "$OVA_LOG_DIR/demo.log"; done ;;
    music)
        for s in reachy-music watchdog; do install_one "$s" reachy-music "$OVA_LOG_DIR/music.log"; done ;;
    wake|console|reachy-demo|reachy-music|watchdog|daemon)
        install_one "$WHAT" ;;
    *) echo "usage: $0 wake|console|reachy-demo|reachy-music|watchdog|daemon|dialogue|music [DIR] [USER]" >&2; exit 2 ;;
esac
