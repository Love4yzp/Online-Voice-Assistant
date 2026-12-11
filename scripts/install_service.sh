#!/bin/sh
# Install one systemd unit or a role bundle from ./deploy onto this Linux host.
#
# Usage:
#   sudo scripts/install_service.sh wake|console|reachy-demo|reachy-music|watchdog [INSTALL_DIR] [USER]
#   sudo scripts/install_service.sh dialogue|music [INSTALL_DIR] [USER]
#   sudo ROLE=music TARGET_USER=recomputer DEMO_DAEMON_URL=http://127.0.0.1:8001 scripts/install_service.sh
#
# Optional environment variables:
#   ROLE                dialogue | music (used when positional arg is omitted)
#   INSTALL_DIR         repo root on target host (default: parent of scripts/)
#   TARGET_USER         service user (default: arg3 -> SUDO_USER -> current user)
#   DEMO_DAEMON_URL     Reachy daemon URL (default: http://127.0.0.1:8000)
#   OVA_CONSOLE_PORT    debug console port (default: 8080)
#   WAKE_INJECT_PORT    external inject HTTP port (default: 8090)
#   OVA_LOG_DIR         log directory for reachy-demo/reachy-music/watchdog (default: $INSTALL_DIR/logs)
#   PYTHON_BIN          python binary for reachy-demo/reachy-music/watchdog
#   SYSTEMD_DIR         target unit directory (default: /etc/systemd/system)
#   DRY_RUN=1           render unit files to SYSTEMD_DIR without calling systemctl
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

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$INSTALL_DIR/.venv/bin/python" ]; then
        PYTHON_BIN="$INSTALL_DIR/.venv/bin/python"
    else
        PYTHON_BIN="/usr/bin/python3"
    fi
fi

install_one() {
    svc="$1"
    wd_target="${2:-${WATCHDOG_TARGET_SERVICE:-reachy-demo}}"
    wd_log="${3:-${WATCHDOG_DEMO_LOG:-$OVA_LOG_DIR/demo.log}}"

    case "$svc" in
        wake)
            NAME="ova-wake"
            TEMPLATE="$REPO_ROOT/deploy/ova-wake.service"
            ;;
        console)
            NAME="ova-console"
            TEMPLATE="$REPO_ROOT/deploy/ova-console.service"
            ;;
        reachy-demo)
            NAME="reachy-demo"
            TEMPLATE="$REPO_ROOT/deploy/reachy-demo/reachy-demo.service"
            ;;
        reachy-music)
            NAME="reachy-music"
            TEMPLATE="$REPO_ROOT/deploy/reachy-music/reachy-music.service"
            ;;
        watchdog)
            NAME="reachy-demo-watchdog"
            TEMPLATE="$REPO_ROOT/deploy/reachy-demo/reachy-demo-watchdog.service"
            ;;
        *)
            echo "usage: $0 wake|console|reachy-demo|reachy-music|watchdog|dialogue|music [INSTALL_DIR] [USER]" >&2
            exit 2
            ;;
    esac

    if [ ! -f "$TEMPLATE" ]; then
        echo "missing service template: $TEMPLATE" >&2
        exit 1
    fi

    mkdir -p "$SYSTEMD_DIR"
    if [ "$DRY_RUN" != "1" ]; then
        mkdir -p "$OVA_LOG_DIR"
        chown "$SERVICE_USER:$SERVICE_USER" "$OVA_LOG_DIR" 2>/dev/null || true
    fi

    UNIT="$SYSTEMD_DIR/$NAME.service"
    sed \
        -e "s|__INSTALL_DIR__|$INSTALL_DIR|g" \
        -e "s|__SERVICE_USER__|$SERVICE_USER|g" \
        -e "s|__PYTHON_BIN__|$PYTHON_BIN|g" \
        -e "s|__LOG_DIR__|$OVA_LOG_DIR|g" \
        -e "s|__DEMO_DAEMON_URL__|$DEMO_DAEMON_URL|g" \
        -e "s|__OVA_CONSOLE_PORT__|$OVA_CONSOLE_PORT|g" \
        -e "s|__WAKE_INJECT_PORT__|$WAKE_INJECT_PORT|g" \
        -e "s|__WATCHDOG_TARGET_SERVICE__|$wd_target|g" \
        -e "s|__WATCHDOG_DEMO_LOG__|$wd_log|g" \
        "$TEMPLATE" > "$UNIT"

    echo "rendered $UNIT (user=$SERVICE_USER dir=$INSTALL_DIR daemon=$DEMO_DAEMON_URL)"

    if [ "$DRY_RUN" != "1" ]; then
        systemctl daemon-reload
        systemctl enable --now "$NAME"
        systemctl status "$NAME" --no-pager | head -8 || true
    fi
}

case "$WHAT" in
    dialogue)
        install_one wake reachy-demo "$OVA_LOG_DIR/demo.log"
        install_one console reachy-demo "$OVA_LOG_DIR/demo.log"
        install_one reachy-demo reachy-demo "$OVA_LOG_DIR/demo.log"
        install_one watchdog reachy-demo "$OVA_LOG_DIR/demo.log"
        ;;
    music)
        install_one reachy-music reachy-music "$OVA_LOG_DIR/music.log"
        install_one watchdog reachy-music "$OVA_LOG_DIR/music.log"
        ;;
    wake|console|reachy-demo|reachy-music|watchdog)
        install_one "$WHAT"
        ;;
    *)
        echo "usage: $0 wake|console|reachy-demo|reachy-music|watchdog|dialogue|music [INSTALL_DIR] [USER]" >&2
        exit 2
        ;;
esac
