#!/bin/sh
# Install pinned reachy-mini==1.16.0 (Python 3.12 + GStreamer) in an isolated venv
# and register reachy-mini-daemon.service on a wired Linux host (mcv-r2x / mcv-j50).
#
# Usage:
#   sudo DAEMON_SERIALPORT=/dev/reachy-mini sh scripts/install_wired_daemon.sh
#   DRY_RUN=1 TARGET_USER=recomputer DEMO_DAEMON_URL=http://127.0.0.1:8001 sh scripts/install_wired_daemon.sh
set -eu

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE_USER="${TARGET_USER:-${SUDO_USER:-$(id -un)}}"
INSTALL_DIR="${INSTALL_DIR:-/home/$SERVICE_USER/ova}"
DAEMON_VENV="${DAEMON_VENV:-/home/$SERVICE_USER/reachy-daemon-venv}"
REACHY_MINI_VERSION="${REACHY_MINI_VERSION:-1.16.0}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
DAEMON_SERIALPORT="${DAEMON_SERIALPORT:-auto}"
DEMO_DAEMON_URL="${DEMO_DAEMON_URL:-http://127.0.0.1:8000}"
DAEMON_HOST="${DAEMON_HOST:-127.0.0.1}"
DAEMON_PORT="${DAEMON_PORT:-$(printf '%s' "$DEMO_DAEMON_URL" | sed -n 's|.*:\([0-9][0-9]*\).*|\1|p')}"
DAEMON_PORT="${DAEMON_PORT:-8000}"
DAEMON_EXTRA_ARGS="${DAEMON_EXTRA_ARGS:---headless --no-nfc --dataset-update-interval 0}"
INSTALL_APT="${INSTALL_APT:-1}"
PRELOAD_EMOTIONS="${PRELOAD_EMOTIONS:-1}"
DRY_RUN="${DRY_RUN:-0}"

APT_PKGS="gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gir1.2-gstreamer-1.0 libgirepository1.0-dev libcairo2-dev pkg-config python3-gi"

run() {
    if [ "$DRY_RUN" = "1" ]; then
        printf '[dry-run] %s\n' "$*"
    else
        "$@"
    fi
}

echo "Wired Reachy Mini daemon setup: user=$SERVICE_USER venv=$DAEMON_VENV version=reachy-mini==$REACHY_MINI_VERSION port=$DAEMON_PORT serial=$DAEMON_SERIALPORT"

if [ "$INSTALL_APT" = "1" ]; then
    run apt-get update
    # shellcheck disable=SC2086
    run apt-get install -y $APT_PKGS
fi

if command -v uv >/dev/null 2>&1; then
    run uv venv --python "$PYTHON_VERSION" "$DAEMON_VENV"
    run uv pip install --python "$DAEMON_VENV/bin/python" "reachy-mini==$REACHY_MINI_VERSION"
else
    PY_BIN="python$PYTHON_VERSION"
    if [ "$DRY_RUN" != "1" ] && ! command -v "$PY_BIN" >/dev/null 2>&1; then
        echo "error: install uv or $PY_BIN before running this script" >&2
        exit 1
    fi
    run "$PY_BIN" -m venv "$DAEMON_VENV"
    run "$DAEMON_VENV/bin/pip" install --upgrade pip
    run "$DAEMON_VENV/bin/pip" install "reachy-mini==$REACHY_MINI_VERSION"
fi

if [ "$DRY_RUN" != "1" ]; then
    chown -R "$SERVICE_USER:$SERVICE_USER" "$DAEMON_VENV" 2>/dev/null || true
    "$DAEMON_VENV/bin/reachy-mini-daemon" --help >/dev/null
fi

if [ "$PRELOAD_EMOTIONS" = "1" ]; then
    run env HOME="/home/$SERVICE_USER" "$DAEMON_VENV/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('pollen-robotics/reachy-mini-emotions-library', repo_type='dataset')"
    if [ "$DRY_RUN" != "1" ]; then
        chown -R "$SERVICE_USER:$SERVICE_USER" "/home/$SERVICE_USER/.cache/huggingface" 2>/dev/null || true
    fi
fi

DAEMON_BIN="$DAEMON_VENV/bin/reachy-mini-daemon" \
DAEMON_SERIALPORT="$DAEMON_SERIALPORT" \
DAEMON_HOST="$DAEMON_HOST" \
DAEMON_PORT="$DAEMON_PORT" \
DAEMON_EXTRA_ARGS="$DAEMON_EXTRA_ARGS" \
DEMO_DAEMON_URL="$DEMO_DAEMON_URL" \
DRY_RUN="$DRY_RUN" \
sh "$REPO_ROOT/scripts/install_service.sh" daemon "$INSTALL_DIR" "$SERVICE_USER"
