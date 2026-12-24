#!/usr/bin/env bash
# LNQ Trainer on a Jetstream2 GPU instance: deploy the server code, run it, watch it, tunnel to it.
#
# Instance lifecycle (create / unshelve / shelve) stays with SlicerLNQ-Chronicler/bin/trainer.sh;
# this script only needs an instance that is ACTIVE, has the NVIDIA driver, and mounts the
# LNQ-data share. It reads the same trainer.conf (OS_CLOUD, SSH_KEY, SSH_USER, JUMP_HOST).
#
#   ops/js2-live.sh deploy <instance>                 copy server/ and build its venv
#   ops/js2-live.sh ssh    <instance> [command...]    shell, or run one command
#   ops/js2-live.sh run    <instance> <unit> <lnq-trainer-server arguments...>
#   ops/js2-live.sh state  <instance> <unit>          systemd state, GPU, last log lines
#   ops/js2-live.sh logs   <instance> <unit>          follow the unit's log
#   ops/js2-live.sh stop   <instance> <unit>
#   ops/js2-live.sh tunnel <instance> [port]          localhost:<port> -> the instance
#   ops/js2-live.sh fetch  <instance> <remote dir> <local dir>
#
# Native Python and systemd, no containers. Public data only: protected studies never go here.
#
# By default deploy builds its own venv. On an instance that already has PyTorch and nnU-Net
# (and little disk to spare), point at that interpreter instead and nothing in it is touched:
#   LNQ_TRAINER_REMOTE_PYTHON=/opt/lnq/nnenv/bin/python ops/js2-live.sh deploy lnq-inferencer
# The few extra packages then go to <remote dir>/site, used through PYTHONPATH.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(dirname "$HERE")"
CONF="${LNQ_TRAINER_CONF:-$HOME/slicer/latest/SlicerLNQ-Chronicler/trainer.conf}"
[ -f "$CONF" ] || { echo "trainer.conf not found at $CONF (set LNQ_TRAINER_CONF)" >&2; exit 1; }
set -a; . "$CONF"; set +a
REMOTE_DIR="${LNQ_TRAINER_REMOTE_DIR:-lnq-trainer}"      # under the remote home
REMOTE_PYTHON="${LNQ_TRAINER_REMOTE_PYTHON:-}"
# Optional: a folder on the remote holding nnInteractive (site/ = the package, pip-installed
# with --no-deps --target; models/ = its checkpoints). Kept outside any shared environment.
REMOTE_NNI="${LNQ_TRAINER_REMOTE_NNI:-}"
SSH_USER="${SSH_USER:-ubuntu}"

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

# Public address if the instance has one, else its project-internal address via the jump host.
# An ssh config file carries the key for both hops (a bare -J would not pass -i to the jump).
resolve() {
  local name="$1" addrs host
  addrs=$(openstack --os-cloud "$OS_CLOUD" server show "$name" -f value -c addresses \
            | grep -oE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' || true)
  [ -n "$addrs" ] || { echo "no address for $name (is it ACTIVE?)" >&2; exit 1; }
  host=$(echo "$addrs" | grep -E '^149\.165\.' | head -1 || true)
  SSH_CONFIG=$(mktemp -t lnq-trainer-ssh.XXXXXX)
  trap 'rm -f "$SSH_CONFIG"' EXIT
  {
    echo "Host *"
    echo "  IdentityFile $SSH_KEY"
    echo "  IdentitiesOnly yes"
    echo "  StrictHostKeyChecking accept-new"
    echo "  ServerAliveInterval 30"
    if [ -z "$host" ]; then
      host=$(echo "$addrs" | grep -vE '^149\.165\.' | head -1)
      [ -n "${JUMP_HOST:-}" ] || { echo "$name has no public address and JUMP_HOST is unset" >&2; exit 1; }
      echo "Host lnq-jump"
      echo "  HostName $JUMP_HOST"
      echo "  User ${JUMP_USER:-ubuntu}"
      echo "Host lnq-target"
      echo "  ProxyJump lnq-jump"
    else
      echo "Host lnq-target"
    fi
    echo "  HostName $host"
    echo "  User $SSH_USER"
  } > "$SSH_CONFIG"
}

remote() { ssh -F "$SSH_CONFIG" lnq-target "$@"; }

cmd="${1:-}"; [ -n "$cmd" ] || usage; shift
name="${1:-}"; [ -n "$name" ] || usage; shift
resolve "$name"

case "$cmd" in
  ssh)
    remote "$@" ;;

  deploy)
    remote "mkdir -p $REMOTE_DIR/server"
    rsync -az --delete --exclude .venv --exclude __pycache__ --exclude '*.egg-info' \
          --exclude .pytest_cache -e "ssh -F $SSH_CONFIG" \
          "$SERVER_DIR/" "lnq-target:$REMOTE_DIR/server/"
    remote "REMOTE_DIR=$REMOTE_DIR REMOTE_PYTHON=$REMOTE_PYTHON REMOTE_NNI=$REMOTE_NNI bash -s" <<'EOF'
set -euo pipefail
cd "$HOME/$REMOTE_DIR"
# Ubuntu's nightly unattended upgrade restarts every service whose libraries changed. A run
# started here is not a service to restart: a benchmark lost three hours that way, restarted
# four times in three minutes. (The box's older lnq-trainer-* units are left as they were.)
if [ -d /etc/needrestart/conf.d ]; then
  echo '$nrconf{override_rc}{qr(^lnq-(?!trainer-))} = 0;' \
    | sudo tee /etc/needrestart/conf.d/lnq-live.conf >/dev/null
fi
if [ -z "$REMOTE_PYTHON" ] && [ -x python ]; then
  # A box set up with LNQ_TRAINER_REMOTE_PYTHON stays that way when the variable is forgotten:
  # building a venv instead once filled a nearly full root disk half way through torch.
  was=$(sed -n 's/^exec "\([^"]*\)".*/\1/p' python)
  case "$was" in ""|"$PWD/venv/"*) ;; *) REMOTE_PYTHON="$was"; echo "reusing $was" ;; esac
fi
if [ -n "$REMOTE_PYTHON" ]; then
  # Reuse an existing interpreter; add only what it lacks, in our own folder.
  "$REMOTE_PYTHON" -m pip install --quiet --target site --upgrade fastapi uvicorn httpx pytest
  printf '#!/bin/sh\nexport PYTHONPATH="%s/site:%s/server"\nexec "%s" "$@"\n' \
         "$PWD" "$PWD" "$REMOTE_PYTHON" > python
else
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  [ -d venv ] || uv venv --python 3.11 venv
  # The CUDA build of torch first, so nnunetv2 does not pull a different one.
  uv pip install --python venv/bin/python --quiet torch --index-url https://download.pytorch.org/whl/cu126
  uv pip install --python venv/bin/python --quiet "nnunetv2>=2.6" -e "server[dev]"
  printf '#!/bin/sh\nexec "%s/venv/bin/python" "$@"\n' "$PWD" > python
fi
if [ -n "$REMOTE_NNI" ] && [ -d "$REMOTE_NNI/site" ]; then
  # the prompt tool for start-up cases (lnq_trainer_server/prompt.py)
  # inserted just before the exec line, so it adds to whatever the wrapper already exports
  sed -i "/^exec /i export PYTHONPATH=\"$REMOTE_NNI/site\${PYTHONPATH:+:\$PYTHONPATH}\"\nexport NNINTERACTIVE_MODEL_DIR=\"$REMOTE_NNI/models\"\nexport HF_HOME=\"$REMOTE_NNI/hf\"" python
fi
chmod +x python
./python -c 'import torch, lnq_trainer_server as l; print("lnq-trainer-server", l.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")'
EOF
    ;;

  run)
    unit="${1:?unit name}"; shift
    # A transient systemd unit: survives the ssh session, logs to the journal, one per name.
    remote "sudo systemctl reset-failed 'lnq-$unit' 2>/dev/null || true; \
      sudo systemd-run --unit='lnq-$unit' --uid=\$(id -u) --gid=\$(id -g) \
        --working-directory=\$HOME/$REMOTE_DIR --setenv=HOME=\$HOME \
        --setenv=PYTHONUNBUFFERED=1 --property=Restart=no \
        \$HOME/$REMOTE_DIR/python -m lnq_trainer_server $(printf '%q ' "$@")" ;;

  state)
    unit="${1:?unit name}"
    remote "systemctl show 'lnq-$unit' -p ActiveState -p SubState -p ExecMainStatus \
              -p ActiveEnterTimestamp --no-pager; \
            nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total \
              --format=csv,noheader; \
            sudo journalctl -u 'lnq-$unit' --no-pager -n 25 -o cat" ;;

  logs)
    unit="${1:?unit name}"
    remote "sudo journalctl -u 'lnq-$unit' --no-pager -n 200 -f -o cat" ;;

  stop)
    unit="${1:?unit name}"
    remote "sudo systemctl stop 'lnq-$unit'" ;;

  tunnel)
    port="${1:-18765}"
    echo "localhost:$port -> $name:$port  (ctrl-c to close)"
    ssh -F "$SSH_CONFIG" -N -L "$port:127.0.0.1:$port" lnq-target ;;

  fetch)
    src="${1:?remote dir}"; dst="${2:?local dir}"
    mkdir -p "$dst"
    rsync -az -e "ssh -F $SSH_CONFIG" "lnq-target:$src/" "$dst/" ;;

  *) usage ;;
esac
