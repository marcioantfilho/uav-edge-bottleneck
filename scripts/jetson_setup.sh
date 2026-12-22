#!/usr/bin/env bash
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OWNER=${SUDO_USER:-root}
STAMP=$(date +%Y%m%dT%H%M%S)
ENV_OUT="$REPO/results/env/jetson_env_$STAMP.txt"
mkdir -p "$(dirname "$ENV_OUT")" /var/log/sarbench

echo "== 1. environment"
{
  echo "date: $(date -Is)"
  echo "l4t: $(head -1 /etc/nv_tegra_release 2>/dev/null)"
  echo "jetpack: $(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null || echo unknown)"
  echo "kernel: $(uname -r)"
  echo "model: $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
  echo "cuda: $(/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1)"
  dpkg-query -W -f='${Package} ${Version}\n' 'tensorrt*' 'libnvinfer*' 'python3-libnvinfer*' 2>/dev/null | sort -u
  echo "power modes:"; grep -E "POWER_MODEL" /etc/nvpmodel.conf 2>/dev/null || true
  echo "current: $(nvpmodel -q 2>/dev/null | tr '\n' ' ')"
  echo "storage: $(findmnt -n -o SOURCE /)"
  free -m
} | tee "$ENV_OUT"

echo "== 2. packages"
DEBIAN_FRONTEND=noninteractive apt-get install -y iperf3 python3-venv python3-pip git >/dev/null
echo "ok"

echo "== 3. venv"
CUDA_MAJOR=$(/usr/local/cuda/bin/nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
[[ -n "$CUDA_MAJOR" ]] || { echo "STOP: nvcc not found; is the CUDA toolkit of JetPack installed?" >&2; exit 1; }
sudo -u "$OWNER" python3 -m venv --system-site-packages "$REPO/.venv"
sudo -u "$OWNER" "$REPO/.venv/bin/pip" install -q --upgrade pip
sudo -u "$OWNER" "$REPO/.venv/bin/pip" install -q -r "$REPO/requirements/jetson.txt" "cuda-python==${CUDA_MAJOR}.*"
"$REPO/.venv/bin/python" - <<'EOF' | tee -a "$ENV_OUT"
import importlib
for module_name in ("tensorrt", "numpy", "cv2", "yaml", "onnx", "cuda"):
    try:
        module = importlib.import_module(module_name)
        print(f"py {module_name}: {getattr(module, '__version__', 'ok')}")
    except Exception as error:
        print(f"py {module_name}: MISSING ({error})")
EOF

echo "== 4. tools"
for tool in trtexec tegrastats nvpmodel jetson_clocks iperf3 tc; do
  tool_path=$(command -v "$tool" || true)
  if [[ -z "$tool_path" && $tool == trtexec && -x /usr/src/tensorrt/bin/trtexec ]]; then
    tool_path=/usr/src/tensorrt/bin/trtexec
  fi
  echo "$tool: ${tool_path:-MISSING}" | tee -a "$ENV_OUT"
done
bash "$REPO/scripts/link_shaper.sh" check | tee -a "$ENV_OUT" || echo "STOP for E2-J: ingress rate shaping unavailable (README, section 9.1)"

echo "== 5. power mode"
if grep -q "NAME=MAXN_SUPER" /etc/nvpmodel.conf 2>/dev/null; then
  MAXN_SUPER_ID=$(sed -n 's/.*POWER_MODEL ID=\([0-9]*\) NAME=MAXN_SUPER.*/\1/p' /etc/nvpmodel.conf | head -1)
  nvpmodel -m "$MAXN_SUPER_ID" || true
else
  echo "MAXN_SUPER not listed: check the Super configuration of this JetPack (README, section 8)"
fi
jetson_clocks --fan || true   # fan at full speed: the default quiet profile keeps the idle board above 50 C
nvpmodel -q | tee -a "$ENV_OUT"
chown -R "$OWNER": "$REPO/results" "$REPO/.venv"

cat <<EOF

Done. Environment: $ENV_OUT
Optional (only if the matching wheels exist for this JetPack; see README, section 8.2):
  torch + torchvision  (GPU JPEG decode ablation)
  onnxruntime-gpu      (Faster R-CNN on the board)
Undo: rm -rf $REPO/.venv ; the power mode returns with 'sudo nvpmodel -m <id>' (see the env file).
EOF
