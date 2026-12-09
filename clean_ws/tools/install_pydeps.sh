#!/usr/bin/env bash
# Python packages the drive node needs beyond ROS, installed INSIDE clean_ws (pydeps/): nothing outside this folder
# changes, run_clean.sh adds pydeps/ to PYTHONPATH (after the system packages). pydeps/ is built for one machine type:
# do not copy it between PC and Jetson, run this script on each (README: rsync --exclude pydeps).
#
#   tools/install_pydeps.sh                  ONNX Runtime, CPU build: runs the driving model
#   tools/install_pydeps.sh --with-depthai   also depthai 2.x (the OAK camera) - only where `python3 -c "import depthai"`
#                                            fails: the legacy stack uses the ROS camera driver, which does not bring it
#   tools/install_pydeps.sh --version <v>    another ONNX Runtime version, e.g. 1.19.2 where Python is 3.8
#   tools/install_pydeps.sh --wheel <file>   an ONNX Runtime wheel you downloaded, e.g. NVIDIA's onnxruntime-gpu for
#                                            the Jetson (CUDA / TensorRT providers; must match the JetPack version)
#   tools/install_pydeps.sh --receiver       (PC only) the Socket.IO packages of clean_sim/receiver, into
#                                            pydeps_receiver/: only the receiver process gets that folder on its path
#   tools/install_pydeps.sh --plan           only say what would be installed, and from where
#   tools/install_pydeps.sh --check          what is installed, and which providers it offers
#
# No internet needed where wheels/ has the file for this machine (kept there for the Jetson: aarch64, Python 3.10);
# otherwise PyPI. --no-deps on purpose: the system numpy (the one ROS and OpenCV were built for) stays the only numpy.
set -uo pipefail
CLEAN_WS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
TARGET=$CLEAN_WS/pydeps
WHEELS=$CLEAN_WS/wheels
VERSION=1.23.2          # the version the models in models/ were checked with (tools/model_export)
ARCH=$(uname -m)
PY=cp$(/usr/bin/python3 -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')
RECEIVER_TARGET=$CLEAN_WS/pydeps_receiver
# the protocol versions of the Unity project's SocketIOComponent
RECEIVER_PACKAGES=(python-socketio==4.6.1 python-engineio==3.14.2 aiohttp==3.14.5)
usage() { sed -n '2,19p' "$0"; exit 1; }
receiver() {
  echo "[pydeps] the receiver's packages into $RECEIVER_TARGET (from PyPI): ${RECEIVER_PACKAGES[*]}"
  rm -rf "$RECEIVER_TARGET" && mkdir -p "$RECEIVER_TARGET"
  /usr/bin/python3 -m pip install --quiet --target "$RECEIVER_TARGET" "${RECEIVER_PACKAGES[@]}" || { echo "[pydeps] pip failed"; exit 1; }
  PYTHONPATH=$RECEIVER_TARGET /usr/bin/python3 -c 'import aiohttp, engineio, socketio; print("[pydeps] receiver: socketio", socketio.__version__, "engineio", engineio.__version__, "aiohttp", aiohttp.__version__)'
}

check() {
  PYTHONPATH=$TARGET /usr/bin/python3 - <<'PY'
import sys
try:
    import numpy, onnxruntime as ort
except Exception as error:  # noqa: BLE001
    sys.exit(f'[pydeps] onnxruntime is not usable: {type(error).__name__}: {error}')
print(f'[pydeps] onnxruntime {ort.__version__} ({ort.__file__}), numpy {numpy.__version__}')
print(f'[pydeps] providers: {", ".join(ort.get_available_providers())}')
try:
    import depthai
    print(f'[pydeps] depthai {depthai.__version__} ({depthai.__file__})')
except Exception as error:  # noqa: BLE001
    print(f'[pydeps] depthai: not importable ({type(error).__name__}) - needed on the car only: --with-depthai')
PY
}
local_wheel() { ls "$WHEELS"/"$1"-*-"$PY"-*"$ARCH"*.whl 2>/dev/null | sort -V | tail -1; }

runtime="" depthai="" plan=0
while [ $# -gt 0 ]; do
  case $1 in
    --check) check; exit $? ;;
    --receiver) receiver; exit $? ;;
    --plan) plan=1 ;;
    --with-depthai) depthai=wanted ;;
    --wheel) [ -n "${2:-}" ] || usage; runtime=$2; shift ;;
    --version) [ -n "${2:-}" ] || usage; runtime="onnxruntime==$2"; shift ;;
    *) usage ;;
  esac
  shift
done
if [ -z "$runtime" ]; then
  runtime=$(local_wheel onnxruntime)
  [ -n "$runtime" ] || runtime="onnxruntime==$VERSION"
fi
if [ -n "$depthai" ]; then
  if /usr/bin/python3 -c 'import depthai' 2>/dev/null; then
    echo "[pydeps] the system already has depthai $(/usr/bin/python3 -c 'import depthai; print(depthai.__version__)'): not installing another"
    depthai=""
  else
    depthai=$(local_wheel depthai)
    [ -n "$depthai" ] || depthai="depthai<3"
  fi
fi
echo "[pydeps] this machine: $ARCH, Python $PY. To install into $TARGET:"
for what in "$runtime" $depthai; do
  case $what in */*) echo "[pydeps]   $what   (local file, no internet needed)" ;; *) echo "[pydeps]   $what   (from PyPI)" ;; esac
done
[ $plan = 1 ] && exit 0
/usr/bin/python3 -m pip --version > /dev/null 2>&1 || { echo "[pydeps] pip is missing: sudo apt install python3-pip"; exit 1; }
rm -rf "$TARGET"
mkdir -p "$TARGET"
/usr/bin/python3 -m pip install --quiet --no-deps --target "$TARGET" "$runtime" $depthai || { echo "[pydeps] pip failed"; exit 1; }
check
