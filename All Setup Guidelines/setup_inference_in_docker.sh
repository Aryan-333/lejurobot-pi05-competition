#!/bin/bash
# =============================================================================
# PI05 INFERENCE ENVIRONMENT SETUP — Run INSIDE Docker container
# =============================================================================
#
# This is the ONE script that sets up EVERYTHING inside the simulation Docker
# container for both simulation (Terminal 1) and PI05 inference (Terminal 2).
#
# Usage (from host):
#   sudo docker exec -it kuavo_pi05_test bash -c \
#       "bash /root/baseline/setup_inference_in_docker.sh"
#
# What this script does (7 phases):
#   Phase 1:  Fix double src/src/ nesting from volume mount (symlinks)
#   Phase 1b: Fix expired GPG keys, install robot-localization + nasm
#   Phase 2:  Install kuavo_humanoid_sdk for system Python 3.8
#   Phase 3:  Install Miniconda + accept TOS
#   Phase 4:  Create 'kdc' Python 3.10 conda environment
#   Phase 5:  Install PyTorch nightly cu128 (Blackwell sm_103 support)
#   Phase 6:  Install lerobot + baseline + transformers + all Python deps
#   Phase 7:  Configure .bashrc for Terminal 2 auto-activation
#
# All phases are IDEMPOTENT — safe to run multiple times.
#
# Estimated time: 10-15 minutes on first run.
# =============================================================================
set -e

echo "============================================"
echo "  PI05 Full Environment Setup"
echo "============================================"

# ─────────────────────────────────────────────
# Phase 1: Fix container paths (symlinks)
# ─────────────────────────────────────────────
# PROBLEM: Host volume mount maps simulation/ -> /root/kuavo_ws/src/.
# The simulation repo has its own src/ subdirectory, creating:
#   /root/kuavo_ws/src/src/data_challenge_simulator/  (actual)
#   /root/kuavo_ws/src/data_challenge_simulator/      (expected by catkin)
# SOLUTION: Symlink every package and the devel/installed directories.
echo ""
echo "=== [Phase 1] Fixing container paths (symlinks) ==="

git config --global --add safe.directory /root/kuavo_ws/src

ln -sf /root/kuavo_ws/src/devel /root/kuavo_ws/devel 2>/dev/null || true
ln -sf /root/kuavo_ws/src/installed /root/kuavo_ws/installed 2>/dev/null || true

if [ -f /root/kuavo_ws/src/devel/.catkin ]; then
    for dir in $(cat /root/kuavo_ws/src/devel/.catkin | tr ";" "\n" | sed "s|/root/kuavo_ws/src/||" | cut -d/ -f1 | sort -u); do
        src="/root/kuavo_ws/src/src/$dir"
        dst="/root/kuavo_ws/src/$dir"
        if [ -d "$src" ] && [ ! -e "$dst" ]; then
            ln -s "$src" "$dst"
            echo "  Symlinked: $dir"
        fi
    done
fi
echo "  Phase 1 complete."

# ─────────────────────────────────────────────
# Phase 1b: Fix apt mirrors, GPG keys, install system packages
# ─────────────────────────────────────────────
# PROBLEM: Docker image has expired GPG keys for ROS, Drake, Chinese mirrors.
# Without robot-localization, ekf_se node dies and kills the entire roslaunch.
echo ""
echo "=== [Phase 1b] Installing apt packages (robot-localization, nasm) ==="

curl -s https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | apt-key add - 2>/dev/null || true
echo "deb http://packages.ros.org/ros/ubuntu focal main" > /etc/apt/sources.list.d/ros-official.list
sed -i "s|mirrors.ustc.edu.cn|archive.ubuntu.com|g" /etc/apt/sources.list 2>/dev/null || true

apt-get update 2>/dev/null || true

apt-get install -y ros-noetic-robot-localization 2>/dev/null || {
    echo "WARNING: Could not install ros-noetic-robot-localization."
    echo "  The EKF node may fail at runtime."
}

apt-get install -y nasm 2>/dev/null || true

echo "  Phase 1b complete."

# ─────────────────────────────────────────────
# Phase 2: Install kuavo_humanoid_sdk for system Python 3.8
# ─────────────────────────────────────────────
# PROBLEM: eval1.py (simulation scoring) imports kuavo_humanoid_sdk.
# This must be in system Python 3.8 (NOT conda Python 3.10).
# The SDK setup.py requires KUAVO_HUMANOID_SDK_VERSION env var.
# install.sh copies ROS message packages (kuavo_msgs, ocs2_msgs) into SDK.
echo ""
echo "=== [Phase 2] Installing kuavo_humanoid_sdk (system Python) ==="

if [ -d "/root/kuavo_ws/src/src/kuavo_humanoid_sdk" ]; then
    cd /root/kuavo_ws/src/src/kuavo_humanoid_sdk
    KUAVO_HUMANOID_SDK_VERSION=1.2.2 pip3 install -e . 2>&1 | tail -3
    bash install.sh 2>&1 | tail -5
    echo "  Phase 2 complete."
else
    echo "  WARNING: kuavo_humanoid_sdk not found. Simulation eval scripts will fail."
fi

# ─────────────────────────────────────────────
# Phase 3: Install Miniconda + accept TOS
# ─────────────────────────────────────────────
# PROBLEM: We need Python 3.10 for PI05 inference (system has 3.8).
# Newer Miniconda (25.x+) requires explicit TOS acceptance.
echo ""
if [ ! -d "/opt/miniconda3" ]; then
    echo "=== [Phase 3] Installing Miniconda ==="
    apt-get install -y curl 2>/dev/null || true
    curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p /opt/miniconda3
    rm /tmp/miniconda.sh
else
    echo "=== [Phase 3] Miniconda already installed, skipping ==="
fi
export PATH="/opt/miniconda3/bin:$PATH"

echo "  Accepting Conda TOS..."
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true
echo "  Phase 3 complete."

# ─────────────────────────────────────────────
# Phase 4: Create Python 3.10 environment 'kdc'
# ─────────────────────────────────────────────
echo ""
if ! conda env list | grep -q "kdc"; then
    echo "=== [Phase 4] Creating Python 3.10 environment 'kdc' ==="
    conda create -n kdc python=3.10 -y
else
    echo "=== [Phase 4] Environment 'kdc' already exists, skipping ==="
fi
source activate kdc
echo "  Phase 4 complete."

# ─────────────────────────────────────────────
# Phase 5: Install PyTorch nightly cu128 (Blackwell sm_103)
# ─────────────────────────────────────────────
# PROBLEM: Stable PyTorch only supports up to sm_90.
# Blackwell GPUs (sm_103) REQUIRE the nightly cu128 build.
# Using stable causes: "CUDA capability sm_103 is not compatible"
echo ""
echo "=== [Phase 5] Installing PyTorch nightly cu128 (Blackwell GPU support) ==="
pip uninstall torch torchvision -y 2>/dev/null || true
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
echo "  Phase 5 complete."

# ─────────────────────────────────────────────
# Phase 6: Install lerobot + baseline + transformers + deps
# ─────────────────────────────────────────────
# PROBLEM: PI05 needs a patched transformers from fix/lerobot_openpi branch.
# Using stock PyPI transformers causes:
#   "ValueError: An incorrect transformer version is used"
echo ""
echo "=== [Phase 6] Installing lerobot, baseline, transformers, and deps ==="
cd /root/baseline
pip install -e ./third_party/lerobot
pip install -e .
pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"

pip install accelerate hydra-core "imageio[ffmpeg]" gymnasium scipy \
    rospkg==1.6.0 rich pympler matplotlib pyyaml omegaconf sympy pyzmq \
    kuavo_humanoid_sdk==1.2.2 opencv-python-headless pycryptodomex gnupg \
    timm kornia tensorboard
echo "  Phase 6 complete."

# ─────────────────────────────────────────────
# Phase 7: Configure .bashrc for auto-activation
# ─────────────────────────────────────────────
# This makes Terminal 2 sessions auto-configure when you docker exec bash.
echo ""
echo "=== [Phase 7] Configuring .bashrc ==="
grep -q 'miniconda3' /root/.bashrc 2>/dev/null || {
    cat >> /root/.bashrc << 'BASHRC_EOF'

# PI05 inference environment
export PATH="/opt/miniconda3/bin:$PATH"
source activate kdc 2>/dev/null
source /opt/ros/noetic/setup.bash 2>/dev/null
source /root/kuavo_ws/src/installed/setup.bash 2>/dev/null
source /root/kuavo_ws/src/devel/setup.bash 2>/dev/null
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$PYTHONPATH"
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
export TOKENIZERS_PARALLELISM=false
BASHRC_EOF
}
echo "  Phase 7 complete."

# ─────────────────────────────────────────────
# Done — print instructions
# ─────────────────────────────────────────────
echo ""
echo "============================================"
echo "  ALL SETUP COMPLETE!"
echo ""
echo "  Terminal 1 (simulation — use /bin/bash --norc --noprofile):"
echo "    /bin/bash --norc --noprofile"
echo "    source /opt/ros/noetic/setup.bash"
echo "    source /root/kuavo_ws/src/installed/setup.bash"
echo "    source /root/kuavo_ws/src/devel/setup.bash"
echo "    export LD_LIBRARY_PATH=\"/opt/drake/lib:\$LD_LIBRARY_PATH\""
echo "    source /root/kuavo_ws/src/installed/hardware_lib_setup.sh"
echo "    export ROBOT_VERSION=45"
echo "    export DISPLAY=:1"
echo "    cd /root/kuavo_ws/src/src/data_challenge_simulator/examples/deploy"
echo "    python3 deploy.py --task_id 1 --time_wait 60"
echo ""
echo "  Terminal 2 (inference — wait ~30s after Terminal 1):"
echo "    eval \"\$(/opt/miniconda3/bin/conda shell.bash hook)\""
echo "    conda activate kdc"
echo "    source /opt/ros/noetic/setup.bash"
echo "    source /root/kuavo_ws/src/installed/setup.bash"
echo "    source /root/kuavo_ws/src/devel/setup.bash"
echo "    export PYTHONPATH=\"/opt/ros/noetic/lib/python3/dist-packages:\$PYTHONPATH\""
echo "    export ROS_MASTER_URI=http://127.0.0.1:11311"
echo "    export ROBOT_VERSION=45"
echo "    export TOKENIZERS_PARALLELISM=false"
echo "    cd /root/baseline"
echo "    python kuavo_deploy/src/scripts/script_auto_test.py \\"
echo "        --task auto_test --config configs/deploy/kuavo_pi05_task1.yaml"
echo "============================================"
