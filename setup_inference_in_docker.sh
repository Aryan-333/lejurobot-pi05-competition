#!/bin/bash
# ONE-TIME SETUP: Run this INSIDE the simulation Docker container
# to install all PI05 inference dependencies.
# Usage: bash /root/baseline/setup_inference_in_docker.sh
set -e

echo "============================================"
echo "  PI05 Inference Environment Setup"
echo "============================================"

# --- 1. Install Miniconda ---
if [ ! -d "/opt/miniconda3" ]; then
    echo "=== [1/6] Installing Miniconda ==="
    apt-get update && apt-get install -y curl
    curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p /opt/miniconda3
    rm /tmp/miniconda.sh
else
    echo "=== [1/6] Miniconda already installed, skipping ==="
fi
export PATH="/opt/miniconda3/bin:$PATH"

# --- 2. Create Python 3.10 environment ---
if ! conda env list | grep -q "kdc"; then
    echo "=== [2/6] Creating Python 3.10 environment 'kdc' ==="
    conda create -n kdc python=3.10 -y
else
    echo "=== [2/6] Environment 'kdc' already exists, skipping ==="
fi
source activate kdc

# --- 3. Install PyTorch ---
echo "=== [3/6] Installing PyTorch (cu124) ==="
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# --- 4. Install lerobot + baseline + transformers ---
echo "=== [4/6] Installing lerobot, baseline, and transformers ==="
cd /root/baseline
pip install -e ./third_party/lerobot
pip install -e .
pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"

# --- 5. Install remaining Python deps ---
echo "=== [5/6] Installing remaining dependencies ==="
pip install accelerate hydra-core "imageio[ffmpeg]" gymnasium scipy \
    rospkg==1.6.0 rich pympler matplotlib pyyaml omegaconf sympy pyzmq \
    kuavo_humanoid_sdk==1.2.2 opencv-python-headless pycryptodomex gnupg \
    timm kornia tensorboard

# --- 6. Configure ROS Python path + bashrc ---
echo "=== [6/6] Configuring environment ==="
grep -q 'miniconda3' /root/.bashrc 2>/dev/null || {
    cat >> /root/.bashrc << 'BASHRC_EOF'

# PI05 inference environment
export PATH="/opt/miniconda3/bin:$PATH"
source activate kdc 2>/dev/null
source /opt/ros/noetic/setup.bash 2>/dev/null
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$PYTHONPATH"
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
BASHRC_EOF
}

echo ""
echo "============================================"
echo "  Setup complete!"
echo "  Open a NEW shell (docker exec) and the"
echo "  environment will auto-activate."
echo "============================================"
