#!/bin/bash
# =============================================================================
# HOST-SIDE SETUP SCRIPT
# Run this on the host machine (NOT inside Docker) to create and configure
# the simulation container for PI05 evaluation.
#
# Prerequisites:
#   - Docker installed with nvidia-container-toolkit
#   - Docker image loaded: kuavo_opensource_mpc_wbc_img:0.6.1
#   - Repository cloned at the path below
#   - Trained model checkpoint at baseline/outputs/train/task1/pi05/run_001/epochbest/
#
# Usage:
#   cd /path/to/lejurobot
#   bash setup/setup_host.sh
# =============================================================================
set -e

# ─── Configuration ──────────────────────────────────────────────────────
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONTAINER_NAME="kuavo_pi05_test"
IMAGE_NAME="kuavo_opensource_mpc_wbc_img:0.6.1"
IMAGE_TAR="$REPO_DIR/simulation/docker/kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz"

echo "============================================"
echo "  PI05 Host Setup"
echo "  Repo: $REPO_DIR"
echo "============================================"

# ─── Step 1: Check Docker image ────────────────────────────────────────
echo ""
echo "=== [1/5] Checking Docker image ==="
if ! docker images --format '{{.Repository}}:{{.Tag}}' | grep -q "$IMAGE_NAME"; then
    if [ -f "$IMAGE_TAR" ]; then
        echo "  Loading Docker image from $IMAGE_TAR..."
        sudo docker load -i "$IMAGE_TAR"
    else
        echo "  ERROR: Docker image $IMAGE_NAME not found."
        echo "  Download it first:"
        echo "    wget https://kuavo.lejurobot.com/docker_images/kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz"
        echo "    sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz"
        exit 1
    fi
else
    echo "  Docker image found: $IMAGE_NAME"
fi

# ─── Step 2: Allow Docker X11 access ───────────────────────────────────
echo ""
echo "=== [2/5] Configuring X11 access ==="
xhost +local:docker 2>/dev/null || echo "  WARNING: xhost not available (headless server?)"

# ─── Step 3: Remove old container if exists ─────────────────────────────
echo ""
echo "=== [3/5] Creating container ==="
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "  Removing existing container: $CONTAINER_NAME"
    sudo docker stop "$CONTAINER_NAME" 2>/dev/null || true
    sudo docker rm "$CONTAINER_NAME" 2>/dev/null || true
fi

# ─── Step 4: Create new container ───────────────────────────────────────
echo "  Creating new container: $CONTAINER_NAME"
sudo docker run -d \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --network host \
    --privileged \
    -e DISPLAY=$DISPLAY \
    -e ROBOT_VERSION=45 \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$REPO_DIR/simulation":/root/kuavo_ws/src \
    -v "$REPO_DIR/baseline":/root/baseline \
    -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
    "$IMAGE_NAME" \
    sleep infinity

echo "  Container created and running."

# ─── Step 5: Run full setup inside container ────────────────────────────
echo ""
echo "=== [4/5] Running setup inside container ==="
echo "  This installs ALL dependencies (Miniconda, PyTorch, lerobot, etc.)"
echo "  Expected time: 10-15 minutes"
echo ""
sudo docker exec -it "$CONTAINER_NAME" bash -c "bash /root/baseline/setup_inference_in_docker.sh"

# ─── Step 6: Verify ────────────────────────────────────────────────────
echo ""
echo "=== [5/5] Verifying installation ==="
sudo docker exec "$CONTAINER_NAME" bash -c '
    eval "$(/opt/miniconda3/bin/conda shell.bash hook)"
    conda activate kdc
    python -c "import torch; print(f\"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}\")"
    python -c "from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print(\"lerobot PI05: OK\")"
    python -c "import kuavo_humanoid_sdk; print(\"kuavo_humanoid_sdk: OK\")"
'

echo ""
echo "============================================"
echo "  HOST SETUP COMPLETE!"
echo ""
echo "  To run evaluation, use:"
echo "    bash setup/run_evaluation.sh"
echo "============================================"
