#!/bin/bash
# =============================================================================
# SINGLE-COMMAND EVALUATION LAUNCHER
# Starts both Terminal 1 (simulation) and Terminal 2 (inference) inside
# the Docker container. Waits for completion and reports score.
#
# Prerequisites:
#   - setup_host.sh has been run successfully
#   - Container "kuavo_pi05_test" exists and is running
#
# Usage:
#   bash setup/run_evaluation.sh [--task_id 1] [--time_wait 60] [--headless]
#
# Options:
#   --task_id N     Task ID (1, 2, or 3). Default: 1
#   --time_wait N   Seconds per round. Default: 60
#   --headless      Disable GUI (use Xvfb instead of host display)
# =============================================================================
set -e

CONTAINER_NAME="kuavo_pi05_test"
TASK_ID=1
TIME_WAIT=60
DISPLAY_VAR=":1"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --task_id) TASK_ID="$2"; shift 2 ;;
        --time_wait) TIME_WAIT="$2"; shift 2 ;;
        --headless) DISPLAY_VAR=":99"; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================"
echo "  PI05 Evaluation — Task $TASK_ID"
echo "  Container: $CONTAINER_NAME"
echo "  Time per round: ${TIME_WAIT}s"
echo "  Display: $DISPLAY_VAR"
echo "============================================"

# Verify container is running
if ! sudo docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "ERROR: Container $CONTAINER_NAME is not running."
    echo "Run setup_host.sh first."
    exit 1
fi

# Kill any stale processes
echo ""
echo "=== Cleaning stale processes ==="
sudo docker exec "$CONTAINER_NAME" bash -c '
    kill -9 $(ps aux | grep -E "python3|roscore|rosmaster|roslaunch|rosout" | grep -v grep | awk "{print \$2}") 2>/dev/null || true
    sleep 2
    echo "  Done"
'

# Start Terminal 1 (simulation) in background
echo ""
echo "=== Starting Terminal 1 (simulation) ==="
sudo docker exec -d "$CONTAINER_NAME" bash -c "
    /bin/bash --norc --noprofile -c '
        source /opt/ros/noetic/setup.bash
        source /root/kuavo_ws/src/installed/setup.bash
        source /root/kuavo_ws/src/devel/setup.bash
        export LD_LIBRARY_PATH=\"/opt/drake/lib:\$LD_LIBRARY_PATH\"
        source /root/kuavo_ws/src/installed/hardware_lib_setup.sh
        export ROBOT_VERSION=45
        export DISPLAY=$DISPLAY_VAR
        cd /root/kuavo_ws/src/src/data_challenge_simulator/examples/deploy
        python3 deploy.py --task_id $TASK_ID --time_wait $TIME_WAIT \
            > /tmp/terminal1.log 2>&1
    '
"
echo "  Simulation started (backgrounded). Waiting 30s for initialization..."
sleep 30

# Start Terminal 2 (inference) in foreground-ish mode
echo ""
echo "=== Starting Terminal 2 (inference) ==="
echo "  This will run 100 episodes. Check /tmp/terminal2.log for progress."
echo ""

sudo docker exec -d "$CONTAINER_NAME" bash -c "
    eval \"\$(/opt/miniconda3/bin/conda shell.bash hook)\"
    conda activate kdc
    source /opt/ros/noetic/setup.bash
    source /root/kuavo_ws/src/installed/setup.bash
    source /root/kuavo_ws/src/devel/setup.bash
    export PYTHONPATH=\"/opt/ros/noetic/lib/python3/dist-packages:\$PYTHONPATH\"
    export ROS_MASTER_URI=http://127.0.0.1:11311
    export ROBOT_VERSION=45
    export TOKENIZERS_PARALLELISM=false
    cd /root/baseline
    python kuavo_deploy/src/scripts/script_auto_test.py \
        --task auto_test \
        --config configs/deploy/kuavo_pi05_task1.yaml \
        > /tmp/terminal2.log 2>&1
"

echo "  Inference started. Monitoring progress..."
echo ""

# Monitor progress
while true; do
    # Check if inference process is still running
    if ! sudo docker exec "$CONTAINER_NAME" pgrep -f "script_auto_test" > /dev/null 2>&1; then
        echo ""
        echo "=== Inference completed ==="
        break
    fi

    # Show latest status from Terminal 1
    LATEST=$(sudo docker exec "$CONTAINER_NAME" bash -c "grep '^\[RESULT\]' /tmp/terminal1.log 2>/dev/null | tail -1" 2>/dev/null || true)
    if [ -n "$LATEST" ]; then
        echo "  $LATEST"
    fi

    sleep 30
done

# Show final results
echo ""
echo "============================================"
echo "  FINAL RESULTS"
echo "============================================"
echo ""
echo "--- Terminal 1 (Simulation Scores) ---"
sudo docker exec "$CONTAINER_NAME" bash -c "grep '^\[RESULT\]' /tmp/terminal1.log | tail -5" 2>/dev/null || true
echo ""
echo "--- Terminal 2 (Inference Summary) ---"
sudo docker exec "$CONTAINER_NAME" bash -c "grep -E '(Evaluation completed|Success count|Success rate)' /tmp/terminal2.log" 2>/dev/null || true
echo ""

# Kill simulation
sudo docker exec "$CONTAINER_NAME" bash -c '
    kill -9 $(ps aux | grep -E "python3|roscore|rosmaster|roslaunch" | grep -v grep | awk "{print \$2}") 2>/dev/null || true
' 2>/dev/null

echo "============================================"
echo "  Evaluation complete. Processes cleaned up."
echo "============================================"
