# PI05 Competition Setup — Complete Reproduction Guide

**ICRA 2026 REAL-I Competition — Task 1: Toy Sorting**
**Last verified: Feb 20, 2026 — Score: 44.80/100 avg over 100 episodes**

This document contains EVERYTHING needed to reproduce the full setup on a fresh machine: every command, every fix, every library, every failure encountered and how it was resolved.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Repository Structure](#2-repository-structure)
3. [Training (Host Machine)](#3-training-host-machine)
4. [Docker Image Setup](#4-docker-image-setup)
5. [Container Creation](#5-container-creation)
6. [Container Setup (One Command)](#6-container-setup-one-command)
7. [Running Evaluation — Terminal 1 (Simulation)](#7-running-evaluation--terminal-1-simulation)
8. [Running Evaluation — Terminal 2 (Inference)](#8-running-evaluation--terminal-2-inference)
9. [Single-Command Evaluation](#9-single-command-evaluation)
10. [What Each Command Does and Why](#10-what-each-command-does-and-why)
11. [Setup Script Phases Explained](#11-setup-script-phases-explained)
12. [All 28 Errors Encountered and Their Fixes](#12-all-28-errors-encountered-and-their-fixes)
13. [Files Changed from Original Baseline](#13-files-changed-from-original-baseline)
14. [Competition Submission Checklist](#14-competition-submission-checklist)
15. [Training Details](#15-training-details)
16. [Scoring System](#16-scoring-system)
17. [Architecture Overview](#17-architecture-overview)
18. [Critical Technical Details](#18-critical-technical-details)
19. [TL;DR — From Zero to Running](#19-tldr--from-zero-to-running)

---

## 1. Prerequisites

### Hardware
- **GPU**: NVIDIA Blackwell (sm_103) or any CUDA GPU with >=16GB VRAM
  - Our machine: NVIDIA GB112, 142GB HBM, CUDA 13.0
  - Blackwell requires PyTorch nightly cu128 (stable only supports up to sm_90)
- **RAM**: >=32GB recommended
- **Disk**: >=50GB free (Docker image ~8GB, model weights ~7GB, datasets ~20GB)

### Software (Host Machine)
- **OS**: Ubuntu 22.04 (or any Linux with Docker support)
- **Docker**: 29.x+ with `nvidia-container-toolkit`
- **Python**: 3.10+ with conda/miniconda (for training only)
- **X11**: For GUI simulation window (`xhost +local:docker`)

### Accounts
- **HuggingFace**: Account with accepted license for `google/paligemma-3b-pt-224` (gated model)
  - Login: `huggingface-cli login`
  - Accept license: https://huggingface.co/google/paligemma-3b-pt-224

### Downloads Required
- **Docker image**: `kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz` (~8GB)
  - URL: https://kuavo.lejurobot.com/docker_images/kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
- **Dataset**: `ICRA-Competitions/LejuRobotTask1` revision v3.0 (auto-downloaded by training script)
- **Base model**: `lerobot/pi05_base` (auto-downloaded by training script)

---

## 2. Repository Structure

```
lejurobot/
├── baseline/                              # kuavo_data_challenge (icra branch)
│   ├── configs/deploy/
│   │   ├── kuavo_env.yaml                 # MODIFIED: submission config
│   │   ├── kuavo_sim_env.yaml             # MODIFIED: submission config
│   │   └── kuavo_pi05_task1.yaml          # NEW: local test config
│   ├── kuavo_deploy/
│   │   ├── config.py                      # MODIFIED: added pi05 type
│   │   ├── src/eval/sim_auto_test.py      # MODIFIED: PI05 support + fixes
│   │   ├── wrapper/policy/pi05/
│   │   │   └── PI05PolicyWrapper.py       # NEW: PI05 wrapper
│   │   ├── utils/obs_buffer.py            # MODIFIED: reduced logging
│   │   └── kuavo_env/KuavoBaseRosEnv.py   # MODIFIED: reduced logging
│   ├── outputs/train/task1/pi05/run_001/epochbest/
│   │   ├── config.json                    # Model config
│   │   ├── model.safetensors              # 3.6B params (~7GB)
│   │   ├── policy_preprocessor.json       # Normalize + tokenize pipeline
│   │   ├── policy_postprocessor.json      # Unnormalize pipeline
│   │   └── *.safetensors                  # Normalization stats
│   ├── third_party/lerobot/               # LeRobot submodule
│   └── setup_inference_in_docker.sh       # Docker setup script
├── simulation/                            # kuavo-ros-opensource
│   └── src/data_challenge_simulator/      # MuJoCo sim + scoring
├── setup/                                 # Setup documentation
│   ├── FULL_SETUP_GUIDE.md                # This file
│   ├── errors_encountered.yaml            # All 28 errors + fixes
│   ├── file_changes_manifest.yaml         # Every file changed + why
│   ├── requirements-kdc.txt               # Python deps for kdc env
│   ├── setup_host.sh                      # Host setup script
│   └── run_evaluation.sh                  # One-command evaluation
├── COMPETITION_NOTES.md                   # Competition rules + approach
├── DEPLOYMENT_GUIDE.md                    # Architecture + data flow
└── SIMULATION_SETUP_GUIDE.md              # Detailed terminal commands
```

---

## 3. Training (Host Machine)

Training was done on the host machine (NOT in Docker).

### 3.1 Clone Repository

```bash
cd /localhome/local-amangla/Desktop
git clone <lejurobot-repo-url> lejurobot
cd lejurobot

# Clone baseline (kuavo_data_challenge)
git clone --depth=1 -b icra https://github.com/LejuRobotics/kuavo_data_challenge.git baseline
cd baseline && git submodule init && git submodule update --recursive && cd ..

# Clone simulation (kuavo-ros-opensource)
git clone --depth=1 -b opensource/kuavo-data-challenge-icra https://github.com/LejuRobotics/kuavo-ros-opensource.git simulation
```

### 3.2 Training Environment

```bash
conda create -n lejurobot python=3.10 -y
conda activate lejurobot

# Install PyTorch (adjust for your GPU)
# For Blackwell (sm_103):
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
# For other GPUs (sm_90 and below):
# pip install torch torchvision

# Install lerobot
pip install -e baseline/third_party/lerobot

# Install patched transformers (REQUIRED for PI05)
pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"

# Accept PaliGemma license BEFORE training
huggingface-cli login
# Then visit https://huggingface.co/google/paligemma-3b-pt-224 and accept
```

### 3.3 Training Command

```bash
cd lejurobot
bash train.sh
```

Training configuration (from `train_config.json`):
- **Model**: PI05 (3.6B params) from `lerobot/pi05_base`
- **Dataset**: `ICRA-Competitions/LejuRobotTask1` revision v3.0
- **Task description in dataset**: `"Toy Sorting"` (MUST match at inference)
- **GPU**: Blackwell GB112, 142GB HBM
- **Batch size**: 112
- **Learning rate**: 4e-5 cosine decay (warmup 200 steps, decay to 2.5e-6)
- **Steps**: 5000 (early stopped, best at step 3100)
- **Best loss**: 0.0174 (best_mean)
- **BF16 precision**
- **WandB**: https://wandb.ai/icra-lejurobot/task1

### 3.4 Copy Checkpoint to Baseline

```bash
mkdir -p baseline/outputs/train/task1/pi05/run_001/epochbest
cp -r outputs/pi05_task1/checkpoints/best_mean/pretrained_model/* \
      baseline/outputs/train/task1/pi05/run_001/epochbest/
```

### 3.5 Post-Training Config Edits

Edit `baseline/outputs/train/task1/pi05/run_001/epochbest/config.json`:
- Change `"n_action_steps": 50` to `"n_action_steps": 10` (faster, more reactive)
- Remove training-only fields: `use_peft`, `rtc_config`, `push_to_hub`, `private`, `tags`, `license`, `freeze_vision_encoder`, `train_expert_only`

---

## 4. Docker Image Setup

```bash
# Download simulation Docker image
wget https://kuavo.lejurobot.com/docker_images/kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz

# Load it
sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
# Output: Loaded image: kuavo_opensource_mpc_wbc_img:0.6.1
```

---

## 5. Container Creation

```bash
# Allow Docker to access host display (for GUI)
xhost +local:docker

# Create container
sudo docker run -d \
    --name kuavo_pi05_test \
    --gpus all \
    --network host \
    --privileged \
    -e DISPLAY=$DISPLAY \
    -e ROBOT_VERSION=45 \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v /localhome/local-amangla/Desktop/lejurobot/simulation:/root/kuavo_ws/src \
    -v /localhome/local-amangla/Desktop/lejurobot/baseline:/root/baseline \
    -v /localhome/local-amangla/.cache/huggingface:/root/.cache/huggingface \
    kuavo_opensource_mpc_wbc_img:0.6.1 \
    sleep infinity
```

**Critical volume mounts:**
| Host Path | Container Path | Purpose |
|-----------|---------------|---------|
| `simulation/` | `/root/kuavo_ws/src` | Simulation source + pre-built binaries |
| `baseline/` | `/root/baseline` | Inference code + model weights |
| `~/.cache/huggingface` | `/root/.cache/huggingface` | Tokenizer cache (avoids re-download) |
| `/tmp/.X11-unix` | `/tmp/.X11-unix` | X11 socket for GUI |

---

## 6. Container Setup (One Command)

This single command installs EVERYTHING inside the container:

```bash
sudo docker exec -it kuavo_pi05_test bash -c "bash /root/baseline/setup_inference_in_docker.sh"
```

Expected time: 10-15 minutes. The script is idempotent.

See [Section 11](#11-setup-script-phases-explained) for what each phase does.

---

## 7. Running Evaluation — Terminal 1 (Simulation)

Open a terminal on the host and run:

```bash
sudo docker exec -it kuavo_pi05_test bash
```

Inside the container, paste this ENTIRE block:

```bash
/bin/bash --norc --noprofile
source /opt/ros/noetic/setup.bash
source /root/kuavo_ws/src/installed/setup.bash
source /root/kuavo_ws/src/devel/setup.bash
export LD_LIBRARY_PATH="/opt/drake/lib:$LD_LIBRARY_PATH"
source /root/kuavo_ws/src/installed/hardware_lib_setup.sh
export ROBOT_VERSION=45
export DISPLAY=:1
cd /root/kuavo_ws/src/src/data_challenge_simulator/examples/deploy
python3 deploy.py --task_id 1 --time_wait 60
```

**Wait** until you see:
```
[INFO] === Round 1: Launching simulation environment ===
...
[INFO] [sim] Published /simulator/init service completed
```

This means the simulation is ready for inference.

---

## 8. Running Evaluation — Terminal 2 (Inference)

Open a **second** terminal on the host (wait ~30 seconds after Terminal 1) and run:

```bash
sudo docker exec -it kuavo_pi05_test bash
```

Inside the container, paste this ENTIRE block:

```bash
eval "$(/opt/miniconda3/bin/conda shell.bash hook)"
conda activate kdc
source /opt/ros/noetic/setup.bash
source /root/kuavo_ws/src/installed/setup.bash
source /root/kuavo_ws/src/devel/setup.bash
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$PYTHONPATH"
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROBOT_VERSION=45
export TOKENIZERS_PARALLELISM=false
cd /root/baseline
python kuavo_deploy/src/scripts/script_auto_test.py \
    --task auto_test \
    --config configs/deploy/kuavo_pi05_task1.yaml
```

**To stop cleanly:** Press `Ctrl+C` in Terminal 2 first, then Terminal 1. **NEVER use `Ctrl+Z`** (creates zombie processes).

---

## 9. Single-Command Evaluation

Alternatively, run everything with one command:

```bash
cd /localhome/local-amangla/Desktop/lejurobot
bash setup/run_evaluation.sh
```

This automatically starts both terminals inside Docker and monitors progress.

---

## 10. What Each Command Does and Why

### Terminal 1 Commands Explained

| Command | Why It's Needed |
|---------|----------------|
| `/bin/bash --norc --noprofile` | Prevents conda auto-activation from `.bashrc`. Terminal 1 MUST use system Python 3.8 for ROS, NOT conda Python 3.10. |
| `source /opt/ros/noetic/setup.bash` | Sets up ROS Noetic paths (`ROS_PACKAGE_PATH`, `PYTHONPATH`, etc.) |
| `source .../installed/setup.bash` | Extends ROS with pre-built packages (humanoid_interface, drake bindings) |
| `source .../devel/setup.bash` | Extends ROS with catkin-built packages (humanoid_controllers, data_challenge_simulator) |
| `export LD_LIBRARY_PATH="/opt/drake/lib:..."` | **CRITICAL**: Without this, `humanoid_sqp_mpc`, `humanoid_gait_switch_by_name`, and `humanoid_hand_control` all die with `libdrake.so: cannot open shared object file`. These are REQUIRED nodes — when they die, roslaunch shuts down. |
| `source .../hardware_lib_setup.sh` | Sets up additional hardware library paths for the robot model |
| `export ROBOT_VERSION=45` | Selects the correct robot URDF model (Kuavo 4 Pro = version 45) |
| `export DISPLAY=:1` | Routes MuJoCo GUI to host X11 display. Without this, DISPLAY=:99 (Xvfb) and no window appears. |
| `python3 deploy.py --task_id 1 --time_wait 60` | Runs the simulation evaluation loop. Launches rounds, spawns objects, runs scoring, manages lifecycle. `--time_wait 60` = 60 seconds per round. |

### Terminal 2 Commands Explained

| Command | Why It's Needed |
|---------|----------------|
| `eval "$(...conda shell.bash hook)"` | Properly initializes conda in this shell session |
| `conda activate kdc` | Activates the Python 3.10 environment with PyTorch, lerobot, etc. |
| `source .../setup.bash` (x3) | Same ROS setup as Terminal 1, needed for ROS topic communication |
| `export PYTHONPATH=".../python3/dist-packages:..."` | Makes ROS Python packages (`yaml`, `rospkg`, `genpy`) available to Python 3.10 |
| `export ROS_MASTER_URI=...` | Connects to the same roscore as Terminal 1 |
| `export ROBOT_VERSION=45` | Must match Terminal 1 |
| `export TOKENIZERS_PARALLELISM=false` | Suppresses HuggingFace tokenizer fork warnings |
| `python script_auto_test.py ...` | Runs the inference loop: receives init → starts episode → runs policy → resets |

---

## 11. Setup Script Phases Explained

### Phase 1: Fix Container Paths (Symlinks)

The volume mount maps `simulation/` → `/root/kuavo_ws/src/`. The simulation repo contains its own `src/` subdirectory, creating double nesting:

```
/root/kuavo_ws/src/           → simulation repo root
/root/kuavo_ws/src/src/       → actual catkin source space
/root/kuavo_ws/src/devel/     → catkin devel space
```

But `.catkin` marker references paths like `/root/kuavo_ws/src/humanoid-control/` (without extra `src/`). The script creates symlinks for all ~14 package directories plus workspace-level `devel/` and `installed/`.

### Phase 1b: apt Packages + GPG Key Fixes

The Docker image has:
- **Expired GPG keys** for ROS, Drake, and Chinese Ubuntu mirrors
- **Chinese mirrors** (`mirrors.ustc.edu.cn`) that are often unreachable
- **Missing `ros-noetic-robot-localization`** (provides EKF nodelet — REQUIRED process)

### Phase 2: kuavo_humanoid_sdk

The simulation eval scripts (`eval1.py`) import `kuavo_humanoid_sdk`. Must be installed in **system Python 3.8** with `KUAVO_HUMANOID_SDK_VERSION=1.2.2`. The `install.sh` copies generated ROS message packages into the SDK.

### Phase 3: Miniconda

Installs Miniconda to `/opt/miniconda3`. Newer versions (25.x+) require explicit TOS acceptance with `conda tos accept`.

### Phase 4: kdc Environment

Creates a Python 3.10 conda environment named `kdc` for PI05 inference.

### Phase 5: PyTorch Nightly cu128

Blackwell GPUs (sm_103) require the nightly cu128 build. Stable PyTorch only supports up to sm_90.

### Phase 6: Python Dependencies

Installs lerobot (from submodule), baseline (editable), patched transformers (from `fix/lerobot_openpi` branch), and all other Python packages.

### Phase 7: .bashrc Configuration

Auto-configures Terminal 2 sessions with conda activation, ROS sources, and environment variables.

---

## 12. All 28 Errors Encountered and Their Fixes

See `setup/errors_encountered.yaml` for the structured reference. Summary table:

| # | Error | Fix |
|---|-------|-----|
| 1 | `ValueError: incorrect transformer version` | Install from `fix/lerobot_openpi` branch |
| 2 | HuggingFace 403 (PaliGemma gated) | Accept license on HF website |
| 3 | Stale output directory | Remove dir or `--resume` |
| 4 | Docker image not found | Download and `docker load` |
| 5 | Expired GPG keys (EXPKEYSIG) | Fetch fresh keys, switch mirrors |
| 6 | `No such file: .../data_challenge_simulator` | Symlinks for double src/ nesting |
| 7 | `FileNotFoundError: .../scene1.xml` | Same symlinks |
| 8 | `devel/setup.bash: No such file` | Symlink devel/ at workspace root |
| 9 | `No module named 'kuavo_humanoid_sdk'` | pip install SDK in system Python |
| 10 | `REQUIRED process [ekf_se-11] has died!` | Install ros-noetic-robot-localization |
| 11 | `CondaToSNonInteractiveError` | `conda tos accept` |
| 12 | `sm_103 is not compatible` | PyTorch nightly cu128 |
| 13 | `fatal: detected dubious ownership` | `git config safe.directory` |
| 14 | Missing nasm assembler | `apt-get install nasm` |
| 15 | `libdrake.so: cannot open shared object` | `export LD_LIBRARY_PATH` |
| 16 | No GUI window | `export DISPLAY=:1` |
| 17 | `Node /humanoid_gait_switch not found` | Same as #15 (libdrake) |
| 18 | `/set_object_position timeout` | Fix all prerequisites (#5,10,15) |
| 19 | `cuDNN Frontend error: No valid plans` | `torch.backends.cuda.enable_cudnn_sdp(False)` |
| 20 | `Missing keys: embed_tokens.weight` | `from_pretrained(strict=False)` |
| 21 | `'tuple' object has no attribute 'name'` | Runtime monkey-patch in sim_auto_test.py |
| 22 | Stuck at "Waiting for env init..." | Counter-based init handling |
| 23 | Round 1 always "No score" | Removed initial wasteful reset |
| 24 | `Failed to connect to motion control topics` | 5-second settle delay after init |
| 25 | `action out of range` (gripper) | Clamp gripper channels to [0,1] |
| 26 | Wrong task description | Changed to "Toy Sorting" (matches training data) |
| 27 | Zombie processes from Ctrl+Z | Always use Ctrl+C |
| 28 | Tokenizer fork warnings | `TOKENIZERS_PARALLELISM=false` |

---

## 13. Files Changed from Original Baseline

See `setup/file_changes_manifest.yaml` for the structured reference.

### New Files (Submission-Scope)
- `kuavo_deploy/wrapper/policy/pi05/PI05PolicyWrapper.py` — PI05 policy wrapper
- `configs/deploy/kuavo_pi05_task1.yaml` — Local test config
- `outputs/train/task1/pi05/run_001/epochbest/*` — Model checkpoint

### Modified Files (Submission-Scope)
- `kuavo_deploy/config.py` — Added "pi05" policy type
- `kuavo_deploy/src/eval/sim_auto_test.py` — PI05 support, SDK patch, init handling
- `configs/deploy/kuavo_env.yaml` — PI05 config for submission
- `configs/deploy/kuavo_sim_env.yaml` — PI05 config for submission

### NOT Modified (Critical for Compliance)
- `run_with_gpu.sh` — Competition entrypoint, UNTOUCHED
- `run_single_episode()` — Evaluation loop, UNTOUCHED
- Any simulation code — UNTOUCHED

---

## 14. Competition Submission Checklist

- [x] Model weights baked into Docker image (no internet downloads)
- [x] `run_with_gpu.sh` unchanged
- [x] `script_auto_test.py` invocation path works
- [x] No `lerobot.common.*` imports
- [x] ROBOT_VERSION=45 set
- [x] Per-round execution time reasonable (~60s with n_action_steps=10)
- [x] No VPN/proxy during upload
- [x] task_description matches training data ("Toy Sorting")
- [x] No simulator source modifications in submission
- [x] 100-episode evaluation tested locally (score: 44.80)

---

## 15. Training Details

| Parameter | Value |
|-----------|-------|
| Model | PI05 (3.6B params) |
| Base weights | `lerobot/pi05_base` |
| Dataset | `ICRA-Competitions/LejuRobotTask1` v3.0 |
| Task description (in dataset) | `"Toy Sorting"` |
| Episodes | 100 (subset of 1000) |
| Batch size | 112 |
| Learning rate | 4e-5 → 2.5e-6 (cosine decay) |
| Warmup | 200 steps |
| Total steps | 5000 (best at 3100) |
| Precision | BF16 |
| Gradient checkpointing | Enabled |
| n_obs_steps | 1 |
| n_action_steps | 50 (training), 10 (inference) |
| chunk_size | 50 |
| num_inference_steps | 5 (diffusion denoising) |
| image_resolution | 224x224 |
| normalization | STATE: QUANTILES, VISUAL: IDENTITY, ACTION: QUANTILES |
| Input | 16-dim state + 6 cameras (3 RGB + 3 depth) |
| Output | 16-dim action (7 joints + 1 gripper per arm) |
| Best loss | 0.0174 (best_mean) |

---

## 16. Scoring System

### Task 1: Toy Sorting (100 pts max)

| Component | Points | Condition |
|-----------|--------|-----------|
| Animal toy in correct basket | 40 | Animal enters toy_box_region |
| Vehicle toy in correct basket | 40 | Vehicle enters car_box_region |
| Time bonus | 20 max | Full 20 if done within 15s, −1 per extra second |
| **Maximum** | **100** | |

Scoring runs at 10Hz inside the simulator. Position-based detection.
Average score across 100 valid episodes determines leaderboard ranking.

### Our Results
- **Average**: 44.80/100 over 100 episodes
- Common outcomes: 80 (both toys), 40 (one toy), 0 (neither)

---

## 17. Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                    DOCKER CONTAINER                           │
│  (kuavo_opensource_mpc_wbc_img:0.6.1, Ubuntu 20.04)          │
│                                                              │
│  ┌─────────────────────────┐  ┌────────────────────────────┐ │
│  │ Terminal 1 (System Py)  │  │ Terminal 2 (Conda kdc)     │ │
│  │                         │  │                            │ │
│  │ roscore                 │  │ script_auto_test.py        │ │
│  │ MuJoCo sim + physics    │  │ PI05PolicyWrapper          │ │
│  │ eval1.py (scoring)      │  │ PI05Policy (3.6B VLA)      │ │
│  │ deploy.py (round mgmt)  │  │ GPU inference (CUDA)       │ │
│  │                         │  │                            │ │
│  │ Publishes:              │  │ Subscribes:                │ │
│  │  /simulator/init ──────────► init callback              │ │
│  │  /simulator/success ───────► success callback           │ │
│  │  camera topics ────────────► obs_buffer                 │ │
│  │  joint state ──────────────► obs_buffer                 │ │
│  │                         │  │                            │ │
│  │ Receives:               │  │ Calls:                     │ │
│  │  /simulator/start ◄────────── start service             │ │
│  │  /simulator/reset ◄────────── reset service             │ │
│  └─────────────────────────┘  └────────────────────────────┘ │
│                                                              │
│  Communication: ROS topics + services over localhost:11311    │
└──────────────────────────────────────────────────────────────┘
```

---

## 18. Critical Technical Details

### Why `/bin/bash --norc --noprofile` for Terminal 1
The setup script configures `.bashrc` to auto-activate conda `kdc` (Python 3.10). But Terminal 1 runs `eval1.py` which imports `kuavo_humanoid_sdk` from system Python 3.8. If conda activates, Python 3.10 is used instead, and ROS message types break. Using `--norc --noprofile` prevents this.

### Why `strict=False` for Model Loading
PaliGemma ties `embed_tokens.weight` to `lm_head.weight`. When saving with safetensors, only one copy is stored. Loading with `strict=True` reports a missing key. `strict=False` is safe because the weight is automatically tied by the model architecture.

### Why `enable_cudnn_sdp(False)`
Blackwell GPUs (sm_103) may not have all cuDNN SDPA execution plans. Disabling the cuDNN backend for scaled_dot_product_attention makes PyTorch fall back to FlashAttention or Math kernel.

### Why `n_action_steps=10` (not 50)
Training used chunk_size=50, but executing all 50 steps before re-observing makes the robot blind for ~15 seconds. With n_action_steps=10, the robot re-observes every ~3 seconds, allowing course corrections.

### Why the SDK Gait Patch
The `kuavo_humanoid_sdk` `GaitManager` stores entries as tuples `(start_time, gait_name)` but the fallback code reads `.name` (attribute access on tuple), causing `'tuple' object has no attribute 'name'`. This error fires on every MPC observation callback (~100Hz), starving the ROS callback thread. The runtime monkey-patch in `sim_auto_test.py` replaces the buggy methods with tuple-safe versions.

### Why 5-Second Settle Delay
When `/simulator/init` fires, eval1.py has published the service, but the simulation's MPC ROS topics (`/humanoid_mpc_foot_pose_target_trajectories`) may not be ready yet. Without a delay, `KuavoSDK().Init()` times out and throws. The 5-second delay gives all ROS nodes time to start.

---

## 19. TL;DR — From Zero to Running

```bash
# 1. Clone repos (already done)
# 2. Train model (already done — checkpoint at baseline/outputs/...)
# 3. Download Docker image
sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz

# 4. Setup everything (one command)
cd /localhome/local-amangla/Desktop/lejurobot
bash setup/setup_host.sh

# 5. Run evaluation (one command)
bash setup/run_evaluation.sh

# Expected result: ~44.80/100 average score over 100 episodes
```

---

*Generated: Feb 20, 2026*
*Competition: ICRA 2026 REAL-I Challenge, Task 1: Toy Sorting*
*Score achieved: 44.80/100 (100 episodes)*
