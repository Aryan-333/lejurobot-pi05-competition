# PI05 Simulation Setup Guide — Single-Shot Reproducible

> **System**: NVIDIA Blackwell GPU (sm_103), CUDA 13.0, Ubuntu  
> **Docker image**: `kuavo_opensource_mpc_wbc_img:0.6.1`  
> **Repos**: `lejurobot` (with `baseline/` and `simulation/` subdirectories)

This guide sets up the full local simulation pipeline from scratch in one pass.
It covers every error encountered during development so you never debug them again.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Load Docker Image](#2-load-docker-image)
3. [Create Docker Container](#3-create-docker-container)
4. [Run Full Setup (Single Command)](#4-run-full-setup-single-command)
5. [Running the Simulation (Terminal 1)](#5-running-the-simulation-terminal-1)
6. [Running Inference (Terminal 2)](#6-running-inference-terminal-2)
7. [What the Setup Script Does (Phase-by-Phase)](#7-what-the-setup-script-does-phase-by-phase)
8. [Quick-Restart After Container Recreate](#8-quick-restart-after-container-recreate)
9. [Error Reference](#9-error-reference)
10. [File Changes Made to Baseline](#10-file-changes-made-to-baseline)

---

## 1. Prerequisites

On the **host** machine:

```bash
# Allow Docker to use your X display (for GUI window)
xhost +local:docker

# Verify Docker image is loaded
sudo docker images | grep kuavo_opensource_mpc_wbc_img
```

If not loaded:
```bash
sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
```

Required host directory structure:
```
lejurobot/
├── baseline/          # kuavo_data_challenge repo (policy code + configs)
│   ├── outputs/train/task1/pi05/run_001/epochbest/  # fine-tuned PI05 checkpoint
│   ├── kuavo_deploy/  # deployment code
│   ├── configs/deploy/
│   │   ├── kuavo_pi05_task1.yaml   # local test config
│   │   ├── kuavo_env.yaml          # competition default config
│   │   └── kuavo_sim_env.yaml      # competition sim config
│   ├── setup_inference_in_docker.sh  # ALL-IN-ONE setup script
│   └── third_party/lerobot/
├── simulation/        # kuavo-ros-opensource repo (catkin workspace)
│   ├── src/           # catkin source space
│   │   ├── data_challenge_simulator/
│   │   ├── kuavo_humanoid_sdk/
│   │   ├── humanoid-control/
│   │   └── ...
│   ├── devel/         # catkin devel space (pre-built)
│   ├── installed/     # catkin install space (pre-built)
│   └── ...
└── COMPETITION_NOTES.md
```

---

## 2. Load Docker Image

```bash
cd ~/Downloads  # or wherever the .tar.gz is
sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
```

---

## 3. Create Docker Container

```bash
xhost +local:docker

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

**Why `-v simulation:/root/kuavo_ws/src`**: The Docker image expects a catkin workspace at
`/root/kuavo_ws/` with source at `/root/kuavo_ws/src/`. Our simulation repo IS the entire
catkin workspace, so mounting it at `src/` creates a double-nesting issue (`src/src/`).
The setup script fixes this with symlinks.

---

## 4. Run Full Setup (Single Command)

This one command does **everything** — symlinks, apt packages, SDK install, conda, PyTorch,
lerobot, all dependencies. Takes ~15-20 minutes.

```bash
sudo docker exec -it kuavo_pi05_test bash -c \
    "bash /root/baseline/setup_inference_in_docker.sh"
```

The script handles all 7 phases automatically:

| Phase | What it does | Error it prevents |
|-------|-------------|-------------------|
| 1 | Creates symlinks for double `src/src/` nesting | `Resource not found: humanoid_controllers`, `FileNotFoundError: scene1.xml` |
| 1b | Fixes apt mirrors + GPG keys, installs `ros-noetic-robot-localization` + `nasm` | `REQUIRED process [ekf_se-11] has died!`, `RobotLocalization/EkfNodelet` not found |
| 2 | Installs `kuavo_humanoid_sdk` for system Python 3.8 | `No module named 'kuavo_humanoid_sdk'` in eval scripts |
| 3 | Installs Miniconda + accepts Conda TOS | `CondaToSNonInteractiveError: Terms of Service` |
| 4 | Creates `kdc` Python 3.10 environment | — |
| 5 | Installs PyTorch nightly cu128 (NOT stable release) | `sm_103 is not compatible with current PyTorch` |
| 6 | Installs lerobot, baseline, transformers, and all deps | Various `ModuleNotFoundError` |
| 7 | Configures `.bashrc` for auto-activation | — |

When it finishes, it prints the exact commands for Terminal 1 and Terminal 2.

---

## 5. Running the Simulation (Terminal 1)

Open a Docker shell **without** conda (system Python 3.8 for ROS):

```bash
sudo docker exec -it kuavo_pi05_test bash
```

Then inside the container, run **all of these in order**:

```bash
# Clean shell to prevent conda from interfering with ROS system Python
/bin/bash --norc --noprofile

# Source ROS and catkin workspace
source /opt/ros/noetic/setup.bash
source /root/kuavo_ws/src/installed/setup.bash
source /root/kuavo_ws/src/devel/setup.bash

# CRITICAL: Drake + hardware libraries (without these, REQUIRED nodes die on startup)
export LD_LIBRARY_PATH="/opt/drake/lib:$LD_LIBRARY_PATH"
source /root/kuavo_ws/src/installed/hardware_lib_setup.sh

# Environment
export ROBOT_VERSION=45
export DISPLAY=:1    # :1 = host display (GUI window), :99 = Xvfb (headless, no window)

# Run simulation
cd /root/kuavo_ws/src/src/data_challenge_simulator/examples/deploy
python3 deploy.py --task_id 1 --time_wait 60
```

### Why each line matters

| Command | Without it... |
|---------|--------------|
| `/bin/bash --norc --noprofile` | conda auto-activates, breaks ROS Python 3.8 imports |
| `source .../installed/setup.bash` | ROS can't find catkin packages |
| `source .../devel/setup.bash` | ROS can't find built packages |
| `export LD_LIBRARY_PATH="/opt/drake/lib:..."` | `humanoid_sqp_mpc`, `humanoid_gait_switch_by_name`, `humanoid_hand_control` all die with `libdrake.so: cannot open shared object file`. These are REQUIRED nodes — when they die, roslaunch shuts down entirely, so the simulation never starts. This causes `Service /set_object_position not available: timeout exceeded`. |
| `source .../hardware_lib_setup.sh` | Other hardware libs (`installed/lib/`) not on library path |
| `export DISPLAY=:1` | Container default is `:99` (Xvfb virtual framebuffer) — no window appears |

---

## 6. Running Inference (Terminal 2)

**Wait ~30 seconds after Terminal 1 starts** so the simulation fully launches.

Open a second Docker shell:

```bash
sudo docker exec -it kuavo_pi05_test bash
```

Then inside:

```bash
# Activate conda Python 3.10 environment
eval "$(/opt/miniconda3/bin/conda shell.bash hook)"
conda activate kdc

# Source ROS (needed for ROS topic communication with simulator)
source /opt/ros/noetic/setup.bash
source /root/kuavo_ws/src/installed/setup.bash
source /root/kuavo_ws/src/devel/setup.bash

# Make ROS Python packages importable by Python 3.10
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$PYTHONPATH"
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROBOT_VERSION=45

# Run inference
cd /root/baseline
python kuavo_deploy/src/scripts/script_auto_test.py \
    --task auto_test \
    --config configs/deploy/kuavo_pi05_task1.yaml
```

### What this does

- Loads the fine-tuned PI05 model from `outputs/train/task1/pi05/run_001/epochbest/`
- Connects to the running simulation via ROS topics
- Runs policy inference at 10Hz, executing `n_action_steps=10` actions per inference call
- Evaluates for 100 episodes (matching competition settings)

### Why each line matters

| Command | Without it... |
|---------|--------------|
| `eval "$(...conda shell.bash hook)"` | conda not properly initialized, `conda activate` fails |
| `source .../setup.bash` (x3) | Can't find ROS topics or packages |
| `export PYTHONPATH=".../python3/dist-packages:..."` | `ModuleNotFoundError: No module named 'yaml'`, `'rospkg'`, `'genpy'` |
| `export ROS_MASTER_URI=...` | Can't connect to roscore in Terminal 1 |
| `cd /root/baseline` | `script_auto_test.py` expects to run from baseline dir for relative config paths |

---

## 7. What the Setup Script Does (Phase-by-Phase)

### Phase 1: Fix Container Paths (Symlinks)

The volume mount maps `simulation/` → `/root/kuavo_ws/src/`. The simulation repo contains
its own `src/` subdirectory, creating double nesting:

```
Container path                              → Actual content
/root/kuavo_ws/src/                         → simulation repo root
/root/kuavo_ws/src/src/                     → catkin source space
/root/kuavo_ws/src/src/humanoid-control/    → actual package location
/root/kuavo_ws/src/devel/                   → catkin devel space
```

But the `.catkin` marker file in `devel/` references paths like
`/root/kuavo_ws/src/humanoid-control/` (without the extra `src/`). The script creates
symlinks:
```
/root/kuavo_ws/src/humanoid-control → /root/kuavo_ws/src/src/humanoid-control
/root/kuavo_ws/src/data_challenge_simulator → /root/kuavo_ws/src/src/data_challenge_simulator
... (for all ~14 package directories)
```

Also creates workspace-level symlinks:
```
/root/kuavo_ws/devel → /root/kuavo_ws/src/devel
/root/kuavo_ws/installed → /root/kuavo_ws/src/installed
```

### Phase 1b: apt Packages + GPG Key Fixes

The Docker image has:
- **Expired GPG keys** for ROS and Drake apt repos
- **Chinese Ubuntu mirrors** (`mirrors.ustc.edu.cn`) that are often unreachable
- **Missing `ros-noetic-robot-localization`** package

The script:
1. Fetches fresh ROS GPG key from `raw.githubusercontent.com`
2. Adds the official ROS apt repo (`packages.ros.org`)
3. Switches Chinese mirrors to `archive.ubuntu.com`
4. Installs `ros-noetic-robot-localization` (provides the EKF nodelet)
5. Installs `nasm` (needed for catkin build of blasfeo_catkin)

### Phase 2: kuavo_humanoid_sdk

The simulation eval scripts (`eval1.py`, `eval2.py`, `eval3.py`) import
`kuavo_humanoid_sdk`. This must be installed in **system Python 3.8** (not conda).

The SDK's `setup.py` requires `KUAVO_HUMANOID_SDK_VERSION` env var.
The `install.sh` copies generated ROS message Python packages (`kuavo_msgs`,
`ocs2_msgs`, `motion_capture_ik`) from `devel/lib/python3/dist-packages/` into the SDK.
SDK compatibility for the known gait fallback bug is handled in
`baseline/kuavo_deploy/src/eval/sim_auto_test.py` as a runtime patch, so no
simulator source edits are required.

### Phase 3: Miniconda

Installs Miniconda to `/opt/miniconda3` and accepts the Terms of Service (required
since Miniconda 25.x — without acceptance, `conda create` fails).

### Phase 4: kdc Environment

Creates a Python 3.10 conda environment named `kdc` for inference. Python 3.10 is
required because lerobot and the PI05 policy code are incompatible with Python 3.8.

### Phase 5: PyTorch Nightly cu128

**This is the single most critical step.** The stable PyTorch release supports CUDA
architectures sm_50 through sm_90. Blackwell GPUs are sm_103.

The script explicitly:
1. Uninstalls any existing torch/torchvision (prevents version conflicts)
2. Installs from `https://download.pytorch.org/whl/nightly/cu128`

### Phase 6: Python Dependencies

Installs lerobot (editable), baseline (editable), a specific transformers branch
(`fix/lerobot_openpi`), and all remaining packages.

### Phase 7: .bashrc

Adds auto-activation of the kdc environment and ROS setup to `.bashrc` so that
new `docker exec` shells for Terminal 2 come pre-configured.

---

## 8. Quick-Restart After Container Recreate

If you `docker rm` and `docker run` again, **everything inside the container's filesystem
is lost** (conda, apt packages, pip installs). Just re-run the setup script:

```bash
# From host — this single command redoes everything
sudo docker exec -it kuavo_pi05_test bash -c \
    "bash /root/baseline/setup_inference_in_docker.sh"
```

**What persists** (because it's on bind-mounted volumes):
- Symlinks created inside `/root/kuavo_ws/src/` (the simulation volume)
- All files in `/root/baseline/` (the baseline volume)
- Huggingface cache in `/root/.cache/huggingface/`

**What is lost** (container-internal filesystem):
- `/root/kuavo_ws/devel` and `/root/kuavo_ws/installed` symlinks (at workspace root)
- `ros-noetic-robot-localization` apt package
- `kuavo_humanoid_sdk` pip install (system Python)
- Entire `/opt/miniconda3/` and `kdc` conda environment
- `.bashrc` modifications

The setup script is idempotent — it checks what exists before installing.

---

## 9. Error Reference

Quick lookup for every error encountered during setup:

| Error | Root Cause | Fix (Phase) |
|-------|-----------|-------------|
| `Resource not found: humanoid_controllers` | Volume mount creates double `src/src/` nesting; `.catkin` has wrong paths | Symlinks (Phase 1) |
| `FileNotFoundError: .../scene1.xml` | Same path mismatch | Symlinks (Phase 1) |
| `bash: cd: .../data_challenge_simulator/examples/deploy: No such file or directory` | Same — use `/root/kuavo_ws/src/src/data_challenge_simulator/...` | Symlinks (Phase 1) or use correct double-src path |
| `devel/setup.bash: No such file or directory` | Container recreated; `devel/` symlink at workspace root lost | Symlinks (Phase 1) |
| `REQUIRED process [ekf_se-11] has died!` | `ros-noetic-robot-localization` not installed | apt install (Phase 1b) |
| `Could not find library: RobotLocalization/EkfNodelet` | Same as above | Same (Phase 1b) |
| apt mirror unreachable (`mirrors.ustc.edu.cn`) | Chinese mirror DNS failure or IPv6 issue | Switch to `archive.ubuntu.com` (Phase 1b) |
| `EXPKEYSIG ... ROS Spanshot builder` | Expired GPG keys for ROS apt repos | Fetch fresh key (Phase 1b) |
| `No module named 'kuavo_humanoid_sdk'` | SDK not pip-installed in system Python | pip install SDK (Phase 2) |
| `No module named 'kuavo_humanoid_sdk.msg.kuavo_msgs'` | ROS messages not copied into SDK | Run `install.sh` (Phase 2) |
| `CondaToSNonInteractiveError: Terms of Service` | Newer Miniconda requires TOS acceptance | `conda tos accept` (Phase 3) |
| `sm_103 is not compatible with current PyTorch` | Stable PyTorch lacks Blackwell support (max sm_90) | Install nightly cu128 (Phase 5) |
| `libdrake.so: cannot open shared object file` | `/opt/drake/lib` not in `LD_LIBRARY_PATH` | `export LD_LIBRARY_PATH="/opt/drake/lib:$LD_LIBRARY_PATH"` (Terminal 1 runtime) |
| `REQUIRED process [humanoid_sqp_mpc] has died!` | libdrake.so missing (same as above) | Same |
| `Node /humanoid_gait_switch_by_name not found` | libdrake.so missing (same as above) | Same |
| `Service /set_object_position not available: timeout` | Simulation nodes failed to start (libdrake + ekf_se combined) | Fix all of the above |
| `Error processing MPC observation: 'tuple' object has no attribute 'name'` | SDK gait fallback bug (`tuple.name`) in some package builds | Runtime compatibility patch in `sim_auto_test.py` (submission-side) |
| `cuDNN Frontend error: No valid execution plans` | cuDNN SDPA kernel missing for sm_103 | `_disable_cudnn_sdpa()` in PI05PolicyWrapper (code fix) |
| `Missing key: embed_tokens.weight` | Tied PaliGemma weight not in safetensors | `from_pretrained(strict=False)` (code fix) |
| `DecodingError: fields not valid for PI05Config` | Training-only fields in config.json | Remove `use_peft`, `rtc_config`, etc. from config.json |
| `No module named 'yaml'` / `'rospkg'` | ROS Python packages not on PYTHONPATH | `export PYTHONPATH=".../python3/dist-packages:$PYTHONPATH"` (Terminal 2 runtime) |
| `conda deactivate` loops between kdc/base | `.bashrc` auto-activates conda | Use `/bin/bash --norc --noprofile` for Terminal 1 |
| `fatal: detected dubious ownership` | Git sees different UID on mounted volume | `git config --global --add safe.directory` (Phase 1) |
| `CMAKE_ASM_COMPILER not set` (catkin build) | Missing `nasm` assembler | `apt-get install -y nasm` (Phase 1b) |
| No simulation GUI window | `DISPLAY=:99` (Xvfb virtual framebuffer) | `export DISPLAY=:1` (Terminal 1 runtime) |
| `KUAVO_HUMANOID_SDK_VERSION ... must be set` | SDK setup.py requires version env var | `KUAVO_HUMANOID_SDK_VERSION=1.2.2` (Phase 2) |
| `can't open file '/root/kuavo_ws/kuavo_deploy/...'` | Ran script from wrong directory | `cd /root/baseline` first (Terminal 2 runtime) |

---

## 10. File Changes Made to Baseline

These are all the modifications made to the `baseline/` repo for PI05 deployment.
All changes are competition-rule compliant (only modify files within `baseline/`).

### New Files

- **`baseline/kuavo_deploy/wrapper/policy/pi05/PI05PolicyWrapper.py`**  
  Self-contained PI05 policy wrapper. Handles:
  - cuDNN SDPA disable for Blackwell (`_disable_cudnn_sdpa`)
  - `strict=False` for tied PaliGemma weight loading
  - Depth channel expansion (1ch → 3ch to match training format)
  - Task description injection into observations
  - Full pre/post processing pipeline internally

- **`baseline/configs/deploy/kuavo_pi05_task1.yaml`**  
  Local test config for Task 1 with PI05. Key settings:
  - `policy_type: "pi05"`
  - `task_description`: detailed natural language prompt
  - `eval_episodes: 100` (matches competition)

- **`baseline/setup_inference_in_docker.sh`**  
  All-in-one setup script that handles every phase (symlinks, apt, SDK, conda,
  PyTorch, lerobot, deps, bashrc)

### Modified Files

- **`baseline/kuavo_deploy/config.py`**  
  Added `"pi05"` and `"client"` to `ConfigInference.validate()` accepted policy types.
  Added `task_description` field.

- **`baseline/kuavo_deploy/src/eval/sim_auto_test.py`**  
  Added PI05 import and `"pi05"` branch in `setup_policy()`.
  Uses identity pre/postprocessors for PI05 (wrapper handles everything).
  Reduced logging frequency.

- **`baseline/configs/deploy/kuavo_env.yaml`**  
  Updated `policy_type: "pi05"` and improved `task_description`.

- **`baseline/configs/deploy/kuavo_sim_env.yaml`**  
  Same updates as `kuavo_env.yaml`.

- **`baseline/outputs/train/task1/pi05/run_001/epochbest/config.json`**  
  Changed `n_action_steps: 50` → `10` for faster reactivity.
  Removed training-only fields (`use_peft`, `rtc_config`, etc.)

- **`baseline/kuavo_deploy/utils/obs_buffer.py`**  
  Reduced logging frequency from 0.2s to 2.0s intervals.

- **`baseline/kuavo_deploy/kuavo_env/KuavoBaseRosEnv.py`**  
  STATE logging prints only every 50th call.

---

## TL;DR — From Zero to Running

```bash
# === HOST: One-time docker setup ===
xhost +local:docker
sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz  # if not loaded

sudo docker run -d \
  --name kuavo_pi05_test --gpus all --network host --privileged \
  -e DISPLAY=$DISPLAY -e ROBOT_VERSION=45 \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /localhome/local-amangla/Desktop/lejurobot/simulation:/root/kuavo_ws/src \
  -v /localhome/local-amangla/Desktop/lejurobot/baseline:/root/baseline \
  -v /localhome/local-amangla/.cache/huggingface:/root/.cache/huggingface \
  kuavo_opensource_mpc_wbc_img:0.6.1 sleep infinity

# === HOST: Run full setup (~15-20 min) ===
sudo docker exec -it kuavo_pi05_test bash -c \
    "bash /root/baseline/setup_inference_in_docker.sh"

# === TERMINAL 1: Simulation (new host terminal) ===
sudo docker exec -it kuavo_pi05_test bash
# Then inside container:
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

# === TERMINAL 2: Inference (new host terminal, wait ~30s after Terminal 1) ===
sudo docker exec -it kuavo_pi05_test bash
# Then inside container:
eval "$(/opt/miniconda3/bin/conda shell.bash hook)"
conda activate kdc
source /opt/ros/noetic/setup.bash
source /root/kuavo_ws/src/installed/setup.bash
source /root/kuavo_ws/src/devel/setup.bash
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$PYTHONPATH"
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROBOT_VERSION=45
cd /root/baseline
python kuavo_deploy/src/scripts/script_auto_test.py \
    --task auto_test --config configs/deploy/kuavo_pi05_task1.yaml
```
