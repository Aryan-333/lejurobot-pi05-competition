# PI05 Deployment & Evaluation Guide
## ICRA 2026 REAL-I Competition — Task 1

---

## 1. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    HOST MACHINE (Ubuntu 22.04)                │
│                                                              │
│  ┌────────────────────────┐   ┌────────────────────────────┐ │
│  │  SIMULATION DOCKER     │   │  SUBMISSION DOCKER         │ │
│  │  (kuavo-ros-opensource) │   │  (kuavo_data_challenge)    │ │
│  │                        │   │                            │ │
│  │  Ubuntu 20.04          │   │  Ubuntu 20.04              │ │
│  │  ROS Noetic            │   │  ROS Noetic (ros-core)     │ │
│  │  MuJoCo 2.1            │   │  Python 3.10 (conda)      │ │
│  │  Drake, Casadi, OCS2   │   │  lerobot 0.4.2             │ │
│  │                        │   │  PI05 model weights        │ │
│  │  Runs:                 │   │  transformers (fix branch) │ │
│  │  - roscore             │   │                            │ │
│  │  - MuJoCo simulator    │   │  Runs:                     │ │
│  │  - eval1.py (scoring)  │   │  - script_auto_test.py     │ │
│  │  - deploy.py (cycles)  │   │  - PI05 inference (GPU)    │ │
│  │                        │   │                            │ │
│  └───────────┬────────────┘   └──────────┬─────────────────┘ │
│              │                           │                   │
│              └─────── --net=host ────────┘                   │
│                    ROS topics (TCP)                           │
└──────────────────────────────────────────────────────────────┘
```

**Two Docker containers communicate over ROS on the host network.**
- The simulation Docker runs MuJoCo + ROS nodes (physics, scoring, scene management)
- The submission Docker runs your policy inference code
- They share the same ROS master via `--net=host`

---

## 2. Does Simulation Require Docker?

**YES — Docker is mandatory for the simulation.**

Reasons:
- The simulator requires **Ubuntu 20.04 + ROS Noetic** (your system is Ubuntu 22.04)
- It depends on **drake 1.19.0**, **MuJoCo 2.1.0**, **pinocchio**, **casadi 3.5.5** — all
  compiled for Ubuntu 20.04 / ROS Noetic
- The official Docker image (`kuavo_opensource_mpc_wbc_img`) bundles all of this
- The competition evaluation platform runs the same Docker-based setup

**Your system already has the prerequisites:**
- Docker 29.2.1 ✓
- nvidia-container-toolkit 1.18.2 ✓
- NVIDIA GPU with drivers ✓

---

## 3. Evaluation Flow (Exactly What the Competition Does)

```
Competition Platform:
1. Starts simulation Docker (kuavo-ros-opensource)
   └─ roscore + deploy.py (manages cycles)
   └─ MuJoCo scene + eval1.py (scoring)

2. Starts YOUR submission Docker (kdc_v0)
   └─ run_with_gpu.sh loads your Docker image
   └─ Runs: python kuavo_deploy/src/scripts/script_auto_test.py \
              --task auto_test --config configs/deploy/kuavo_env.yaml

3. For each episode (100 total):
   a. Simulation randomizes scene, moves robot to init pose
   b. Simulation publishes /simulator/init → your code wakes up
   c. Your code calls /simulator/start → episode begins
   d. Loop: observe → preprocess → PI05 inference → postprocess → env.step()
   e. Simulation checks object positions → publishes /simulator/success
   f. Your code calls /simulator/reset → next episode

4. deploy.py reads score files, computes average → leaderboard
```

---

## 4. Policy Type Mapping: PI05 into the Baseline

### The Problem

The baseline (`kuavo_data_challenge`) supports only `act` and `diffusion` policy types.
PI05 is not natively supported. We need to integrate it WITHOUT breaking the evaluation
pipeline and WITHOUT violating competition rules.

### The Solution: Local PI05 Policy Wrapper

We create a `PI05PolicyWrapper` class that:
1. Loads PI05 from our fine-tuned checkpoint via `PI05Policy.from_pretrained()`
2. Loads the pre/postprocessors (normalizer + tokenizer) from the same checkpoint
3. Injects the task description ("sort toys: animals to right basket, cars to left basket")
   into every observation before preprocessing
4. Implements the EXACT interface expected by `sim_auto_test.py`:
   - `.eval()` → sets model to eval mode
   - `.to(device)` → moves model to device
   - `.reset()` → clears PI05's internal action queue
   - `.config.n_obs_steps` → returns 1
   - `.config.input_features` → returns feature dict
   - `.config.output_features` → returns feature dict
   - `.select_action(observation)` → full pipeline (inject task → preprocess → infer → postprocess)

### Why Local Wrapper, Not ZMQ Client

| Aspect | Local Wrapper (chosen) | ZMQ Client |
|--------|----------------------|------------|
| Complexity | Single process | Two processes + networking |
| Latency | Zero IPC overhead | ZMQ serialization overhead |
| Reliability | No network failures | Socket timeout risk |
| Docker | One container | Need to coordinate two |
| Debugging | Standard Python | Cross-process debugging |
| Competition fit | Identical to act/diffusion | Requires `client` type hacks |

### Why This Is Competition-Legal

- We modify ONLY the policy loading code — the evaluation loop is untouched
- The same `script_auto_test.py` invocation works
- Model weights are baked into Docker (no internet)
- We use the official lerobot PI05 implementation (no custom model code)
- The competition explicitly provides a `policy_type` field — adding "pi05" is equivalent
  to what participants do when adding any new policy architecture

---

## 5. Data Flow During Inference

```
KuavoSimEnv (gym)                    PI05PolicyWrapper
     │                                     │
     │  observation dict:                  │
     │  {                                  │
     │    "observation.images.head_cam_h",  │
     │    "observation.images.wrist_cam_l", │
     │    "observation.images.wrist_cam_r", │
     │    "observation.images.depth_h",     │
     │    "observation.images.depth_l",     │
     │    "observation.images.depth_r",     │
     │    "observation.state"               │
     │  }                                  │
     ├──────────────────────────────────────►
     │                          1. Inject "task" key
     │                          2. preprocessor():
     │                             - rename obs keys
     │                             - convert to batch
     │                             - normalize state (QUANTILES)
     │                             - images pass through (IDENTITY)
     │                             - tokenize task → language tokens
     │                             - move to CUDA
     │                          3. PI05.select_action()
     │                             - resize images to 224×224
     │                             - run VLA diffusion (5 steps)
     │                             - return action chunk
     │                          4. postprocessor():
     │                             - unnormalize action (QUANTILES)
     │                          5. Return action tensor
     │◄──────────────────────────────────────
     │  action: tensor([1, 16])            │
     │  → numpy → env.step()               │
```

---

## 6. Checkpoint Structure

Our best checkpoint at `outputs/pi05_task1/checkpoints/best_mean/pretrained_model/`:

```
pretrained_model/
├── config.json                                          # PI05Config (features, hyperparams)
├── model.safetensors                                    # 3.6B params (~7GB)
├── policy_preprocessor.json                             # Pipeline: rename → batch → normalize → tokenize → device
├── policy_preprocessor_step_2_normalizer_processor.safetensors  # Normalization stats (quantiles)
├── policy_postprocessor.json                            # Pipeline: unnormalize action
├── policy_postprocessor_step_0_unnormalizer_processor.safetensors  # Unnormalization stats
└── train_config.json                                    # Training configuration
```

Key facts from config.json:
- `n_obs_steps: 1` (single-frame observation)
- `n_action_steps: 50` (predicts 50-step action chunk, executes all)
- `chunk_size: 50`
- `num_inference_steps: 5` (diffusion denoising steps)
- `image_resolution: [224, 224]` (PI05 internally resizes)
- `normalization_mapping: {VISUAL: IDENTITY, STATE: QUANTILES, ACTION: QUANTILES}`
- Input: 16-dim state, 6 visual streams (3 RGB + 3 depth)
- Output: 16-dim action (7 joints + 1 gripper per arm)

---

## 7. Task Description for Inference

PI05 is language-conditioned. During training, the dataset had task descriptions.
At inference time, we must provide the same task description.

For Task 1 (Toy Sorting), the task description from the dataset is:
**"sort toys: animals to right basket, cars to left basket"**

This string is injected into every observation before the preprocessor's
TokenizerProcessorStep tokenizes it into `observation.language.tokens` and
`observation.language.attention_mask`.

---

## 8. Scoring (Task 1 — Toy Arrangement)

| Component | Points | Condition |
|-----------|--------|-----------|
| Toy in correct basket | 40 | Animal toy enters toy_box_region |
| Car in correct basket | 40 | Car toy enters car_box_region |
| Time bonus | 20 max | Full 20 if done within 15s, −1 per extra second |
| **Total** | **100** | |

Scoring runs at 10Hz inside the simulator. Position-based detection.
Average score across all valid episodes determines leaderboard ranking.

---

## 9. Files Changed in Baseline (Minimal, Clean Patches)

### In `kuavo_data_challenge/`:

1. **`kuavo_deploy/config.py`** — Add `"pi05"` to `ConfigInference.validate()` accepted types
2. **`kuavo_deploy/src/eval/sim_auto_test.py`** — Add PI05 branch in `setup_policy()`,
   use identity pre/postprocessors for pi05 (wrapper handles them internally)
3. **`kuavo_deploy/wrapper/PI05PolicyWrapper.py`** — NEW FILE: the wrapper class
4. **`configs/deploy/kuavo_pi05_task1.yaml`** — NEW FILE: config pointing to PI05 checkpoint

### NOT changed:
- `script_auto_test.py` (entry point) — untouched
- `run_with_gpu.sh` — untouched (critical for competition)
- `run_single_episode()` — untouched (evaluation loop)
- Simulation code — untouched

---

## 10. Setup Steps

### Step A: Download Simulation Docker Image

```bash
cd /localhome/local-amangla/Desktop/lejurobot/simulation/docker
./run_with_gpu.sh
# First run will prompt to download the image (~several GB)
# Or manually:
wget https://kuavo.lejurobot.com/docker_images/kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
```

### Step B: Build Simulation Inside Docker

```bash
# Inside the simulation Docker container:
export ROBOT_VERSION=45
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-keys F42ED6FBAB17C654
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-keys AD19BAB3CBF125EA
sudo apt-get update && sudo apt-get install ros-noetic-geographic-msgs
catkin config -DCMAKE_ASM_COMPILER=/usr/bin/as -DCMAKE_BUILD_TYPE=Release
source installed/setup.bash
catkin build humanoid_controllers data_challenge_simulator
source devel/setup.bash
cd src/kuavo_humanoid_sdk && ./install.sh && cd ../..
```

### Step C: Clone Baseline Code

```bash
cd /localhome/local-amangla/Desktop/lejurobot
git clone --depth=1 -b icra https://github.com/LejuRobotics/kuavo_data_challenge.git baseline
cd baseline
git submodule init && git submodule update --recursive
```

### Step D: Apply PI05 Integration Patches

See Section 9 — the specific code changes are implemented in this repository.

### Step E: Copy Model Weights

```bash
# Copy best checkpoint into baseline outputs directory
mkdir -p baseline/outputs/train/task1/pi05/run_001/epochbest
cp -r outputs/pi05_task1/checkpoints/best_mean/pretrained_model/* \
      baseline/outputs/train/task1/pi05/run_001/epochbest/
```

### Step F: Local Testing

Terminal 1 (Simulation Docker):
```bash
cd docker && ./run_with_gpu.sh
# Inside container:
export ROBOT_VERSION=45 && source devel/setup.bash
cd src/data_challenge_simulator/examples/deploy
python3 deploy.py  # Select Task 1
```

Terminal 2 (Inference — can run on host or in separate Docker):
```bash
cd /localhome/local-amangla/Desktop/lejurobot/baseline
python kuavo_deploy/src/scripts/script_auto_test.py \
    --task auto_test \
    --config configs/deploy/kuavo_pi05_task1.yaml
```

### Step G: Build Submission Docker

```bash
cd baseline
# Build the submission Docker image
docker build -t kdc_v0 .
docker save kdc_v0 > kdc_v0.tar
# Upload kdc_v0.tar to competition platform
```

---

## 11. Critical Rules Checklist

- [x] Model weights baked into Docker image (no internet downloads)
- [x] `run_with_gpu.sh` unchanged (IMAGE_NAME=kdc_v0, CONTAINER_NAME=kdc_v0)
- [x] `script_auto_test.py` invocation path works with our config
- [x] No `lerobot.common.*` imports (using lerobot 0.4.2+)
- [x] ROBOT_VERSION=45 set for Task 3
- [x] Per-round execution time reasonable (PI05 with 5 diffusion steps is fast)
- [x] No VPN/proxy during upload
- [ ] Test full 100-episode evaluation locally before submitting

---

## 12. Verified: End-to-End Inference Test

The full pipeline has been validated with a synthetic observation:

```
$ python3 -c "... synthetic test ..."
Loading PI05 from outputs/train/task1/pi05/run_001/epochbest...
✓ Loaded state dict from model.safetensors
Running inference with synthetic observation...
Action shape: torch.Size([1, 16])
Action dtype: torch.float32
Action range: [-1.3732, 1.5058]
SUCCESS: Full PI05 inference pipeline works!
```

The wrapper correctly:
1. Injects the "Toy Sorting" task description
2. Preprocesses (normalizes state with QUANTILES, tokenizes language, moves to CUDA)
3. Runs PI05 VLA diffusion inference (5 denoising steps)
4. Postprocesses (unnormalizes action with QUANTILES)
5. Returns a (1, 16) action tensor ready for env.step()

---

## 13. Directory Structure

```
lejurobot/
├── baseline/                          # kuavo_data_challenge (icra branch)
│   ├── configs/deploy/
│   │   ├── kuavo_env.yaml             # MODIFIED: points to PI05 for submission
│   │   └── kuavo_pi05_task1.yaml      # NEW: dedicated PI05 Task 1 config
│   ├── kuavo_deploy/
│   │   ├── config.py                  # MODIFIED: added pi05 to valid types + task_description
│   │   ├── src/eval/sim_auto_test.py  # MODIFIED: PI05 branch in setup_policy, identity processors
│   │   └── wrapper/policy/pi05/
│   │       └── PI05PolicyWrapper.py   # NEW: self-contained PI05 wrapper
│   ├── outputs/train/task1/pi05/run_001/epochbest/
│   │   ├── config.json                # PI05 config (features, hyperparams)
│   │   ├── model.safetensors          # 3.6B params (~7GB)
│   │   ├── policy_preprocessor.json   # Normalize + tokenize pipeline
│   │   └── policy_postprocessor.json  # Unnormalize pipeline
│   ├── docker/run_with_gpu.sh         # UNCHANGED: competition submission script
│   ├── Dockerfile                     # Original baseline Dockerfile
│   └── Dockerfile.pi05                # NEW: PI05-specific submission Dockerfile
├── simulation/                        # kuavo-ros-opensource (simulator)
│   ├── docker/run_with_gpu.sh         # Launch simulation Docker
│   └── src/data_challenge_simulator/  # MuJoCo sim + scoring
├── outputs/pi05_task1/                # Training outputs (source of checkpoints)
├── DEPLOYMENT_GUIDE.md                # This file
└── COMPETITION_NOTES.md               # Competition reference
```

---

## 14. Simulation Docker Download (Manual)

The simulation Docker image could not be auto-downloaded due to DNS issues.
Download manually when you have internet:

```bash
# Option 1: Direct download
wget https://kuavo.lejurobot.com/docker_images/kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz

# Option 2: Let the run script download it
cd simulation/docker
sudo ./run_with_gpu.sh
# It will prompt to download if the image is not found

# After downloading, load the image:
sudo docker load -i kuavo_opensource_mpc_wbc_img_v0.6.1.tar.gz
```
