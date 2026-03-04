# REAL-I Competition Notes & Learnings
## ICRA 2026 — The 1st Real-world Embodied AI Learning Challenge

**Deadline: Feb 28, 2026 (sim submission)**
**Competition: June 2-4, 2026, Vienna, Austria**

---

## 1. Competition Overview

- 10 accepted competitions at ICRA 2026; REAL-I is one of them
- Robot: **Kuavo 4 Pro** humanoid (Leju Robotics)
- 3 tasks, each scored out of 100 points
- Pipeline: Train policy on demo data → Deploy in MuJoCo sim → Auto-grading → Leaderboard
- **One submission per task per day** (failed evals don't count against limit)

---

## 2. The Three Tasks

### Task 1: Toy Sorting (100 pts)
- Sort toys: animals → right basket, cars → left basket
- Randomized starting positions
- **Scoring**: 20 pts time completion (−1/sec over limit) + 40 pts per correct toy (max 80)

### Task 2: Parcel Weighing (100 pts)
- Pick parcel from moving conveyor → place on scale → move to output conveyor
- **Scoring**: 20 pts time + 40 pts correct scale placement + 40 pts output conveyor

### Task 3: Conveyor Belt Parts Sorting (100 pts)
- Pick 4 industrial parts (random orientations) → correct sorting bins
- **Scoring**: 10 pts time + 10 pts all-4-complete bonus + 20 pts per correct grasp-and-place (max 80)
- **Known issue**: Sim can crash / robot falls. Fix: `export ROBOT_VERSION=45` then `source devel/setup.bash`

---

## 3. Datasets

| Task | Dataset | Revision |
|------|---------|----------|
| Task 1 | `ICRA-Competitions/LejuRobotTask1` | v3.0 |
| Task 2 | `ICRA-Competitions/LejuRobotTask2` | v3.0 |
| Task 3 | `ICRA-Competitions/LejuRobotTask3` | v3.0 |

- 1000 episodes per task, 16-DOF actions (7 joints + gripper per arm)
- 3 RGB cameras + 3 depth cameras, 10 FPS
- LeRobot parquet format (converted from original rosbag)

---

## 4. Official Evaluation Pipeline (CRITICAL)

The platform does exactly this:

```
1. Download participant .zip → extract
2. Run run_with_gpu.sh
3. Then run ONE of these commands:

   python kuavo_deploy/examples/scripts/script_auto_test.py \
     --task auto_test \
     --config configs/deploy/kuavo_sim_env.yaml

   OR

   python kuavo_deploy/src/scripts/script_auto_test.py \
     --task auto_test \
     --config configs/deploy/kuavo_env.yaml

4. Evaluate and upload results
```

**Your submission must be compatible with this exact invocation.**

---

## 5. Submission Rules & Pitfalls (from Discord)

### MUST DO:
- [ ] Bake all model weights into the Docker image (no internet downloads during eval)
- [ ] Keep `run_with_gpu.sh` compatible (don't break the evaluation path)
- [ ] Match IMAGE_NAME / CONTAINER_NAME / IMAGE_TAR in run_with_gpu.sh
- [ ] Use correct WORKDIR in Dockerfile (not sys.path hacks)
- [ ] Use the lerobot version provided in the hub (not arbitrary versions)
- [ ] Keep per-round execution time reasonable (not "excessively long")
- [ ] Export ROBOT_VERSION=45 and source devel/setup.bash for Task 3

### MUST NOT DO:
- [ ] Don't arbitrarily modify run_with_gpu.sh
- [ ] Don't depend on internet downloads during evaluation
- [ ] Don't use VPN/proxy when uploading (causes OSS timeout)
- [ ] Don't use `lerobot.common.*` imports (removed in newer lerobot versions)

### Common Platform Failures:
| Error | Cause | Fix |
|-------|-------|-----|
| `valid_cycles=0 < minimum cycles` | Inference crashed mid-eval | Check execution time, ensure no crashes |
| `Score file did not appear within 300 seconds` | Inference never started | Check container startup, no internet deps |
| `Container failed to start` | Image loading issue | Resubmit; check paths in run_with_gpu.sh |
| Upload stuck at 1-2% | OSS multipart timeout | Disable VPN/proxy |
| `No module named 'lerobot.common'` | Lerobot version mismatch | Use the provided lerobot version |

---

## 6. Our Approach: PI05 Fine-tuning

### Why PI05 (vs baseline ACT/Diffusion):
- 3.6B param foundation model pretrained on massive multi-robot data
- Language-conditioned (can specify task via text)
- Much more powerful than the provided ACT/Diffusion baselines
- Most competitors will likely use baselines → this is our edge

### Current Training (Task 1): COMPLETED
- Policy: PI05 with pretrained weights from `lerobot/pi05_base`
- GPU: NVIDIA Blackwell GB112, 142GB HBM, CUDA 13.0
- PyTorch 2.10.0+cu130, BF16 precision
- 5,000 steps (early stopped at step 3800), batch_size=112, lr=4e-5 cosine decay
- Best checkpoint: step 3100 (best_mean loss: 0.0174)
- WandB: https://wandb.ai/icra-lejurobot/task1

### Deployment (Task 1): READY
- PI05PolicyWrapper created and verified end-to-end
- Baseline code patched to support `pi05` policy type
- Config YAML and Dockerfile ready for submission

### Remaining:
- [x] Task 1: TRAINING COMPLETE, DEPLOYMENT READY
- [ ] Task 2: TODO (same process, dataset `LejuRobotTask2`)
- [ ] Task 3: TODO (same process, dataset `LejuRobotTask3`)

---

## 7. Deployment Pipeline (after training)

### Repos needed:
- **Baseline code**: https://github.com/LejuRobotics/kuavo_data_challenge/tree/icra
- **Simulator**: https://github.com/LejuRobotics/kuavo-ros-opensource/tree/opensource/kuavo-data-challenge-icra

### Local testing flow:
1. Start MuJoCo simulator (requires ROS Noetic, can use Docker)
2. Load trained checkpoint into deployment wrapper
3. Run `kuavo_deploy/eval_kuavo.py` → select sim env → auto-test
4. Simulator scores the run (same grading as competition)

### Docker submission:
1. Package model + inference code into Docker image
2. Ensure `run_with_gpu.sh` + `script_auto_test.py` path works
3. Upload .tar.gz to competition platform

---

## 8. Key Repositories & Links

| Resource | Link |
|----------|------|
| Competition website | https://www.kdc.icra.lejurobot.com/home |
| Competition docs | https://kdc-doc.netlify.app/icra/en/index.html |
| Baseline code (icra branch) | https://github.com/LejuRobotics/kuavo_data_challenge/tree/icra |
| Simulator | https://github.com/LejuRobotics/kuavo-ros-opensource/tree/opensource/kuavo-data-challenge-icra |
| Discord | https://discord.gg/H8RFYH4KNM |
| ICRA 2026 competitions | https://2026.ieee-icra.org/program/competitions/ |
| Task 1 dataset | https://huggingface.co/datasets/ICRA-Competitions/LejuRobotTask1/tree/v3.0 |
| Task 2 dataset | https://huggingface.co/datasets/ICRA-Competitions/LejuRobotTask2/tree/v3.0 |
| Task 3 dataset | https://huggingface.co/datasets/ICRA-Competitions/LejuRobotTask3/tree/v3.0 |
| WandB (our runs) | https://wandb.ai/icra-lejurobot |

---

## 9. Optimization Ideas (to win)

### Quick wins:
- Increase batch size (we're using 4, GPU has 108GB free → try 8-16)
- Enable image augmentation (random affine, color jitter — already in config, just `enable: True`)
- Tune learning rate for larger effective batch size

### Medium effort:
- Use depth images (RGB-D) — especially valuable for Tasks 2 & 3
- Data augmentation on actions (small noise)
- Train longer (30K-50K steps if loss still dropping)
- Try different checkpoint strategies (best_mean vs best_robust)

### High effort:
- Multi-task joint training (all 3 tasks in one model)
- Custom reward shaping in simulator for RL fine-tuning
- Ensemble multiple checkpoints at inference
- Architecture modifications to PI05 for depth fusion
