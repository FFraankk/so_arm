# SO-ARM Reinforcement Learning Training Project

A 6-DOF robotic arm reaching task training project based on MuJoCo physics engine and Stable-Baselines3 (PPO algorithm).

## Project Overview

This project uses deep reinforcement learning to train the SO-ARM robotic arm to reach specified target points and perform grasping tasks. Through parallel training and intelligent reward design, it achieves efficient motion control policy learning.

### Environment Features

- **6-DOF Robotic Arm**: Full joint space control
- **Smart Target Generation**: Forward kinematics sampling + physical collision detection to ensure targets are always reachable and safe
- **Rich Reward Design**: Distance reward + control penalty + time pressure + success reward
- **Parallel Training**: Multi-process parallel sampling for significantly improved training efficiency

## Project Structure

```
so_arm/
├── SO101_model/           # MuJoCo simulation model files
│   ├── scene.xml          # Main scene file
│   ├── so101_new_calib.xml # Robotic arm model
│   └── assets/            # Model asset files
├── so_arm101_env/         # Gymnasium environment package
│   └── envs/
│       ├── __init__.py
│       └── so_arm101.py   # Main environment implementation
├── tb_logs/               # TensorBoard log directory
├── train.py               # Training script
├── test_model.py          # Model testing script
├── test_env.py            # Environment testing script
└── best_model.zip         # Pre-trained model
```

## Requirements

```bash
# Core dependencies
pip install stable-baselines3
pip install gymnasium
pip install mujoco
pip install tensorboard

# Or use the project's virtual environment
source so_arm101_env/bin/activate
```

## Quick Start

### 1. Test Pre-trained Model

```bash
python test_model.py
```

This loads `best_model.zip` and demonstrates the trained policy in a visualized environment.

### 2. Start Training

```bash
python train.py
```

Training features:
- **Resume Training**: Automatically detects `soarm_ppo_new_position.zip` and continues training
- **Periodic Evaluation**: Evaluates every 30,000 steps and automatically saves the best model
- **Regular Checkpoints**: Saves checkpoints every 500,000 steps
- **Graceful Exit**: Ctrl+C safely stops and saves current progress

### 3. Monitor Training Progress

```bash
tensorboard --logdir=./tb_logs/
```

## Observation Space (15-Dim)

| Component | Dim | Description |
|-----------|-----|-------------|
| Joint Angles | 6 | Current position of 6 joints |
| Joint Velocities | 6 | Current velocity of 6 joints |
| Distance Vector | 3 | 3D distance from end-effector to target |

## Action Space

- **Continuous Action**: 6-dimensional, corresponding to torque control of 6 joints
- **Range**: Defined by MuJoCo actuators

## Reward Function

```
reward = reward_dist + reward_ctrl + reward_time + reward_success
```

| Component | Formula | Description |
|-----------|---------|-------------|
| reward_dist | `-distance` | Higher reward for closer distance |
| reward_ctrl | `-0.01 * action²` | Control smoothness penalty |
| reward_time | `-0.05` | Time pressure, encourages fast completion |
| reward_success | `+50.0` | Huge reward for reaching target (< 2cm) |

**Termination Condition**: Distance to target < 2cm

## Training Parameters

```python
NUM_CPU = 31                  # Number of parallel environments
TOTAL_TIMESTEPS = 400,000,000  # Total training steps
EVAL_FREQ_STEP = 30,000        # Evaluation frequency
MAX_EPISODE_STEPS = 1000       # Max steps per episode
```

### PPO Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| learning_rate | 0.0003 | Learning rate |
| n_steps | 2048 | Steps per update |
| batch_size | 256 | Batch size |
| device | cpu | Running device |

## Model Files

- `best_model.zip`: Current best performing model
- `soarm_ppo_main.zip`: Final model when training ends
- `models/best_model/`: Best model auto-saved by evaluation callback
- `models/soarm_ppo_batch_*`: Regular checkpoints

## Technical Highlights

### Smart Target Generation

Target generation uses two-step verification:
1. **Forward Kinematics Sampling**: Randomly generate joint angles
2. **Physical Collision Detection**: Verify no collision using MuJoCo's native physics engine
3. **Height Filtering**: Ensure target is at least 2cm above the floor

### Safety Baseline

The system records the collision count of the initial safe state as a baseline for subsequent judgments, effectively filtering out unreasonable target positions.

## FAQ

### Q: Training not progressing?
A: Check TensorBoard curves. If `rollout/ep_rew_mean` is continuously rising, it's normal. Grasping tasks typically require millions of steps to converge.

### Q: How to adjust parallel count?
A: Modify the `NUM_CPU` parameter in `train.py`. Recommended to set to CPU core count minus 1.

### Q: How to modify reward function?
A: Edit the `_get_rew` method in `so_arm101.py`.

## License

This project is for learning and research purposes only.
