# AgentArk env-backed GRPO recipe

GRPO training for the AgentArk Unity environment, modeled on the env-style
DeepEyes recipe (`recipe/deepeyes_env_agent`). The agent loop performs multi-turn
multimodal rollouts: the model sees image+text observations and emits text
actions, while reward comes from the environment.

## Architecture

The AgentArk env must run on Python 3.10, which differs from the RL training
environment (Python 3.12). They communicate over HTTP:

- **Env server (py3.10)**: `agent_ark.ark_env.serving.run_server` exposes a
  FastAPI server (`acquire_start` / `step` / `release`) wrapping `ArkEnv`.
- **Training (py3.12)**: `AgentArkEnvAgentLoop` reaches the server through a
  self-contained HTTP client (`env_client.py`, depends only on `requests`). The
  training environment does NOT import the `agent_ark` package.

## Task selection

There are two modes, decided per dataset row:

1. **Pinned task** - the dataset row sets `extra_info.task_name` and optionally
   `group_seed` / `unity_env_id`. The agent loop forwards these values and the
   env resets to exactly that task.

2. **Server-managed task** - the dataset row leaves `task_name=None`. The agent
   loop forwards the GRPO group id (`uid`) to the env server, which maps
   `uid -> (task_name, group_seed)` deterministically. verl assigns one `uid`
   per prompt and repeats it across the `n` rollout samples, so every sample in
   a GRPO group stays on the same task and seed while different groups spread
   across the server-side task list.

The server-side mode is recommended for RL because task selection policy stays
inside AgentArk and can evolve without changing the verl-side recipe.

## Usage

The env server runs in the AgentArk Python 3.10 environment; training runs in
the verl Python 3.12 environment. They are separate processes that communicate
over HTTP.

### 1. Start and warm up the env server

Run this in the AgentArk repository from the Python 3.10 environment:

```bash
# Starts the FastAPI server on 127.0.0.1:18080. num_envs comes from the AgentArk
# runtime config; keep it >= TRAIN_BATCH_SIZE * ROLLOUT_N.
bash agent-ark/scripts/run_env_server_mlagents.sh

# Optional warmup so the first rollout does not pay cold-start cost.
PYTHONPATH=src "$MLAGENTS_PYTHON_BIN" -m agent_ark.ark_env.serving.warmup_envs \
    --config config/ark_env/agentark_runtime_config.example.yaml \
    --output tmp/warmup_snapshot.json

curl -s http://127.0.0.1:18080/health
```

### 2. Generate the dataset

Run this in the verl environment. Size `--num-train` for at least
`total_training_steps * train_batch_size` rows.

```bash
DATA_DIR=/path/to/agentark_data

# Server-managed tasks: omit --task-name so task_name=None and the server
# chooses the task per GRPO group from uid.
python agentark_recipe/agentark_env_agent/generate_agentark_dataset.py \
    --local-save-dir "${DATA_DIR}" \
    --num-train 1000 --num-test 200 --seed 1234

# Or pin a specific task:
python agentark_recipe/agentark_env_agent/generate_agentark_dataset.py \
    --local-save-dir "${DATA_DIR}" \
    --task-name my_task --num-train 1000 --num-test 200
```

### 3. Launch training

The route-B single-node defaults use one vLLM EngineCore and disable FSDP
offload. Re-enable offload only if your machine hits GPU memory limits.

```bash
PYTHON=python \
MODEL_PATH=/path/to/Qwen3.5-9B \
DATA_DIR=/path/to/agentark_data \
NNODES=1 NGPUS_PER_NODE=8 \
ROLLOUT_TP=8 ROLLOUT_N=16 \
TRAIN_BATCH_SIZE=1 PPO_MINI_BATCH_SIZE=1 \
AGENT_NUM_WORKERS=8 \
TOTAL_EPOCHS=1 \
TOTAL_TRAINING_STEPS=1000 \
SAVE_FREQ=250 TEST_FREQ=-1 \
TRAINER_LOGGER='["console","tensorboard"]' \
TENSORBOARD_DIR=/path/to/tensorboard/agentark_qwen3_5_9b \
bash agentark_recipe/agentark_env_agent/run_qwen3_5_9b_agentark_env_grpo.sh \
2>&1 | tee /tmp/train_agentark.log
```

- `TOTAL_TRAINING_STEPS=1000` stops after 1000 steps. With
  `TRAIN_BATCH_SIZE=1`, that consumes 1000 prompts. Set it to `-1` to run a
  full epoch.
- TensorBoard is enabled by adding `tensorboard` to `TRAINER_LOGGER`. If
  `TENSORBOARD_DIR` is unset, verl writes to
  `tensorboard_log/${PROJECT_NAME}/${EXPERIMENT_NAME}` under the launch cwd.
- `SAVE_FREQ=250` writes a checkpoint every 250 steps; use `-1` to disable.
- Avoid running unrelated GPU keep-alive or occupancy scripts during training;
  they can starve Unity resets and trigger env timeouts.
- For multi-GPU vLLM, prefer a tensor-parallel setting that creates a single
  EngineCore for the rollout process. If you change TP/DP topology, verify that
  vLLM ports do not race.

## Configuration

- `config/agent_loop.yaml` — registers `agentark_env_agent` and holds the env
  server connection + `env_cfg` (paths via `${oc.env:AGENTARK_*}`).
- `config/agentark_env_grpo.yaml` — GRPO trainer config and dataset class.
- The `AGENTARK_*` env vars (env_path, mod_path, runtime sandbox paths) are read
  from AgentArk's `.env`; the training script sources it automatically.
