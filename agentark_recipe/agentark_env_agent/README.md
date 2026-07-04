# AgentArk env-backed GRPO recipe

GRPO training for the AgentArk Unity environment, modeled on the env-style
DeepEyes recipe (`recipe/deepeyes_env_agent`). The agent loop performs multi-turn
multimodal rollouts: the model sees image+text observations and emits text
actions, while reward comes from the environment.

## Architecture

The AgentArk env must run on Python 3.10, which differs from the RL training
environment (Python 3.12). They communicate over HTTP:

- **Env server (py3.10)**: `agent_ark.ark_env.run_agentark_env_server` exposes a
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

1. Start (and warm up) the env server in a separate shell:

   ```bash
   bash agent-ark/scripts/run_env_server_mlagents.sh   # serves 127.0.0.1:18080
   ```

2. Generate the dataset:

   ```bash
   DATA_DIR=/path/to/agentark_data

   # Server-managed tasks: omit --task-name so task_name=None and the server
   # chooses the task per GRPO group from uid.
   python agentark_recipe/agentark_env_agent/generate_agentark_dataset.py \
       --local-save-dir "${DATA_DIR}" \
       --num-train 1000 --num-test 200

   # Or pin a specific task:
   python agentark_recipe/agentark_env_agent/generate_agentark_dataset.py \
       --local-save-dir "${DATA_DIR}" \
       --task-name my_task --num-train 1000 --num-test 200
   ```

3. Launch training (connects to the running env server):

   ```bash
   PYTHON=python MODEL_PATH=/path/to/Qwen3.5-9B DATA_DIR=/path/to/agentark_data \
   bash agentark_recipe/agentark_env_agent/run_qwen3_5_9b_agentark_env_grpo.sh
   ```

## Configuration

- `config/agent_loop.yaml` — registers `agentark_env_agent` and holds the env
  server connection + `env_cfg` (paths via `${oc.env:AGENTARK_*}`).
- `config/agentark_env_grpo.yaml` — GRPO trainer config and dataset class.
- The `AGENTARK_*` env vars (env_path, mod_path, runtime sandbox paths) are read
  from AgentArk's `.env`; the training script sources it automatically.
