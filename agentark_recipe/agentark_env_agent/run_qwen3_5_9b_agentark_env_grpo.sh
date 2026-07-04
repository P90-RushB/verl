#!/usr/bin/env bash
# GRPO | AgentArk env-backed AgentLoop | Qwen3.5-9B | FSDP training
#
# IMPORTANT: the AgentArk env server (Python 3.10) must already be running and
# warmed up before launching this script. Start it in a separate shell, e.g.:
#
#   bash agent-ark/scripts/run_env_server_mlagents.sh   # serves 127.0.0.1:18080
#
# This training process connects to that server over HTTP via a self-contained client.
# The AGENTARK_* env vars (env_path / mod_path / runtime sandbox paths) are read
# by the agent loop config (config/agent_loop.yaml) through ${oc.env:...}.

set -xeuo pipefail

PYTHON=${PYTHON:-python}
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the Qwen3.5 checkpoint path}
DATA_DIR=${DATA_DIR:?Set DATA_DIR to the AgentArk parquet dataset directory}
TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR}/train.parquet}
VAL_FILE=${VAL_FILE:-${DATA_DIR}/test.parquet}

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "${RECIPE_DIR}/../.." && pwd)
AGENT_ARK_ROOT=${AGENT_ARK_ROOT:-$(cd "${REPO_DIR}/../agent-ark" && pwd)}

# The agent loop talks to the env server over HTTP via a self-contained client
# (agentark_recipe/agentark_env_agent/env_client.py); the training env does NOT import the
# agent_ark package. We only source AgentArk's .env to pick up the AGENTARK_*
# paths that the agent loop config references via ${oc.env:...}.
if [ -f "${AGENT_ARK_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${AGENT_ARK_ROOT}/.env"
    set +a
fi

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-1}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-1}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-12288}
# GRPO needs a group of >1 samples per prompt to form a meaningful baseline; with
# ROLLOUT_N=1 every group has size 1 -> advantage degenerates to the raw reward.
ROLLOUT_N=${ROLLOUT_N:-16}
ROLLOUT_TP=${ROLLOUT_TP:-8}
# vLLM is the validated rollout backend for Qwen3.5 (SGLang produced blank
# outputs for Qwen3.5 multimodal). Override with ROLLOUT_NAME=sglang if needed.
ROLLOUT_NAME=${ROLLOUT_NAME:-vllm}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS:-4}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:--1}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:--1}
PROJECT_NAME=${PROJECT_NAME:-verl_grpo_agentark_env}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_5_9b_agentark_env_grpo}
TRAINER_LOGGER=${TRAINER_LOGGER:-'["console"]'}
SGLANG_JSON_MODEL_OVERRIDE_ARGS=${SGLANG_JSON_MODEL_OVERRIDE_ARGS:-'"{\"pad_token_id\":248044}"'}

export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}
if [ -z "${DIST_INIT_METHOD:-}" ]; then
    DIST_INIT_PORT=$("${PYTHON}" - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
    export DIST_INIT_METHOD="tcp://127.0.0.1:${DIST_INIT_PORT}"
else
    export DIST_INIT_METHOD
fi

SGLANG_EXTRA_ARGS=()
if [ "${ROLLOUT_NAME}" = "sglang" ] && [ -n "${SGLANG_JSON_MODEL_OVERRIDE_ARGS}" ]; then
    SGLANG_EXTRA_ARGS+=("+actor_rollout_ref.rollout.engine_kwargs.sglang.json_model_override_args=${SGLANG_JSON_MODEL_OVERRIDE_ARGS}")
fi

VLLM_EXTRA_ARGS=()
if [ "${ROLLOUT_NAME}" = "vllm" ]; then
    # Disable the vLLM multimodal processor cache: with multi-turn env images
    # the cache path produced corrupted/duplicated image features for Qwen3.5.
    VLLM_EXTRA_ARGS+=("+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0")
    if [ -n "${VLLM_MASTER_PORT:-}" ]; then
        VLLM_EXTRA_ARGS+=("+actor_rollout_ref.rollout.engine_kwargs.vllm.master_port=${VLLM_MASTER_PORT}")
    fi
fi

"${PYTHON}" -m verl.trainer.main_ppo \
    --config-path="${RECIPE_DIR}/config" \
    --config-name=agentark_env_grpo \
    +ray_kwargs.ray_init.runtime_env.env_vars.AGENTARK_ENV_PATH="${AGENTARK_ENV_PATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.AGENTARK_MOD_PATH="${AGENTARK_MOD_PATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.AGENTARK_TASK_STORE_PATH="${AGENTARK_TASK_STORE_PATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.AGENTARK_RUNTIME_TEMPLATE_ROOT="${AGENTARK_RUNTIME_TEMPLATE_ROOT}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.AGENTARK_RUNTIME_POOL_ROOT="${AGENTARK_RUNTIME_POOL_ROOT}" \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.0 \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=False \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.enable_activation_offload=False \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.offload_policy=False \
    actor_rollout_ref.rollout.name=${ROLLOUT_NAME} \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH} \
    actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
    actor_rollout_ref.rollout.agent.default_agent_loop=agentark_env_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=agentark_recipe/agentark_env_agent/config/agent_loop.yaml \
    actor_rollout_ref.rollout.agent.num_workers=${AGENT_NUM_WORKERS} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    "${SGLANG_EXTRA_ARGS[@]}" \
    "${VLLM_EXTRA_ARGS[@]}" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.fsdp_config.offload_policy=False \
    trainer.critic_warmup=0 \
    trainer.balance_batch=True \
    trainer.logger="${TRAINER_LOGGER}" \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.val_before_train=False \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    "$@"
