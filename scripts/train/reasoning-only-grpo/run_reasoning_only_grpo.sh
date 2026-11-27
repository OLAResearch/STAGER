#!/usr/bin/env bash
# Run the paper's GRPO recipe in an existing VeRL environment.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$REPO_DIR"

: "${MODEL_PATH:?Set MODEL_PATH to the merged SFT checkpoint}"
: "${RETRIEVAL_CACHE_ROOT:?Set RETRIEVAL_CACHE_ROOT to the retrieval cache}"
: "${WSI_ROOT:?Set WSI_ROOT to the MultiPathQA slide directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/runs/grpo}"
grpo_python="${STAGER_GRPO_PYTHON:-python}"

DATA_DIR="${DATA_DIR:-$REPO_DIR/data/trajectory_datasets/reasoning_only_grpo_v1}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
VAL_FILE="${VAL_FILE:-$DATA_DIR/calibration_seed42_8cases.parquet}"
AGENT_LOOP_CONFIG="$REPO_DIR/scripts/train/reasoning-only-grpo/agent_loop.yaml"
RETRIEVAL_ENCODER="${RETRIEVAL_ENCODER:-conch}"
RETRIEVAL_MODEL="${RETRIEVAL_MODEL:-hf_hub:MahmoodLab/conch}"

for required_path in \
  "$MODEL_PATH/config.json" \
  "$TRAIN_FILE" \
  "$VAL_FILE" \
  "$AGENT_LOOP_CONFIG" \
  "$RETRIEVAL_CACHE_ROOT" \
  "$WSI_ROOT"; do
  [[ -e "$required_path" ]] || {
    echo "Missing required path: $required_path" >&2
    exit 2
  }
done

[[ -f "$MODEL_PATH/model.safetensors" || -f "$MODEL_PATH/model.safetensors.index.json" ]] || {
  echo "Missing model weights under: $MODEL_PATH" >&2
  exit 2
}
if [[ ! -f "$MODEL_PATH/chat_template.jinja" ]]; then
  [[ -f "$MODEL_PATH/tokenizer_config.json" ]] &&
    grep -q '"chat_template"' "$MODEL_PATH/tokenizer_config.json" || {
      echo "Missing model chat template under: $MODEL_PATH" >&2
      exit 2
    }
fi

SMOKE="${SMOKE:-1}"
if [[ "$SMOKE" == "1" ]]; then
  TRAIN_MAX="${TRAIN_MAX:-1}"
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
  ROLLOUT_N="${ROLLOUT_N:-4}"
  TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}"
  SAVE_FREQ="${SAVE_FREQ:--1}"
  DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-0}"
  DEFAULT_GDN_PREFILL_BACKEND=triton
else
  TRAIN_MAX="${TRAIN_MAX:--1}"
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
  ROLLOUT_N="${ROLLOUT_N:-4}"
  TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-null}"
  SAVE_FREQ="${SAVE_FREQ:-10}"
  DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
  DEFAULT_GDN_PREFILL_BACKEND=flashinfer
fi
GDN_PREFILL_BACKEND="${GDN_PREFILL_BACKEND:-$DEFAULT_GDN_PREFILL_BACKEND}"
MODEL_ATTN_IMPLEMENTATION="${MODEL_ATTN_IMPLEMENTATION:-flash_attention_2}"
ROLLOUT_ATTENTION_BACKEND="${ROLLOUT_ATTENTION_BACKEND:-}"
case "$GDN_PREFILL_BACKEND" in
  flashinfer|triton|cutedsl) ;;
  *) echo "GDN_PREFILL_BACKEND must be flashinfer, triton, or cutedsl" >&2; exit 2 ;;
esac
# VeRL's built-in group filter always refills evicted groups. Keep it opt-in:
# standard GRPO already assigns zero advantage to all-correct/all-wrong groups.
FILTER_GROUPS="${FILTER_GROUPS:-0}"
case "$FILTER_GROUPS" in
  1) FILTER_GROUPS_ENABLED=True ;;
  0) FILTER_GROUPS_ENABLED=False ;;
  *) echo "FILTER_GROUPS must be 0 or 1" >&2; exit 2 ;;
esac
RESAMPLE_INVALID_TRAJECTORIES="${RESAMPLE_INVALID_TRAJECTORIES:-1}"
case "$RESAMPLE_INVALID_TRAJECTORIES" in
  0|1) ;;
  *) echo "RESAMPLE_INVALID_TRAJECTORIES must be 0 or 1" >&2; exit 2 ;;
esac
PPO_MINI_BATCH_SIZE="$TRAIN_BATCH_SIZE"
NUM_GPUS="${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-1}}"
GRPO_SEED="${GRPO_SEED:-42}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-28672}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TURN_TOKENS="${MAX_TURN_TOKENS:-4096}"
MAX_IMAGES_PER_PROMPT="${MAX_IMAGES_PER_PROMPT:-20}"
MIN_PIXELS="${MIN_PIXELS:-50176}"
MAX_PIXELS="${MAX_PIXELS:-802816}"
for positive_integer_name in \
  TRAIN_BATCH_SIZE ROLLOUT_N NUM_GPUS \
  MAX_TURN_TOKENS MAX_IMAGES_PER_PROMPT MIN_PIXELS MAX_PIXELS; do
  positive_integer_value="${!positive_integer_name}"
  if [[ ! "$positive_integer_value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$positive_integer_name must be a positive integer" >&2
    exit 2
  fi
done
if (( MIN_PIXELS > MAX_PIXELS )); then
  echo "MIN_PIXELS cannot exceed MAX_PIXELS" >&2
  exit 2
fi
if [[ ! "$DATALOADER_NUM_WORKERS" =~ ^[0-9]+$ ]]; then
  echo "DATALOADER_NUM_WORKERS must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "$GRPO_SEED" =~ ^[0-9]+$ ]]; then
  echo "GRPO_SEED must be a non-negative integer" >&2
  exit 2
fi
RUN_NAME="${RUN_NAME:-qwen35_9b_reasoning_only_grpo_${SLURM_JOB_ID:-manual}}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/$RUN_NAME}"
ROLLOUT_DIR="$OUTPUT_DIR/rollouts"
AUDIT_DIR="$OUTPUT_DIR/audit"
mkdir -p "$ROLLOUT_DIR" "$AUDIT_DIR"

REPORT_TO="${REPORT_TO:-none}"
case "$REPORT_TO" in
  wandb)
    export WANDB_MODE="${WANDB_MODE:-online}"
    export WANDB_PROJECT="${WANDB_PROJECT:-giant_reasoning_only_grpo}"
    export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
    export WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_NAME}"
    export WANDB_RESUME="${WANDB_RESUME:-allow}"
    export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR/wandb}"
    mkdir -p "$WANDB_DIR"
    TRAINER_LOGGER='[console,wandb]'
    ;;
  none) TRAINER_LOGGER='[console]' ;;
  *) echo "REPORT_TO must be wandb or none" >&2; exit 2 ;;
esac

RUNTIME_ROOT="${SLURM_TMPDIR:-/tmp}/giant-qwen35-grpo-${SLURM_JOB_ID:-manual}"
mkdir -p "$RUNTIME_ROOT"/{tmp,triton,torch,nv,ray}
export TMPDIR="$RUNTIME_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export TRITON_CACHE_DIR="$RUNTIME_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_ROOT/torch"
export CUDA_CACHE_PATH="$RUNTIME_ROOT/nv"
export RAY_TMPDIR="$RUNTIME_ROOT/ray"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export GIANT_RL_ACTOR_UPDATE_MASK_MODE="${GIANT_RL_ACTOR_UPDATE_MASK_MODE:-full_trajectory_full_content}"
export GIANT_RL_REF_LOG_PROB_MODE=pytorch
export GIANT_RL_SKIP_OLD_LOG_PROB_ENTROPY=1
export GIANT_RL_FSDP2_FP32_PARAMS_BF16_AUTOCAST=1
export GIANT_RL_RETRIEVAL_CACHE_ROOT="$RETRIEVAL_CACHE_ROOT"
export GIANT_RL_RETRIEVAL_ENCODER="$RETRIEVAL_ENCODER"
export GIANT_RL_RETRIEVAL_MODEL="$RETRIEVAL_MODEL"
export GIANT_RL_RETRIEVAL_DEVICE=cpu
export GIANT_RL_RETRIEVAL_TOP_K="${RETRIEVAL_TOP_K:-25}"
export GIANT_RL_MAX_TURN_TOKENS="$MAX_TURN_TOKENS"
export GIANT_RL_RESAMPLE_INVALID_TRAJECTORIES="$RESAMPLE_INVALID_TRAJECTORIES"
export GIANT_RL_ROLLOUT_AUDIT_DIR="$AUDIT_DIR"
export GIANT_RL_RUN_ID="$RUN_NAME"
export GIANT_RL_INITIAL_POLICY_ID="${INITIAL_POLICY_ID:-qwen35_9b_student_state_teacher_sft_checkpoint391_merged}"
export GIANT_RL_POLICY_ID="$RUN_NAME"
export GIANT_RL_LORA_EXPORT_ROOT="$OUTPUT_DIR/lora_checkpoints"
export GIANT_RL_LORA_BASE_MODEL="$MODEL_PATH"
export GIANT_RL_LORA_DROPOUT=0.0

cmd=("$grpo_python" -m stager.rl.verl_main_ppo
  algorithm.adv_estimator=grpo
  algorithm.gamma=1.0
  algorithm.use_kl_in_reward=False
  algorithm.filter_groups.enable="$FILTER_GROUPS_ENABLED"
  algorithm.filter_groups.metric=reward
  algorithm.filter_groups.max_inflight_gen_batches=1
  algorithm.rollout_correction.bypass_mode="${ROLLOUT_CORRECTION_BYPASS_MODE:-True}"
  algorithm.rollout_correction.loss_type=ppo_clip
  data.train_files="$TRAIN_FILE"
  data.val_files="$VAL_FILE"
  data.train_max_samples="$TRAIN_MAX"
  data.val_max_samples=2
  data.train_batch_size="$TRAIN_BATCH_SIZE"
  data.max_prompt_length="$MAX_PROMPT_LENGTH"
  data.max_response_length="$MAX_RESPONSE_LENGTH"
  data.return_multi_modal_inputs=False
  data.filter_overlong_prompts=False
  data.truncation=error
  data.seed="$GRPO_SEED"
  data.dataloader_num_workers="$DATALOADER_NUM_WORKERS"
  +data.apply_chat_template_kwargs.enable_thinking=False
  actor_rollout_ref.hybrid_engine=True
  actor_rollout_ref.model.path="$MODEL_PATH"
  actor_rollout_ref.model.external_lib=stager.rl.verl_vllm_ref_patch
  +actor_rollout_ref.model.override_config.attn_implementation="$MODEL_ATTN_IMPLEMENTATION"
  actor_rollout_ref.model.use_remove_padding=False
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.model.lora_rank=16
  actor_rollout_ref.model.lora_alpha=32
  actor_rollout_ref.model.target_modules='[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]'
  actor_rollout_ref.model.lora.dropout=0.0
  actor_rollout_ref.model.lora.lora_B_init_method=zero
  actor_rollout_ref.actor.strategy=fsdp2
  +actor_rollout_ref.actor.fsdp_config.mixed_precision='{param_dtype: fp32, reduce_dtype: fp32, buffer_dtype: fp32}'
  actor_rollout_ref.actor.optim.lr=3e-6
  actor_rollout_ref.actor.clip_ratio=0.2
  actor_rollout_ref.actor.loss_agg_mode=token-mean
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.005
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0.0
  actor_rollout_ref.actor.calculate_entropy=False
  actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.use_dynamic_bsz=False
  actor_rollout_ref.actor.use_remove_padding=False
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.actor.use_torch_compile=False
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.load_format=safetensors
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.55}"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS:-4096}"
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS:-4}"
  actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.enable_chunked_prefill=True
  actor_rollout_ref.rollout.ignore_eos="${ROLLOUT_IGNORE_EOS:-False}"
  actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE:-1.0}"
  actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P:-1.0}"
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.n="$ROLLOUT_N"
  actor_rollout_ref.rollout.calculate_log_probs="${ROLLOUT_CALCULATE_LOG_PROBS:-True}"
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.agent.default_agent_loop=giant_wsi_reasoning_only
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_LOOP_CONFIG"
  actor_rollout_ref.rollout.agent.num_workers="${AGENT_WORKERS:-4}"
  +actor_rollout_ref.rollout.engine_kwargs.vllm.seed="$GRPO_SEED"
  +actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend="$GDN_PREFILL_BACKEND"
  +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image="$MAX_IMAGES_PER_PROMPT"
  +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.video=0
  actor_rollout_ref.rollout.checkpoint_engine.custom_backend_module=stager.rl.verl_memory_patch
  actor_rollout_ref.ref.strategy=fsdp2
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.ref.use_torch_compile=False
  actor_rollout_ref.ref.fsdp_config.param_offload=False
  critic.enable=False
  trainer.use_v1=True
  trainer.total_epochs=1
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS"
  trainer.n_gpus_per_node="$NUM_GPUS"
  trainer.nnodes=1
  trainer.val_before_train=False
  trainer.test_freq=-1
  trainer.save_freq="$SAVE_FREQ"
  trainer.max_actor_ckpt_to_keep=2
  trainer.resume_mode=auto
  trainer.v1.sampler.sync_refill_failed_groups=True
  trainer.rollout_data_dir="$ROLLOUT_DIR"
  trainer.validation_data_dir="$ROLLOUT_DIR"
  trainer.default_local_dir="$OUTPUT_DIR/checkpoints"
  trainer.project_name=giant_reasoning_only_grpo
  trainer.experiment_name="$RUN_NAME"
  trainer.logger="$TRAINER_LOGGER"
  +data.mm_processor_kwargs.min_pixels="$MIN_PIXELS"
  +data.mm_processor_kwargs.max_pixels="$MAX_PIXELS"
)

if [[ -n "$ROLLOUT_ATTENTION_BACKEND" ]]; then
  cmd+=(
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend="$ROLLOUT_ATTENTION_BACKEND"
  )
fi
if [[ "${GIANT_RL_GEMMA4_COMPAT:-0}" == "1" ]]; then
  cmd+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.audio=0)
fi

printf 'GRPO command:'
printf ' %q' "${cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  "${cmd[@]}" --cfg job >/dev/null
  echo "Hydra config validation OK"
  exit 0
fi

"${cmd[@]}"
