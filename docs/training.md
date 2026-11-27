# Train a policy

The reference 9B experiment uses the untuned Qwen3.5-9B as the student, Qwen3.5-35B-A3B as the teacher, and a frozen CONCH retriever with precomputed patch embeddings.

Teacher-trajectory (TT) supervision uses teacher-visited states. Student-state (SS) supervision obtains teacher guidance at student-visited states. Both use the same SFT objective over the full teacher completion.

Set `WSI_ROOT` and `CACHE` as in the [evaluation guide](evaluation.md), including coverage of the training slides. Set `DATA_ROOT` as in the [dataset guide](data.md). Run commands from the repository root with STAGER installed. [Reference training environments](environment.md#training)

## Collect and label trajectories

Serve the student or teacher as required by each stage, using the Qwen server and client settings from the [quickstart](../README.md#quickstart). Use the correct endpoint in `QWEN_BASE_URL` for each command. One server can be restarted between stages. Define this shell function to generate the five training-subset result directories:

```bash
export TRAIN_WORK="$PWD/runs/training"
collect() {
  python scripts/eval/eval_sft_split_test.py --split train \
    --manifest "$DATA_ROOT/multipathqa/manifest_sft_split.csv" \
    --wsi-root "$WSI_ROOT" --output-root "$TRAIN_WORK" --run-name "$2" \
    --provider qwen --model "$1" --mode giant_reasoning_only --max-steps 20 \
    --retrieval-encoder conch --retrieval-model hf_hub:MahmoodLab/conch \
    --retrieval-cache-dir "$CACHE" --retrieval-device cpu
}
```

**TT.** Serve the teacher as `Qwen/Qwen3.5-35B-A3B`. Its recorded action or answer is the target for the corresponding pre-action prompt. This conversion uses the original responses.

```bash
collect Qwen/Qwen3.5-35B-A3B teacher-rollouts
python scripts/train/teacher-trajectory-sft/prepare_teacher_trajectory_sft.py \
  --input "$TRAIN_WORK/teacher-rollouts/results" --output-dir "$TRAIN_WORK/tt" \
  --split-seed 42 --val-fraction 0.1
```

**SS.** Serve the untuned student as `Qwen/Qwen3.5-9B` to collect trajectories and export its pre-action states. Then point the client to the teacher served as `Qwen/Qwen3.5-35B-A3B` for annotation. A teacher-only instruction prompts the teacher to independently reassess the visual evidence at each state using the student's original history. The proposed teacher actions serve as supervision labels. The original student actions determine all subsequent states.

```bash
collect Qwen/Qwen3.5-9B student-rollouts
python scripts/train/student-state-sft/prepare_student_state_teacher_sft.py export \
  --input "$TRAIN_WORK/student-rollouts/results" --output-dir "$TRAIN_WORK/ss"
# Select the teacher endpoint before running label.
python scripts/train/student-state-sft/prepare_student_state_teacher_sft.py label \
  --states-jsonl "$TRAIN_WORK/ss/student_states.jsonl" --output-dir "$TRAIN_WORK/ss" \
  --model Qwen/Qwen3.5-35B-A3B --split-seed 42 --val-fraction 0.1 --allow-missing-labels
```

Both collections start from the same 698 training questions. Keep rollouts that finish without a runtime error, regardless of final-answer correctness. Inspect the exported summaries for runtime errors and omitted label IDs.

We split the supervision data by case using seed 42, with about 10% of cases held out for SFT validation. The 236-question evaluation set is separate. Use the same supervision datasets and referenced prompt images for training seeds 42, 43, and 44.

| Reference 9B supervision | Train / val cases | Train / val states |
| --- | ---: | ---: |
| TT | 617 / 68 | 3,013 / 375 |
| SS | 558 / 62 | 6,251 / 832 |

## Supervised fine-tuning

In a bf16 GPU training environment with Qwen3.5-capable Transformers, PEFT, Accelerate and PyTorch, set `BASE` to the local student snapshot in the [checkpoint guide](checkpoints.md). The paper used one GH200 and the Qwen3.5 fast-path kernels. The reference fast path used Flash Linear Attention 0.5.2 and causal-conv1d 1.7.0. LoRA targets the language model's attention and MLP projections. The vision encoder remains frozen.

```bash
export BASE="$PWD/checkpoints/qwen35-9b"
export SEED=42
export PREFIX="$TRAIN_WORK/ss/student_state_teacher_sft"
export SFT_OUT="$TRAIN_WORK/ss-sft-seed$SEED"
python scripts/train/teacher-sft/train_teacher_sft.py \
  --train-jsonl "${PREFIX}_train.jsonl" --val-jsonl "${PREFIX}_val.jsonl" \
  --model-path "$BASE" --output-dir "$SFT_OUT" --seed "$SEED" \
  --loss-mask-mode full_content --num-train-epochs 1 --quantization none \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 16 \
  --learning-rate 2e-4 --lr-scheduler-type cosine --warmup-ratio 0.03 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --max-length 32768 \
  --min-pixels 50176 --max-pixels 802816 --max-images-per-sample 10 \
  --eval-steps 150 --save-steps 100 --save-total-limit 3
```

For TT, set `PREFIX="$TRAIN_WORK/tt/teacher_trajectory_sft"` and choose a separate output directory. To check input processing before training, append `--dry-run-collator --max-samples 1` to the SFT command. The trainer saves the final adapter in `$SFT_OUT` after one epoch. Check the final optimizer step in `$SFT_OUT/trainer_state.json`. The reference 9B runs ended at step 391 (SS) and 189 (TT).

Merge that run's final adapter into the base model before GRPO.

```bash
export SFT_MODEL="$SFT_OUT-merged"
python scripts/eval/merge_lora_checkpoint.py --base-model "$BASE" \
  --adapter-checkpoint "$SFT_OUT" --output-dir "$SFT_MODEL"
```

## Outcome-based GRPO

Prepare the rollout pool with the same training manifest, slide paths and retrieval cache. The data preparation script verifies the paper's 693 cache-complete questions and five expected exclusions. The script resolves WSI paths before checking cache eligibility, so each training case needs a resolvable path. It also writes a fixed eight-case calibration file. Use paths accessible to the training workers.

```bash
export DATA_DIR="$TRAIN_WORK/grpo-data"
python scripts/train/reasoning-only-grpo/prepare_reasoning_only_data.py \
  --manifest "$DATA_ROOT/multipathqa/manifest_sft_split.csv" \
  --multipathqa-csv "$DATA_ROOT/multipathqa/MultiPathQA.csv" \
  --wsi-root "$WSI_ROOT" --retrieval-cache-root "$CACHE" --output-dir "$DATA_DIR"
```

Activate the VeRL environment with STAGER and CONCH installed. The reference 9B recipe uses four GPUs on one node. Make the merged SFT checkpoint, slides, cache, and Parquet files accessible to every worker. Use the merged checkpoint from the same supervision method and training seed. Run the launcher with `DRY_RUN=1` to inspect the command and validate the Hydra configuration before optimization. [Reference VeRL environment](environment.md#training)

```bash
export MODEL_PATH="$SFT_MODEL" RETRIEVAL_CACHE_ROOT="$CACHE"
export GRPO_SEED="$SEED" RUN_NAME="ss-grpo-seed$SEED" INITIAL_POLICY_ID="ss-sft-seed$SEED"
export OUTPUT_ROOT="$TRAIN_WORK/grpo" SMOKE=0 NUM_GPUS=4 TRAIN_BATCH_SIZE=4
export ROLLOUT_N=4 TOTAL_TRAINING_STEPS=173 SAVE_FREQ=25 FILTER_GROUPS=0
DRY_RUN=1 bash scripts/train/reasoning-only-grpo/run_reasoning_only_grpo.sh
bash scripts/train/reasoning-only-grpo/run_reasoning_only_grpo.sh
```

The actor starts from the merged SFT model and trains a new rank-16 LoRA adapter (alpha 32, dropout 0) with a learning rate of `3e-6`. The policy samples four rollouts per question and assigns each rollout a binary reward based on its final-answer correctness. VeRL computes the epoch length using complete four-question training batches. For 693 questions this gives 173 optimizer steps, the explicit step count in the command. Merge `$OUTPUT_ROOT/$RUN_NAME/lora_checkpoints/global_step_173` onto `$SFT_MODEL` for evaluation.

For TT-GRPO, use the corresponding merged TT-SFT checkpoint and set `RUN_NAME="tt-grpo-seed$SEED"` and `INITIAL_POLICY_ID="tt-sft-seed$SEED"`. Use the same GRPO hyperparameters.

For the seed study, repeat with training seeds 42, 43, and 44. Keep the supervision split at seed 42 and merge the matching SFT checkpoint before each GRPO run.
