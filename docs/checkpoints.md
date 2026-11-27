# Prepare a policy checkpoint

The main results use Qwen3.5-9B, CONCH and training seed 42. Serve each of these checkpoints under the registered API name `Qwen/Qwen3.5-9B`. The model directory selected at server startup determines which row you reproduce.

| Policy | Model to serve |
| --- | --- |
| Untuned | Qwen3.5-9B snapshot at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| STAGER SS-SFT | That snapshot merged with the `ss_sft_seed42_final/` adapter |
| STAGER SS-SFT + GRPO | The **merged SS-SFT model** above, merged with the `ss_grpo_seed42_final/` adapter |

## Download the weights

The collection contains seed-42 SS and TT adapters for Qwen3.5-9B, Qwen3.5-4B, MiMo-VL-7B-RL and Lingshu-7B. [STAGER model collection](https://huggingface.co/collections/OLAResearchX/stager)

Run the following in the client or merge environment to download the pinned Qwen3.5-9B base. [Qwen base weights](https://huggingface.co/Qwen/Qwen3.5-9B)

```bash
export BASE="$PWD/checkpoints/qwen35-9b"
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir "$BASE"
```

Download both seed-42 adapters for the main SS-SFT + GRPO policy. For the SS-SFT policy, download just the two files in `ss_sft_seed42_final/`.

```bash
export ADAPTERS="$PWD/checkpoints/stager-qwen35-9b"
hf download OLAResearchX/STAGER-Qwen3.5-9B-LoRA \
  ss_sft_seed42_final/adapter_config.json \
  ss_sft_seed42_final/adapter_model.safetensors \
  ss_grpo_seed42_final/adapter_config.json \
  ss_grpo_seed42_final/adapter_model.safetensors \
  --local-dir "$ADAPTERS"
export SFT_ADAPTER="$ADAPTERS/ss_sft_seed42_final"
export RL_ADAPTER="$ADAPTERS/ss_grpo_seed42_final"
```

## Merge the adapters

Run the following from the repository root in a PyTorch environment with Transformers, Accelerate and PEFT. The reference evaluation stack used Python 3.12, PyTorch 2.10, Transformers 5.8.0, Accelerate 1.13.0, PEFT 0.19.1 and vLLM 0.19.1. Install vLLM in a serving environment with a compatible GPU build. Each merge writes a full model directory; use a new output directory for each adapter chain. [Merge and serving environment setup](environment.md#conch-and-checkpoint-merging)

```bash
export SFT_MODEL="$PWD/checkpoints/merged-ss-sft"
export RL_MODEL="$PWD/checkpoints/merged-ss-grpo"

python scripts/eval/merge_lora_checkpoint.py --base-model "$BASE" \
  --adapter-checkpoint "$SFT_ADAPTER" --output-dir "$SFT_MODEL"
python scripts/eval/merge_lora_checkpoint.py --base-model "$SFT_MODEL" \
  --adapter-checkpoint "$RL_ADAPTER" --output-dir "$RL_MODEL"
```

Use the chosen full directory as `QWEN_MODEL_PATH` in the [single-slide quickstart](../README.md#quickstart). For another training seed, backbone or supervision method, use the SFT initialization from that same run.
