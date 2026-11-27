# Reproduce the evaluation

Start the policy server and set the client environment variables from the [quickstart](../README.md#quickstart). Run the commands below from the repository root with STAGER installed. Prepare the local CSVs and WSIs, and set `DATA_ROOT` as shown in the [dataset guide](data.md). MultiPathQA has 698 training questions and a fixed set of 236 evaluation questions. [Fixed split IDs](../data/multipathqa/paper_split_ids.csv)

## MultiPathQA

Build a cache for the slide directory using the quickstart preprocessing command with `--input "$WSI_ROOT"`. Use `--skip-unreadable` when preprocessing the benchmark directory. Supply the resulting cache root and the same encoder and model used during preprocessing.

To match the paper's 236-question evaluation, retain its five GTEx cases with unavailable evidence as incorrect. For the four unreadable WSIs (`GTEX-WXYG-1826.svs`, `GTEX-X4EP-1426.svs`, `GTEX-WVJS-0926.svs`, and `GTEX-WVLH-0226.svs`), keep the unreadable files in the evaluation tree or use empty files under those names in a separate evaluation WSI root if the files are absent. The benchmark loader skips unresolved paths. The evaluator records a failure when a resolved file cannot be opened. The fifth case, `GTEX-1C64N-0526.svs`, opens successfully but yields no tissue patches with the reference preprocessing settings.

```bash
export WSI_ROOT=/path/to/MultiPathQA/slides
export CACHE=/path/to/multipathqa-conch-cache
export OUT="$PWD/runs/multipathqa"
export MODEL=Qwen/Qwen3.5-9B
python scripts/eval/eval_sft_split_test.py \
  --split eval --manifest "$DATA_ROOT/multipathqa/manifest_sft_split.csv" \
  --wsi-root "$WSI_ROOT" --output-root "$OUT" --run-name ss-grpo \
  --provider qwen --model "$MODEL" --mode giant_reasoning_only --max-steps 20 \
  --retrieval-encoder conch --retrieval-model hf_hub:MahmoodLab/conch \
  --retrieval-device cpu --retrieval-cache-dir "$CACHE"
```

Add `--dry-run` to inspect the input CSVs and five generated commands without contacting the model server. The completed run writes individual predictions under `$OUT/ss-grpo/results/` and the aggregate summary to `$OUT/ss-grpo/mixed_eval_summary.json`.

To evaluate a different policy, launch the server with the corresponding checkpoint, keep the served model name `Qwen/Qwen3.5-9B`, and use a distinct run name. [Checkpoint guide](checkpoints.md)

| Seed-42 Qwen3.5-9B with CONCH | Correct / 236 | Micro | Macro |
| --- | ---: | ---: | ---: |
| Untuned | 81 | 34.32% | 35.25% |
| SS-SFT | 100 | 42.37% | 41.88% |
| SS-SFT + GRPO | 108 | 45.76% | 44.77% |

GTEx (48 questions), PANDA (49) and TCGA (57) use balanced accuracy. SlideBench-VQA (50) and Expert-VQA (32) use accuracy. Macro averages the five scores equally. Micro is the total fraction correct. Failed or unparseable responses are scored as incorrect.

To recompute these point estimates, pass the saved run directory. The scorer requires complete case coverage. It checks each task's case IDs against the manifest and rejects missing, unexpected or repeated IDs. You can also pass multiple directories from earlier runs if they use the same policy and together cover all 236 cases.

```bash
python scripts/eval/score_paper_split.py --manifest "$DATA_ROOT/multipathqa/manifest_sft_split.csv" "$OUT/ss-grpo"
```

## Fixed-evidence evaluation

Repeat the MultiPathQA command with `--mode giant_reasoning_only_fixed_evidence --fixed-evidence-k "$K" --max-steps "$((K+1))"` for each of `K=1`, `3`, and `5`. Use a distinct run name for each configuration.

Patches are ranked using the question stem alone. The policy receives evidence in that fixed order and may answer before reaching the maximum budget of `K` patches. If fewer patches are available, later retrieval requests repeat the last available patch.

## Retriever transfer (CONCH → PLIP)

Build a separate cache with `--encoder plip --model vinid/plip`. Repeat the adaptive MultiPathQA evaluation with the same policy checkpoint and these retrieval settings.

- Set `--retrieval-cache-dir` to the PLIP cache root.
- Set `--retrieval-encoder plip`.
- Set `--retrieval-model vinid/plip`.

The PLIP client requires PyTorch, torchvision, and Transformers. The retriever is swapped at inference time, with no additional policy training.

## External CPTAC cohort

Obtain the 240 SlideBench-VQA-CPTAC slides and build a separate CONCH cache for them. Use the same seed-42 policy and 20-step limit. SlideBench is distributed by the dataset authors. [SlideBench dataset](https://huggingface.co/datasets/General-Medical-AI/SlideChat)

```bash
export CPTAC_ROOT=/path/to/cptac/slides
export CPTAC_CACHE=/path/to/cptac-conch-cache
python scripts/eval/eval_slidebench_cptac.py run \
  --source-csv "$DATA_ROOT/cptac/SlideBench-VQA-CPTAC.csv" \
  --wsi-root "$CPTAC_ROOT" --retrieval-cache-dir "$CPTAC_CACHE" \
  --model "$MODEL" --run-name ss-grpo --output-root "$PWD/runs/cptac"
```

Check `slidebench_cptac_summary.json` in the run directory for 240 predictions, four tumor groups of 60, and 129 case prefixes. The untuned, SS-SFT, and SS-SFT + GRPO agents achieve 77, 90, and 89 correct predictions, respectively.

The standard deviation of overall accuracy is estimated using case-level bootstrap resampling (1,000 replicates, seed 42). Each replicate samples case prefixes with replacement and retains all slides associated with each sampled prefix.
