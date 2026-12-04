# STAGER

**Learning Along the Way: Student-State Supervision for Interactive Gigapixel Pathology Image Reasoning**

[📄 Paper (arXiv)](https://arxiv.org/abs/2612.05599) · [🤗 Models](https://huggingface.co/collections/OLAResearchX/stager)

## Overview

**STAGER** (Student-state Training with Aligned Guidance for Evidence Grounded Reasoning) is a training framework for interactive reasoning over gigapixel whole-slide images (WSIs). As agents acquire visual evidence through their own exploration, they may encounter multimodal states absent from static teacher demonstrations.

- **Student-state supervision.** STAGER provides teacher guidance at student-visited multimodal states, followed by supervised fine-tuning and outcome-based GRPO.
- **Semantic evidence acquisition.** A frozen vision–language retriever retrieves relevant high-resolution tissue patches based on natural-language evidence requests, decoupling evidence acquisition from coordinate prediction.

Across five WSI reasoning tasks, student-state supervision outperforms teacher-trajectory imitation on both 9B and 4B agents in aggregate. STAGER improves Qwen3.5-9B from **35.25% to 44.77% Macro** (seed 42), approaching the untuned Qwen3.5-35B-A3B agent (44.99%) under the same retrieval interface. Gains persist under fixed visual evidence, suggesting improved reasoning over acquired evidence.

## Quickstart

Run STAGER on one local slide to get an answer and a JSON trajectory. The workflow builds a retrieval cache, serves the policy, and runs inference.

**Model weights.** The checkpoint guide shows how to download the base model and the two adapters for the main Qwen3.5-9B result. [STAGER model collection](https://huggingface.co/collections/OLAResearchX/stager) · [Download and merge guide](docs/checkpoints.md)

### 1. Install STAGER and the retriever

Install STAGER using the pinned dependencies and install CONCH in the same environment. Activate that environment in the client terminal for steps 2 and 4. [Environment setup](docs/environment.md)

### 2. Build the retrieval cache

Set `WSI` to a readable OpenSlide file and choose a working directory. Run this before starting the model server if they share a GPU. The command segments tissue, extracts level-0 patches with size and stride 4096, and saves their embeddings for reuse.

```bash
export WSI=/path/to/slide.svs
export WORK="$PWD/runs/quickstart"
export CACHE="$WORK/conch-cache"
mkdir -p "$WORK"
python -m stager.retrieval.preprocess --input "$WSI" --output-dir "$CACHE" \
  --encoder conch --model hf_hub:MahmoodLab/conch --device cuda --batch-size 8
```

### 3. Launch the model server

In a separate terminal, activate the vLLM serving environment. Start the vLLM OpenAI-compatible server and wait for it to report that it is ready.

Set `QWEN_MODEL_PATH` to the merged SS-SFT + GRPO checkpoint or the untuned Qwen3.5-9B snapshot for a baseline run.

```bash
export QWEN_MODEL_PATH=/path/to/merged-ss-grpo
python -m vllm.entrypoints.openai.api_server \
  --model "$QWEN_MODEL_PATH" --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --api-key dummy --trust-remote-code \
  --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 \
  --max-num-seqs 4 --max-model-len 32768 \
  --reasoning-parser qwen3 --no-enable-prefix-caching
```

### 4. Run interactive inference

In the client terminal, use a question appropriate to the tissue on your slide. The client and server both use the registered API name `Qwen/Qwen3.5-9B`.

```bash
export QWEN_BASE_URL=http://127.0.0.1:8000/v1 QWEN_API_KEY=dummy
export QWEN_MAX_TOKENS=4096 QWEN_TEMPERATURE=0 QWEN_SEED=42
export QWEN_USE_RESPONSE_FORMAT=true QWEN_USE_GUIDED_JSON=true
export QWEN_EXTRA_BODY_JSON='{"chat_template_kwargs":{"enable_thinking":false}}'

stager run "$WSI" --question 'Which histological subtype of melanoma is shown in this slide?' \
  --provider qwen --model Qwen/Qwen3.5-9B --mode giant_reasoning_only \
  --coord-mode center_ratio --crop-mode flex_pixel --max-steps 20 \
  --retrieval-cache-dir "$CACHE" --retrieval-encoder conch \
  --retrieval-model hf_hub:MahmoodLab/conch --retrieval-device cpu \
  --output "$WORK/trajectory.json" --json
```

The terminal summary includes the answer, success flag and turn count. The full artifact is saved to `$WORK/trajectory.json`. The policy can answer early. Inspect the saved answer and number of recorded turns with:

```bash
python -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["success"], r["answer"], len(r["turns"]))' "$WORK/trajectory.json"
```

## Datasets

Quickstart accepts any local OpenSlide-compatible WSI. To reproduce the paper, download the benchmark metadata and the corresponding slides from their original sources. Replace `/path/to/...` in the examples with your local directories.

| Dataset | Download source |
| --- | --- |
| MultiPathQA questions and labels | [MultiPathQA on Hugging Face](https://huggingface.co/datasets/tbuckley/MultiPathQA) |
| TCGA slides | [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/) |
| GTEx slides | [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/collections/gtex/) |
| PANDA slides | [Kaggle PANDA Challenge](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/data) |
| SlideBench-VQA-CPTAC questions and labels | [SlideChat on Hugging Face](https://huggingface.co/datasets/General-Medical-AI/SlideChat) |
| CPTAC slides | [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/) |

The repository includes the paper's fixed split IDs. Generate the local metadata CSVs from the pinned upstream release before running training or evaluation. [Dataset preparation and slide layout](docs/data.md)

## Reproduce STAGER

The commands run directly in a compatible Linux GPU environment. On clusters, obtain a GPU allocation with your scheduler and activate the required environment before running the same commands. This package covers STAGER and its evaluation protocols. The external comparison models use their own implementations.

- **Evaluation.** Run the five MultiPathQA tasks on the combined 236-question evaluation split. The guide also includes offline rescoring, fixed evidence, PLIP transfer and CPTAC. [Evaluation guide](docs/evaluation.md)
- **Training.** Collect teacher or student rollouts, construct step-level supervision, train the shared SFT objective, then initialize GRPO from the matching merged SFT model. [Training guide](docs/training.md)

## Acknowledgments

Our implementation builds upon the whole-slide navigation and evaluation code from [GIANT](https://github.com/The-Obstacle-Is-The-Way/gigapixel-goblin). We thank the authors for making their work publicly available.


## Citation
```
@article{wu2026learningwaystudentstatesupervision,
  title = {Learning Along the Way: Student-State Supervision for Interactive Gigapixel Pathology Image Reasoning},
  author = {Yicong Wu and Mingyuan Li and Hans Moen and Shaoxiong Ji},
  year = {2026},
  journal = {arXiv preprint arXiv:2612.05599},
  url = {https://arxiv.org/abs/2612.05599}
}
```
