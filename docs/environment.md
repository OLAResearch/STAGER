# Environment setup

This document describes the reference environments used for STAGER inference, evaluation, and training. The STAGER client, vLLM policy server, and training stack are maintained in separate environments to avoid dependency conflicts.

The configurations below reflect our experimental setup. Users may adapt the software stack to their own hardware and computing environments.

## STAGER client

On Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root. The release CI uses uv 0.9.18 and checks Python 3.11 and 3.12.

```bash
uv sync --locked --no-dev --python 3.12
source .venv/bin/activate
stager version
stager --help
```

`pyproject.toml` defines the client dependencies, and `uv.lock` pins their resolved versions. The root [Dockerfile](../Dockerfile) also installs this client from the lockfile.

## CONCH and checkpoint merging

For the reference NVIDIA CUDA 12.9 setup, install the following into the client environment after the locked install. Transformers 5.8.0 needs a newer Hugging Face Hub than the client lockfile provides. The GPU install uses the reference Hub and Xet versions and keeps the other client packages constrained to the lockfile. For a different GPU or CUDA stack, select a compatible PyTorch and torchvision build.

```bash
uv export --locked --no-dev --no-emit-project --no-hashes \
  --no-emit-package huggingface-hub --no-emit-package hf-xet \
  --format requirements-txt --output-file .venv/client-constraints.txt
uv pip install --python .venv/bin/python --torch-backend=cu129 \
  --constraint .venv/client-constraints.txt \
  'torch==2.10.0' 'torchvision==0.25.0' \
  'transformers==5.8.0' 'accelerate==1.13.0' 'peft==0.19.1' \
  'huggingface-hub==1.14.0' 'hf-xet==1.5.0' \
  'conch @ git+https://github.com/mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62'
python -c 'import torch, torchvision, conch, peft; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
hf auth login
```

Request access to the CONCH weights with the same Hugging Face account. Run the remaining client commands from the activated environment so they use the GPU packages installed above. [CONCH weights and access](https://huggingface.co/MahmoodLab/CONCH)

Download and merge the paper adapters with the [checkpoint guide](checkpoints.md). Then follow the [single-slide quickstart](../README.md#quickstart) to build a cache and test the complete workflow.

## vLLM policy server

The reference evaluation used one NVIDIA GH200, Python 3.12, vLLM 0.19.1, and a PyTorch 2.10.0 build for CUDA 12.9. In a separate terminal on a CUDA 12.9-compatible machine, create and activate the serving environment. For other hardware, use the matching wheel or image in the [vLLM 0.19.1 installation guide](https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/).

```bash
export STAGER_VLLM_ENV="$HOME/.venvs/stager-vllm"
uv venv --python 3.12 "$STAGER_VLLM_ENV"
uv pip install --python "$STAGER_VLLM_ENV/bin/python" --torch-backend=cu129 'vllm==0.19.1'
source "$STAGER_VLLM_ENV/bin/activate"
python -c 'import torch, vllm; print(vllm.__version__, torch.__version__, torch.version.cuda)'
```

Use the server and client flags from the [quickstart](../README.md#quickstart). Once single-slide inference works, prepare the pinned benchmark inputs and follow the [evaluation guide](evaluation.md).

## Training

Use GPU environments that match the training recipe and your hardware. These are the reference versions for the 9B training workflow.

| Stage | Reference environment |
| --- | --- |
| SFT | NVIDIA GH200, PyTorch 2.13.0 with CUDA 13.0, Transformers 5.16.1, Flash Linear Attention 0.5.2, causal-conv1d 1.7.0 |
| GRPO | 4× NVIDIA GH200, PyTorch 2.13 with CUDA 13.0, Transformers 5.17.0, vLLM 0.29.0, VeRL commit `76e837e0bfcb18b380a66c0ba56ef9f0ac840f09`, FlashAttention 2.8.3, Flash Linear Attention 0.5.2, causal-conv1d 1.7.0 |

Build CUDA extensions for the PyTorch build and GPU architecture used by the workers. The [training guide](training.md) includes an SFT collator dry run and a GRPO launcher dry run to check the inputs and printed configuration before training.
