# Prepare datasets

Set `DATA_ROOT` to a writable directory outside the checkout. These commands create annotation CSVs locally. Set the WSI root and cache paths separately when running evaluation or training.

## MultiPathQA

Download the pinned upstream metadata. The preparation script joins the upstream benchmark IDs to the fixed paper split and reproduces the paper's GTEx prompt formatting. It writes a benchmark CSV, a manifest with 698 `train` and 236 `eval` rows, and `protocol_manifest_eval_236.csv` for evaluation. [Upstream metadata](https://huggingface.co/datasets/tbuckley/MultiPathQA)

```bash
export DATA_ROOT=/path/to/stager-data
hf download tbuckley/MultiPathQA MultiPathQA.csv --repo-type dataset \
  --revision 7c9b99f9d57584541ab4f359354daa8fba1735e0 --local-dir "$DATA_ROOT/upstream"
python scripts/datasets/prepare_multipathqa.py \
  --source-csv "$DATA_ROOT/upstream/MultiPathQA.csv" \
  --output-dir "$DATA_ROOT/multipathqa"
```

Obtain the slide filenames listed in the generated manifest. Put them under one WSI root, either flat or in `tcga/`, `gtex/`, and `panda/` subdirectories. For a layout that works for both evaluation and GRPO, place TCGA slides directly under the root or `tcga/` using the manifest filenames. For GTEx DICOM, keep each slide series together under `gtex/<slide-stem>/`. The [upstream GIANT acquisition guide](https://the-obstacle-is-the-way.github.io/gigapixel-goblin/data/data-acquisition/) has dataset-specific steps. [GDC TCGA slides](https://portal.gdc.cancer.gov/) · [GTEx histology on IDC](https://portal.imaging.datacommons.cancer.gov/collections/gtex/) · [PANDA challenge data](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/data)

For example, verify the TCGA subset locally:

```bash
export WSI_ROOT=/path/to/multipathqa-slides
stager check-data tcga --wsi-root "$WSI_ROOT" --csv-path "$DATA_ROOT/multipathqa/MultiPathQA.csv"
```

## SlideBench-VQA-CPTAC

Download the pinned 240-question annotation file and obtain the corresponding slides from the CPTAC collections. Use the `Slide` column to find each image and save it as `$CPTAC_ROOT/<Slide>.svs`. The evaluation script checks this flat layout when it prepares the benchmark CSV. [SlideChat metadata](https://huggingface.co/datasets/General-Medical-AI/SlideChat) · [TCIA PathDB collections](https://pathdb.cancerimagingarchive.net/collections)

```bash
hf download General-Medical-AI/SlideChat SlideBench-VQA-CPTAC.csv --repo-type dataset \
  --revision aa1aa40b78564b094e3c3305918ec7f7fc1ba5af --local-dir "$DATA_ROOT/cptac"
export CPTAC_ROOT=/path/to/cptac-slides
```

For each cohort, build its own retrieval cache with the preprocessing command in the [quickstart](../README.md). The [evaluation guide](evaluation.md) shows how to pass the resulting paths.
