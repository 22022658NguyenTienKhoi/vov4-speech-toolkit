# HF audio → Kaggle dataset → GipFormer prelabels → HF

These scripts use the same GipFormer 1.5 68M RNN-T, silence cuts and article-passage matching as the local VOV4 pipeline. Model revision is pinned to `dd9227dcd8705c13f33bdbe59728d546ab94480f`. The target segment length is 4 seconds, with a 4.95-second maximum. Original audio is stored once; labels reference its path and start/end times.

## 1. Store all audio as a private Kaggle dataset

Run this on a machine with enough disk space and configured HF/Kaggle credentials. The script checks a fixed HF revision against every recording in the manifest and **refuses to copy an incomplete HF upload**.

```sh
python -m pip install huggingface-hub kaggle
python kaggle/prelabel/hf_to_kaggle.py --kaggle-id YOUR_USERNAME/vov4-speech-audio --source ../vov4_dataset --stage ../vov4_kaggle_stage --publish
```

`--source` reuses local audio with hardlinks when staging on the same drive. Omit it to download audio from HF. No audio conversion is performed. Kaggle stores the files flat to avoid an extra 52 GB archive; the runner understands both this layout and the original `audio/` layout. The staging directory must be dedicated to this dataset. Do not modify staged audio, as hardlinks share the original file contents.

Without `--publish`, this only prepares the upload. Add `--version` to update an existing **private** dataset. Creation defaults to private. It preserves source attribution and uses Kaggle's `other` license entry, without assigning an open license to VOV4 recordings. Kaggle dataset processing must finish before you attach it to a notebook.

## 2. Prelabel on Kaggle

Import [run.ipynb](run.ipynb), attach your new dataset and enable internet. Add an `HF_TOKEN` Kaggle Secret with read/write access to `zerostratos/vov4-speech-prelabels`, then grant the notebook access to that secret. No tokens belong in notebook source or outputs.

Set `DATASET_ROOT` to the attached dataset directory. Run with `SHARD_INDEX=0`, then 1, 2 and 3; `NUM_SHARDS=4` must remain unchanged across the run. These are four disjoint deterministic subsets of the complete manifest, with languages interleaved. You can use separate notebook copies, but **never run two writers for the same shard simultaneously**.

The supplied notebook uses the CPU Sherpa-ONNX build, matching local inference. A GPU is not required and enabling a Kaggle GPU alone does not accelerate this build. `--provider cuda` is available only if you separately install a CUDA-enabled Sherpa-ONNX build compatible with the notebook runtime.

The runner saves a consistent SQLite checkpoint, JSONL segments and a summary to `prelabels/kaggle-v1/shard-NNN-of-004/` on HF every 100 recordings or 10 minutes, whichever comes first (checked between recordings). It stops after a 9-hour processing budget and uploads the final checkpoint. Configure that budget below your notebook session limit, leaving time for uploads. Rerun the **same shard** to restore HF progress, skip completed recordings and retry errors. A forced termination can lose work since the last successful HF checkpoint; ordinary exits save in `finally`. Failed uploads stop the run rather than silently losing remote progress. Kaggle also retains files in `/kaggle/working` when a version completes successfully.

Each shard is marked `complete` only when every assigned recording succeeds. Checkpoint compatibility checks reject changed manifests, models, shard counts or segmentation settings. For intentionally different settings, choose a new run name and output directory.

The matching score is a retrieval heuristic, not a calibrated correctness probability. Outputs preserve `pseudo_transcript`, `best_passage`, `fuzzy_score`, article character offsets and the original monotonic alignment fields. The labeler review band remains **0.30 ≤ fuzzy_score < 0.75**; higher scores still are not verified human labels.

## 3. Publish one complete label manifest

After all four shards finish, enable the notebook's merge cell or run:

```sh
python kaggle/prelabel/merge_prelabels.py --num-shards 4 --output merged --upload
```

The merger pins an HF revision, validates that all shard configurations match and that every source recording appears exactly once with no failures, then commits `prelabels/segments.jsonl`, `prelabels/aligned.jsonl` and `prelabels/summary.json` to HF. It refuses incomplete shards. Intermediate shard checkpoints remain available for recovery.

## Local verification

```sh
python -m pip install -r kaggle/prelabel/requirements.txt
python kaggle/prelabel/run_prelabel.py --dataset ../vov4_dataset --model-dir ../benchmark_models/gipformer --output smoke_prelabel --num-shards 4 --shard-index 0 --max-recordings 1 --no-upload
```

This exercises actual inference and matching without publishing. Repeating it skips the successful recording and processes the next one. The smoke-test limit does not mark an incomplete shard complete.

References: [GipFormer model](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt), [Kaggle dataset metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md), [Hugging Face uploads](https://huggingface.co/docs/huggingface_hub/guides/upload).
