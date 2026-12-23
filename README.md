# VOV4 speech toolkit

This project provides a local browser app for reviewing short VOV4 audio clips and the Kaggle notebooks for Tày ASR. The recordings live in the [Hugging Face dataset](https://huggingface.co/datasets/zerostratos/vov4-speech-prelabels).

## Setup

```sh
python -m pip install -r requirements.txt
hf download zerostratos/vov4-speech-prelabels --repo-type dataset --local-dir vov4_dataset
```

Use a Hugging Face account with access to the dataset.

## Full-dataset prelabeling on Kaggle

The [Kaggle prelabel workflow](kaggle/prelabel/README.md) verifies and copies the complete HF audio dataset to a private Kaggle dataset, runs resumable GipFormer inference on silence-based short segments, matches article passages, and commits checkpoints and final labels back to HF. Start with [the notebook](kaggle/prelabel/run.ipynb); it uses Kaggle Secrets for your HF token.

## Labeling

```sh
python vov4_labeler.py --dataset vov4_dataset
```

Open [the labeler](http://127.0.0.1:8766/). Play a clip, adjust the highlighted article words, then save the transcript. The comparison collection shows both models' proposals for the same clips. **Export labels** downloads a JSONL file with each transcript, its source audio path and its start and end times.

## Tày ASR training on Kaggle

- [GipFormer fine-tuning](kaggle/gipformer-finetune/run.ipynb) initializes from the pinned GipFormer 1.5 68M RNN-T PyTorch checkpoint and adapts its tokenizer to Tày.
- [Tày Zipformer training](kaggle/tay-zipformer/run.ipynb) trains the Icefall Zipformer transducer from scratch.

Enable an NVIDIA T4 GPU and internet access. Attach the Kaggle dataset `qxuanson/tay-asr-zipformer-inputs` or an equivalent bundle with `tay-manifest.json` and the prepared train, dev and test `.bin` and `.jsonl` files. Both notebooks start at epoch 1, and each includes a `kernel-metadata.json` for Kaggle CLI submission. Training outputs are written to `/kaggle/working/tay_icefall`.

The [GipFormer adaptation helper](kaggle/gipformer_tay.py) and [Icefall epoch hooks](kaggle/tay_icefall_epochs.py) are included alongside the notebooks.
