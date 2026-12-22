# VOV4 speech toolkit

This project provides a local browser app for reviewing short VOV4 audio clips and a Wav2Vec2 CTC training entry point for timestamped labels. The recordings live in the [Hugging Face dataset](https://huggingface.co/datasets/zerostratos/vov4-speech-prelabels).

## Setup

```sh
python -m pip install -r requirements.txt
hf download zerostratos/vov4-speech-prelabels --repo-type dataset --local-dir vov4_dataset
```

Use a Hugging Face account with access to the dataset.

## Labeling

```sh
python vov4_labeler.py --dataset vov4_dataset
```

Open [the labeler](http://127.0.0.1:8766/). Play a clip, adjust the highlighted article words, then save the transcript. The comparison collection shows both models' proposals for the same clips. **Export labels** downloads a JSONL file with each transcript, its source audio path and its start and end times.

## Training

```sh
python train_vov4_ctc.py --dataset vov4_dataset --labels vov4_labels.jsonl --base-model facebook/wav2vec2-xls-r-300m --output checkpoints/vov4-ctc
```

Training splits validation by source recording. Pass `--language` to train on one VOV4 language ID. When using the automatic segment manifest, pass `--min-prelabel-score` explicitly to include model-suggested passages. The score measures text similarity and has limited evidence as a proxy for transcription accuracy.
