"""Fine-tune Wav2Vec2 CTC on timestamped VOV4 labels or selected prelabels."""

import argparse
import json
import random
import subprocess
import unicodedata
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor


RATE = 16000


def examples(path, root, language, cutoff):
    items = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if language and row["language_id"] != language:
                continue
            text = row.get("transcript")
            if not text and cutoff is not None:
                candidate = row.get("best_passage") or {}
                if (candidate.get("fuzzy_score") or 0) >= cutoff:
                    text = candidate.get("text")
            if not text:
                continue
            text = " ".join(unicodedata.normalize("NFC", text).split())
            if not text:
                continue
            if "|" in text:
                raise ValueError("The training transcript contains the tokenizer's reserved | delimiter")
            source = (root / row["audio_path"]).resolve()
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError(f"Invalid audio path: {source}")
            start, end = float(row["start"]), float(row["end"])
            if not 0 <= start < end < float("inf"):
                raise ValueError(f"Invalid timestamps for {source}")
            items[source, start, end] = text
    return [(source, start, end, text) for (source, start, end), text in items.items()]


class ClipDataset(Dataset):
    def __init__(self, rows, vocabulary):
        self.rows = rows
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, start, end, text = self.rows[index]
        result = subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", str(start), "-i", str(path), "-t", str(end - start), "-map", "0:a:0",
            "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1",
        ], capture_output=True, check=True, timeout=30)
        waveform = np.frombuffer(result.stdout, dtype="<f4")
        if not waveform.size:
            raise ValueError(f"Decoded no audio from {path} at {start}")
        labels = [self.vocabulary.get(char, 1) for char in text.replace(" ", "|")]
        return waveform, labels


def collate(batch, extractor):
    audio, targets = zip(*batch)
    inputs = extractor(list(audio), sampling_rate=RATE, padding=True, return_attention_mask=True, return_tensors="pt")
    labels = torch.full((len(batch), max(map(len, targets))), -100, dtype=torch.long)
    for row, target in zip(labels, targets):
        row[:len(target)] = torch.tensor(target)
    return {**inputs, "labels": labels}


def train(args):
    rows = examples(args.labels, args.dataset.resolve(), args.language, args.min_prelabel_score)
    sources = sorted({row[0] for row in rows})
    if len(sources) < 2:
        raise ValueError("Provide labels from at least two recordings for a source-disjoint validation split")
    random.Random(args.seed).shuffle(sources)
    torch.manual_seed(args.seed)
    validation = set(sources[:max(1, round(len(sources) * 0.10))])
    train_rows = [row for row in rows if row[0] not in validation]
    valid_rows = [row for row in rows if row[0] in validation]
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "|": 2}
    for char in sorted({char for _, _, _, text in train_rows for char in text if char != " "}):
        vocabulary[char] = len(vocabulary)
    args.output.mkdir(parents=True, exist_ok=True)
    vocab_path = args.output / "vocab.json"
    vocab_path.write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    extractor = Wav2Vec2FeatureExtractor(sampling_rate=RATE, return_attention_mask=True)
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_path), bos_token=None, eos_token=None)
    processor = Wav2Vec2Processor(feature_extractor=extractor, tokenizer=tokenizer)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = Wav2Vec2ForCTC.from_pretrained(
        args.base_model, vocab_size=len(vocabulary), pad_token_id=0, ignore_mismatched_sizes=True,
        ctc_loss_reduction="mean", ctc_zero_infinity=True,
    ).to(device)
    model.freeze_feature_encoder()
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.lr)
    loaders = {
        "train": DataLoader(ClipDataset(train_rows, vocabulary), batch_size=args.batch_size, shuffle=True,
                            collate_fn=lambda batch: collate(batch, extractor)),
        "validation": DataLoader(ClipDataset(valid_rows, vocabulary), batch_size=args.batch_size,
                                 collate_fn=lambda batch: collate(batch, extractor)),
    }
    for epoch in range(1, args.epochs + 1):
        metrics = {"epoch": epoch}
        for split, loader in loaders.items():
            fitting = split == "train"
            model.train(fitting)
            loss_sum = 0.0
            for batch in loader:
                with torch.set_grad_enabled(fitting):
                    loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite CTC loss during {split}")
                if fitting:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                loss_sum += loss.detach().item() * len(batch["labels"])
            metrics[f"{split}_loss"] = loss_sum / len(loader.dataset)
        print(json.dumps(metrics), flush=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--base-model", required=True, help="Pretrained Wav2Vec2 checkpoint directory or Hub model ID.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", help="Train on a single VOV4 language ID.")
    parser.add_argument("--min-prelabel-score", type=float, help="Also train on proposed passages at or above this score.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=4819)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, and learning rate must be positive")
    if args.min_prelabel_score is not None and not 0 <= args.min_prelabel_score <= 1:
        parser.error("--min-prelabel-score must be between zero and one")
    train(args)
