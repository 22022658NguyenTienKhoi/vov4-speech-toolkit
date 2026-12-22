"""Run the upstream Icefall trainer with Tay epoch-end decoding and retention."""

import json
import os
from types import SimpleNamespace

import sentencepiece as spm
import torch

import decode
import train
from asr_datamodule import LibriSpeechAsrDataModule
from icefall.checkpoint import load_checkpoint
from icefall.utils import AttributeDict, store_transcripts, write_error_stats


best = None
save_upstream = train.save_checkpoint
train_epoch_upstream = train.train_one_epoch


def evaluate(params, model, epoch, split):
    config = AttributeDict(params.copy())
    config.decoding_method = "modified_beam_search" if os.environ.get("TAY_GIPFORMER_SEED") else "greedy_search"
    config.beam_size = 4
    config.has_contexts = False
    config.max_sym_per_frame = 1
    config.return_cuts = True
    loader = LibriSpeechAsrDataModule(SimpleNamespace(**config))
    cuts = loader.dev_clean_cuts() if split == "dev" else loader.test_clean_cuts()
    tokenizer = spm.SentencePieceProcessor(model_file=str(params.bpe_model))
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            decoded = decode.decode_dataset(loader.test_dataloaders(cuts), config, model, tokenizer)
    finally:
        model.train(was_training)
    rows, = decoded.values()
    rows.sort()
    expected = 250 if split == "dev" else 528
    assert len(rows) == len({key for key, _, _ in rows}) == expected
    output = params.exp_dir.parent
    stem = output / f"{split}-epoch-{epoch:02d}"
    store_transcripts(stem.with_suffix(".txt"), rows)
    with stem.with_name(stem.name + "-wer.txt").open("w", encoding="utf-8") as f:
        wer = write_error_stats(f, split, rows, enable_log=False)
    with stem.with_name(stem.name + "-cer.txt").open("w", encoding="utf-8") as f:
        cer = write_error_stats(f, split, list(rows), enable_log=False, compute_CER=True)
    report = dict(split=split, epoch=epoch, clips=len(rows), cer=float(cer), wer=float(wer),
                  empty=sum(not hyp for _, _, hyp in rows))
    with (output / "error_rates.jsonl").open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(json.dumps(report) + "\n")
    print("Tay decode", json.dumps(report), flush=True)
    return report


def record_best(params, model, epoch):
    global best
    report = evaluate(params, model, epoch, "dev")
    previous = (best["cer"], best["wer"]) if best else (float("inf"), float("inf"))
    if (report["cer"], report["wer"]) < previous:
        folder = params.exp_dir
        temporary = folder / "best.tmp"
        temporary.unlink(missing_ok=True)
        os.link(folder / f"epoch-{epoch}.pt", temporary)
        temporary.replace(folder / "best.pt")
        (folder / "best.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        best = report


def train_epoch(**kwargs):
    global best
    params = kwargs["params"]
    if os.environ.get("TAY_GIPFORMER_SEED") and params.cur_epoch == 1:
        evaluate(params, kwargs["model"], 0, "dev")
    if best is None and params.cur_epoch == params.start_epoch and params.start_epoch > 1:
        best_file = params.exp_dir / "best.json"
        if best_file.is_file() and (params.exp_dir / "best.pt").is_file():
            best = json.loads(best_file.read_text(encoding="utf-8"))
            assert best["split"] == "dev" and best["epoch"] < params.start_epoch
            print("Retained best dev checkpoint", json.dumps(best), flush=True)
        else:
            record_best(params, kwargs["model"], params.start_epoch - 1)
    train_epoch_upstream(**kwargs)


def save_epoch(**kwargs):
    save_upstream(**kwargs)
    if kwargs["rank"] != 0:
        return
    params, model = kwargs["params"], kwargs["model"]
    epoch = params.cur_epoch
    folder = params.exp_dir
    for name in ("best-train-loss.pt", "best-valid-loss.pt"):
        (folder / name).unlink(missing_ok=True)
    checkpoints = sorted(folder.glob("epoch-*.pt"), key=lambda path: int(path.stem.split("-")[-1]))
    for checkpoint in checkpoints[:-3]:
        checkpoint.unlink()
    assert len(list(folder.glob("epoch-*.pt"))) <= 3
    record_best(params, model, epoch)
    if epoch == params.num_epochs:
        load_checkpoint(folder / "best.pt", model)
        evaluate(params, model, best["epoch"], "test")


if __name__ == "__main__":
    if seed := os.environ.get("TAY_GIPFORMER_SEED"):
        from gipformer_tay import install_initialization

        install_initialization(train, os.path.join(seed, "model.pt"))
    train.train_one_epoch = train_epoch
    train.save_checkpoint = save_epoch
    train.main()
