"""Adapt the published Gipformer weights and vocabulary to Tày."""

import json
from pathlib import Path
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFC", text.upper())
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in text).split())


def prepare_tokenizer(original, target, rows):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb

    data = original.read_bytes()
    base = spm.SentencePieceProcessor(model_proto=data)
    assert base.vocab_size() == 2000 and base.piece_to_id("<blk>") == 0
    chars = {char for row in rows["train"] for char in row["text"] if not char.isspace()}
    missing = sorted(char for char in chars if base.unk_id() in base.encode(char))
    proto = pb.ModelProto.FromString(data)
    score = min(piece.score for piece in proto.pieces) - 1
    for char in missing:
        proto.pieces.add(piece=char, score=score, type=pb.ModelProto.SentencePiece.NORMAL)
    proto.trainer_spec.vocab_size = len(proto.pieces)
    target.write_bytes(proto.SerializeToString())
    tokenizer = spm.SentencePieceProcessor(model_file=str(target))
    assert [tokenizer.id_to_piece(i) for i in range(2000)] == [base.id_to_piece(i) for i in range(2000)]
    unknown = {name: sum(ids.count(base.unk_id()) for ids in tokenizer.encode([r["text"] for r in split]))
               for name, split in rows.items()}
    if unknown["train"]:
        raise ValueError(f"Tày training targets still have unknown pieces: {unknown}")
    report = {"base_vocab": 2000, "added_pieces": missing, "unknown_pieces": unknown}
    (target.parent / "vocab_adaptation.json").write_text(json.dumps(report), encoding="utf-8")
    print("Gipformer tokenizer", json.dumps(report), flush=True)


def install_initialization(train, checkpoint):
    import torch

    old = train.load_checkpoint_if_available
    token_parameters = {
        "decoder.embedding.weight",
        "joiner.output_linear.weight", "joiner.output_linear.bias",
        "simple_am_proj.weight", "simple_am_proj.bias",
        "simple_lm_proj.weight", "simple_lm_proj.bias",
        "ctc_output.1.weight", "ctc_output.1.bias",
    }

    def initialize(params, model, model_avg=None, **kwargs):
        if params.start_epoch != 1 or params.start_batch > 0:
            return old(params=params, model=model, model_avg=model_avg, **kwargs)
        weights = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)["model"]
        target = model.state_dict()
        for name in token_parameters:
            weight = weights[name]
            added = target[name].shape[0] - weight.shape[0]
            assert weight.shape[0] == 2000 and added >= 0 and weight.shape[1:] == target[name].shape[1:]
            rows = weight[2:3].expand(added, *weight.shape[1:]).clone()
            if name.endswith(".bias"):
                rows.sub_(5)
            weights[name] = torch.cat((weight, rows))
        model.load_state_dict(weights, strict=True)
        if model_avg is not None:
            model_avg.load_state_dict(weights, strict=True)
        print(f"Loaded all Gipformer PyTorch tensors with strict validation, "
              f"{len(weights)} tensors and vocab {params.vocab_size}", flush=True)
        return None

    train.load_checkpoint_if_available = initialize
