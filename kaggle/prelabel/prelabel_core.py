"""VOV4 silence segmentation and article matching, shared with the local pipeline."""
import bisect
import json
import re
import sqlite3
import subprocess
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import zip_longest
from pathlib import Path
import imageio_ffmpeg
import numpy as np

SAMPLE_RATE = 16000
MODEL = "g-group-ai-lab/gipformer1.5-68M-rnnt"
WORD = re.compile(r"[^\W_]+(?:[\u0300-\u036f]+[^\W_]*)*", re.UNICODE)
CONFIG = {
    "model": MODEL, "sample_rate": SAMPLE_RATE, "target_seconds": 18.0,
    "max_seconds": 25.0, "min_seconds": 6.0, "silence_db": -35.0,
    "silence_seconds": 0.25, "min_similarity": 0.72, "min_matched_words": 3,
    "alignment_version": 1,
}
STAT_FIELDS = ("files", "failed", "segments", "nonempty_asr", "aligned_segments", "audio_seconds", "aligned_seconds")
CONFIG.update(target_seconds=4.0, max_seconds=4.95, min_seconds=2.0, rank_passages=True)

def parse_duration(stderr: str) -> float:
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if not match:
        raise RuntimeError("FFmpeg could not determine audio duration")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

def inspect_silences(
    source: Path, silence_db: float, silence_seconds: float
) -> tuple[float, list[float]]:
    """Return duration and candidate cut positions at silence midpoints."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-i",
        str(source),
        "-af",
        f"silencedetect=noise={silence_db}dB:d={silence_seconds}",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    stderr = result.stderr
    duration = parse_duration(stderr)
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", stderr)]
    cuts: list[float] = []
    end_index = 0
    for start in starts:
        while end_index < len(ends) and ends[end_index] < start:
            end_index += 1
        if end_index < len(ends):
            cuts.append((start + ends[end_index]) / 2)
            end_index += 1
    return duration, cuts

def choose_boundaries(
    duration: float,
    candidates: list[float],
    target_seconds: float,
    max_seconds: float,
    min_seconds: float,
) -> list[tuple[float, float]]:
    """Prefer nearby silence cuts while strictly enforcing max duration."""
    boundaries = [0.0]
    cursor = 0.0
    while duration - cursor > max_seconds:
        lower = cursor + min_seconds
        upper = min(cursor + max_seconds, duration)
        target = min(cursor + target_seconds, upper)
        choices = [point for point in candidates if lower <= point <= upper]
        cut = min(choices, key=lambda point: abs(point - target)) if choices else target
        if cut <= cursor + 0.01:
            cut = upper
        boundaries.append(round(cut, 3))
        cursor = cut

    # Avoid a tiny tail by folding it into the preceding segment when possible.
    if duration - cursor < min_seconds and len(boundaries) > 1:
        previous = boundaries[-2]
        if duration - previous <= max_seconds:
            boundaries.pop()
    boundaries.append(round(duration, 3))
    return [
        (boundaries[index], boundaries[index + 1])
        for index in range(len(boundaries) - 1)
        if boundaries[index + 1] - boundaries[index] > 0.05
    ]

def tokenize(text):
    spans = list(WORD.finditer(text))
    words = [unicodedata.normalize("NFKC", span[0]).casefold() for span in spans]
    return words, spans

def align_chunks(predictions, reference):
    words, spans = tokenize(reference)
    hypotheses = [tokenize(text)[0] for text in predictions]
    offsets = [0]
    for hypothesis in hypotheses:
        offsets.append(offsets[-1] + len(hypothesis))
    joined = [word for hypothesis in hypotheses for word in hypothesis]
    anchors = [[] for _ in hypotheses]
    for i, j, count in SequenceMatcher(None, joined, words, autojunk=False).get_matching_blocks():
        for offset in range(count):
            position = i + offset
            index = bisect.bisect_right(offsets, position) - 1
            anchors[index].append((position - offsets[index], j + offset))
    nonempty = [i for i, hits in enumerate(anchors) if hits]
    results = [{
        "aligned_transcript": None, "reference_candidate": None, "alignment_score": None,
        "reference_start_char": None, "reference_end_char": None, "matched_words": 0,
    } for _ in predictions]
    for order, index in enumerate(nonempty):
        hits = anchors[index]
        hypothesis = hypotheses[index]
        first_hyp, first = hits[0]
        last_hyp, last = hits[-1]
        left = (anchors[nonempty[order - 1]][-1][1] + first + 1) // 2 if order else 0
        right = (last + anchors[nonempty[order + 1]][0][1] + 1) // 2 if order + 1 < len(nonempty) else len(words)
        low = max(left, first - min(6, first_hyp + 2))
        high = min(right, last + 1 + min(6, len(hypothesis) - last_hyp + 1))
        if last - first + 1 > 2 * len(hypothesis) + 8:
            continue

        best = None
        for start in range(low, first + 1):
            for end in range(last + 1, high + 1):
                comparison = SequenceMatcher(None, hypothesis, words[start:end], autojunk=False)
                key = (comparison.ratio(), -abs(len(hypothesis) - (end - start)), -start)
                if best is None or key > best[0]:
                    best = (key, start, end, sum(block.size for block in comparison.get_matching_blocks()))
        if best is None:
            continue
        (score, _, _), start, end, matched = best
        start_char, end_char = spans[start].start(), spans[end - 1].end()
        candidate = reference[start_char:end_char]
        accepted = score >= CONFIG["min_similarity"] and matched >= CONFIG["min_matched_words"]
        results[index] = {
            "aligned_transcript": candidate if accepted else None,
            "reference_candidate": candidate,
            "alignment_score": round(score, 4),
            "reference_start_char": start_char,
            "reference_end_char": end_char,
            "matched_words": matched,
        }
    return results

def read_audio(path):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace")[-2000:])
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not len(samples):
        raise ValueError("No decoded audio samples")
    return samples

def process(row, dataset, transcribe, batch_size):
    path = dataset / row["audio_path"]
    if not path.is_file():
        path = dataset / Path(row["audio_path"]).name
    duration, silence = inspect_silences(path, CONFIG["silence_db"], CONFIG["silence_seconds"])
    samples = read_audio(path) if transcribe is not None else None
    if samples is not None:
        duration = len(samples) / SAMPLE_RATE
    bounds = choose_boundaries(
        duration, silence, CONFIG["target_seconds"], CONFIG["max_seconds"], CONFIG["min_seconds"]
    )
    if transcribe is None:
        predictions = [None] * len(bounds)
        matches = [{"aligned_transcript": None}] * len(bounds)
    else:
        chunks = [samples[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)] for start, end in bounds]
        predictions = []
        for offset in range(0, len(chunks), batch_size):
            predictions.extend(transcribe(chunks[offset:offset + batch_size]))
        if len(predictions) != len(bounds):
            raise RuntimeError("ASR result count differs from chunk count")
        matches = align_chunks(predictions, row["transcript"])
        if CONFIG.get("rank_passages"):
            from rank_vov4_passages import rank_passages

            for prediction, match in zip(predictions, matches):
                candidates = rank_passages(prediction, row["transcript"], limit=1)
                best = candidates[0] if candidates else None
                match["best_passage"] = best
                match["fuzzy_score"] = best["fuzzy_score"] if best else None
    return [
        {
            "audio_url": row["audio_url"], "audio_path": row["audio_path"],
            "source_url": row["source_url"], "language_id": row["language_id"],
            "segment_index": i, "start": round(start, 4), "end": round(end, 4),
            "duration": round(end - start, 4), "pseudo_transcript": prediction,
            **match,
        }
        for i, ((start, end), prediction, match) in enumerate(zip(bounds, predictions, matches))
    ]

def select_recordings(path, sample_per_language):
    selected = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row.get("transcript", "").strip() or not 0 < row["duration"] < 600:
                raise ValueError(f"Invalid input in the filtered manifest: {row.get('audio_url')}")
            selected[row["language_id"]].append(row)
    if sample_per_language:
        return [
            item for language in sorted(selected)
            for item in sorted(
                selected[language],
                key=lambda row: (len(row["transcript"]) < 300, abs(row["duration"] - 70), row["audio_url"]),
            )[:sample_per_language]
        ]
    channels = [selected[language] for language in sorted(selected)]
    return [row for group in zip_longest(*channels) for row in group if row is not None]

def publish(db, output, expected, segment_only):
    segments_path = output / "segments.jsonl"
    pending = segments_path.with_suffix(".tmp")
    accepted_path = output / "aligned.jsonl"
    pending_accepted = accepted_path.with_suffix(".tmp")
    by_language = defaultdict(lambda: dict.fromkeys(STAT_FIELDS, 0))
    with (pending.open("w", encoding="utf-8", newline="\n") as stream,
          pending_accepted.open("w", encoding="utf-8", newline="\n") as accepted):
        for lang, error, result in db.execute("SELECT language_id,error,segments FROM recording ORDER BY rowid"):
            summary = by_language[lang]
            if error:
                summary["failed"] += 1
                continue
            summary["files"] += 1
            for segment in json.loads(result):
                line = json.dumps(segment, ensure_ascii=False) + "\n"
                stream.write(line)
                summary["segments"] += 1
                summary["audio_seconds"] += segment["duration"]
                summary["nonempty_asr"] += bool(segment["pseudo_transcript"])
                if segment["aligned_transcript"]:
                    accepted.write(line)
                    summary["aligned_segments"] += 1
                    summary["aligned_seconds"] += segment["duration"]
    pending.replace(segments_path)
    pending_accepted.replace(accepted_path)
    report = {key: round(sum(row[key] for row in by_language.values()), 3) for key in STAT_FIELDS}
    report.update(expected_files=expected, segment_only=segment_only, settings=CONFIG, by_language=dict(by_language))
    pending = output / "summary.tmp"
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(output / "summary.json")
    print(json.dumps({key: value for key, value in report.items() if key not in {"by_language", "settings"}}), flush=True)
