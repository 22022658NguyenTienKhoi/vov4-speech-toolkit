"""Rank distinct transcript passages for cached VOV4 pseudo-transcripts."""

import argparse
import json
import math
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from prelabel_core import tokenize


def fold(word):
    return "".join(
        char for char in unicodedata.normalize("NFKD", word.replace("đ", "d"))
        if not unicodedata.category(char).startswith("M")
    )


@lru_cache(maxsize=65536)
def substitution(first, second):
    if first == second:
        return 0
    ratio = SequenceMatcher(None, first, second, autojunk=False).ratio()
    return round(100 * (1 - 0.75 * ratio)) if ratio >= 0.55 else 100


def rank_passages(prediction, reference, limit=3):
    query, _ = tokenize(prediction)
    words, spans = tokenize(reference)
    if len(query) < 3 or len(words) < 3:
        return []
    terms = [fold(word) for word in query]
    article = [fold(word) for word in words]
    # Free leading and trailing reference words make this a substring search.
    previous_cost = [0] * (len(article) + 1)
    previous_start = list(range(len(article) + 1))
    for row, term in enumerate(terms, 1):
        costs = [row * 100]
        starts = [0]
        for end, word in enumerate(article, 1):
            cost = previous_cost[end - 1] + substitution(term, word)
            start = previous_start[end - 1]
            if previous_cost[end] + 100 < cost:
                cost, start = previous_cost[end] + 100, previous_start[end]
            if costs[-1] + 100 < cost:
                cost, start = costs[-1] + 100, starts[-1]
            costs.append(cost)
            starts.append(start)
        previous_cost, previous_start = costs, starts

    candidates = []
    for end, (start, cost) in enumerate(zip(previous_start, previous_cost)):
        length = end - start
        if length < max(3, math.ceil(0.5 * len(query))) or length > 2 * len(query):
            continue
        score = 1 - cost / (100 * max(len(query), length))
        if score > 0:
            candidates.append((score, start, end))
    candidates.sort(key=lambda item: (-item[0], abs(item[2] - item[1] - len(query)), item[1]))
    results = []
    chosen = []
    for score, start, end in candidates:
        if any(max(0, min(end, b) - max(start, a)) > 0.5 * min(end - start, b - a) for a, b in chosen):
            continue
        chosen.append((start, end))
        start_char, end_char = spans[start].start(), spans[end - 1].end()
        exact = SequenceMatcher(None, query, words[start:end], autojunk=False).ratio()
        results.append({
            "rank": len(results) + 1,
            "fuzzy_score": round(score, 4),
            "exact_word_similarity": round(exact, 4),
            "reference_start_char": start_char,
            "reference_end_char": end_char,
            "text": reference[start_char:end_char],
        })
        if len(results) == limit:
            break
    return results


def run(args):
    catalog = {}
    with args.manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            catalog[(row["audio_url"], row["source_url"])] = row["transcript"]
    saved = args.output.with_suffix(".tmp")
    counts = [0] * 4
    with args.segments.open(encoding="utf-8") as source, saved.open("w", encoding="utf-8", newline="\n") as output:
        for line in source:
            item = json.loads(line)
            reference = catalog[(item["audio_url"], item["source_url"])]
            ranks = rank_passages(item["pseudo_transcript"] or "", reference)
            counts[len(ranks)] += 1
            item["top_passages"] = ranks
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
    saved.replace(args.output)
    print(json.dumps({"chunks": sum(counts), "chunks_by_number_of_candidates": counts}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("vov4_dataset/metadata_filtered.jsonl"))
    parser.add_argument("--segments", type=Path, default=Path("vov4_dataset/alignment_pilot/segments.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("vov4_dataset/alignment_pilot/top3_passages.jsonl"))
    run(parser.parse_args())
