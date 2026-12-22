"""Serve the local VOV4 audio labeling workspace."""

import argparse
import csv
import json
import re
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from imageio_ffmpeg import get_ffmpeg_exe


UI = Path(__file__).resolve().with_name("vov4_labeler")
LANGUAGES = {
    "bahnar": "Bahnar", "cham": "Chăm", "cotu": "Cơ Tu", "dao": "Dao",
    "ede": "Ê Đê", "jarai": "Jarai", "kho": "K’Ho", "mnong": "M’nông",
    "mong": "Mông", "taynung": "Tày–Nùng", "thai": "Thái", "xodang": "Xơ Đăng",
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def inside_file(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(value)
    return path


def context_words(text, start, end):
    positions = list(re.finditer(r"\S+", text))
    words = [match[0] for match in positions]
    matches = [i for i, match in enumerate(positions) if match.start() < end and match.end() > start]
    return words, [matches[0], matches[-1] + 1] if matches else [0, 0]


def load_clips(root):
    records = list(read_jsonl(root / "metadata_filtered.jsonl"))
    by_audio = {row["audio_url"]: row for row in records}
    by_source = {row["source_url"]: row for row in records}
    clips = {}
    with (root / "test" / "transcripts.tsv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            reference = by_source[row["source_url"]]
            candidate = row["vov4_match_candidate"]
            start = reference["transcript"].find(candidate) if candidate else -1
            clip_id = "test-" + Path(row["file"]).stem
            clips[clip_id] = {
                "id": clip_id, "name": row["file"], "collection": "test",
                "language_id": row["language_id"], "source_url": row["source_url"],
                "audio_url": reference["audio_url"], "audio_path": reference["audio_path"],
                "start": float(row["start_s"]), "end": float(row["end_s"]),
                "score": float(row["fuzzy_score"]) if row["fuzzy_score"] else None,
                "pseudo_transcript": row["gipformer_text"], "reference": reference["transcript"],
                "match": (start, start + len(candidate)) if start >= 0 else None,
                "test_file": row["file"],
            }
    for row in read_jsonl(root / "alignment_pilot" / "sub5sec_comparison.jsonl"):
        reference = by_audio[row["audio_url"]]
        best = next(iter(row["top_passages"]), None)
        clip_id = f"pilot-{Path(row['audio_path']).stem}-{row['segment_index']}"
        clips[clip_id] = {
            "id": clip_id, "name": f"Clip {row['segment_index'] + 1:02d}", "collection": "pilot",
            "language_id": row["language_id"], "source_url": row["source_url"],
            "audio_url": row["audio_url"], "audio_path": row["audio_path"],
            "start": row["start"], "end": row["end"], "score": best["fuzzy_score"] if best else None,
            "pseudo_transcript": row["pseudo_transcript"], "reference": reference["transcript"],
            "match": (best["reference_start_char"], best["reference_end_char"]) if best else None,
        }
    comparison = root / "chamic_asr_comparison" / "clips.jsonl"
    if comparison.is_file():
        by_path = {row["audio_path"]: row for row in records}
        for index, row in enumerate(read_jsonl(comparison), 1):
            reference = by_path[row["audio_path"]]
            models = {name: row[name] for name in ("gipformer", "scicom")}
            preferred = max(models, key=lambda name: (models[name]["best"] or {}).get("fuzzy_score", -1))
            best = models[preferred]["best"]
            clip_id = f"compare-{Path(row['audio_path']).stem}-{round(row['start'] * 1000)}"
            original = clips.get(row.get("id"), {})
            clips[clip_id] = {
                "id": clip_id, "name": f"Clip {index:03d}", "collection": "comparison",
                "language_id": row["language_id"], "source_url": row["source_url"],
                "audio_url": reference["audio_url"], "audio_path": row["audio_path"],
                "start": row["start"], "end": row["end"],
                "score": best["fuzzy_score"] if best else None,
                "pseudo_transcript": models[preferred]["hypothesis"], "reference": reference["transcript"],
                "match": (best["reference_start_char"], best["reference_end_char"]) if best else None,
                "models": models, "preferred_model": preferred,
                "human_transcript": row.get("human_transcript"),
            }
            if "test_file" in original:
                clips[clip_id]["test_file"] = original["test_file"]
    return clips


class Workspace:
    def __init__(self, root, labels):
        self.root = root
        self.labels = labels
        self.clips = load_clips(root)
        self.labels.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.labels)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS label(
                    id TEXT PRIMARY KEY, status TEXT NOT NULL, text TEXT NOT NULL,
                    word_start INTEGER, word_end INTEGER, updated_at TEXT NOT NULL
                )
            """)

    def list_clips(self):
        with closing(sqlite3.connect(self.labels)) as db:
            statuses = dict(db.execute("SELECT id,status FROM label"))
        return [
            {**{k: row[k] for k in ("id", "name", "collection", "language_id", "start", "end", "score")},
             "language": LANGUAGES.get(row["language_id"], row["language_id"]),
             "status": statuses.get(row["id"], "pending")}
            for row in self.clips.values()
        ]

    def clip(self, clip_id):
        row = self.clips[clip_id]
        words, selection = context_words(row["reference"], *(row["match"] or (0, 0)))
        with closing(sqlite3.connect(self.labels)) as db:
            saved = db.execute(
                "SELECT status,text,word_start,word_end,updated_at FROM label WHERE id=?", (clip_id,)
            ).fetchone()
        label = dict(zip(("status", "text", "word_start", "word_end", "updated_at"), saved)) if saved else None
        result = {
            **{k: row[k] for k in ("id", "name", "collection", "language_id", "start", "end",
                                   "score", "pseudo_transcript", "source_url")},
            "language": LANGUAGES.get(row["language_id"], row["language_id"]),
            "words": words, "selection": selection, "has_match": row["match"] is not None, "label": label,
        }
        if "models" in row:
            models = {}
            for name, model in row["models"].items():
                best = model["best"]
                bounds = None
                if best is not None:
                    _, bounds = context_words(row["reference"], best["reference_start_char"], best["reference_end_char"])
                models[name] = {
                    "hypothesis": model["hypothesis"], "selection": bounds,
                    "passage": best["text"] if best else None,
                    "score": best["fuzzy_score"] if best else None,
                    "exact_score": best["exact_word_similarity"] if best else None,
                }
            result.update(models=models, preferred_model=row["preferred_model"], human_transcript=row["human_transcript"])
        return result

    @lru_cache(maxsize=32)
    def audio(self, clip_id):
        row = self.clips[clip_id]
        if "test_file" in row:
            return inside_file(self.root / "test", row["test_file"]).read_bytes()
        source = inside_file(self.root, row["audio_path"])
        result = subprocess.run([
            get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", str(row["start"]), "-i", str(source), "-t", str(row["end"] - row["start"]),
            "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-c:a", "libmp3lame",
            "-b:a", "64k", "-f", "mp3", "pipe:1",
        ], capture_output=True, check=True, timeout=20)
        return result.stdout

    def save(self, clip_id, payload):
        row = self.clips[clip_id]
        status = payload.get("status")
        value = payload.get("text", "")
        start, end = payload.get("word_start"), payload.get("word_end")
        if status not in {"labeled", "skipped"} or not isinstance(value, str):
            raise ValueError("Invalid label")
        value = value.strip()
        if status == "labeled" and not value:
            raise ValueError("Enter the words you hear before saving")
        if len(value) > 10000:
            raise ValueError("Label is too long")
        words, _ = context_words(row["reference"], 0, 0)
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(words):
            raise ValueError("Invalid word boundaries")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(sqlite3.connect(self.labels)) as db, db:
            db.execute("INSERT OR REPLACE INTO label VALUES (?, ?, ?, ?, ?, ?)",
                       (clip_id, status, value, start, end, now))
        return {"status": status, "text": value, "word_start": start, "word_end": end, "updated_at": now}

    def export(self):
        with closing(sqlite3.connect(self.labels)) as db:
            for clip_id, value, word_start, word_end, updated in db.execute(
                "SELECT id,text,word_start,word_end,updated_at FROM label WHERE status='labeled' ORDER BY updated_at,id"
            ):
                if clip_id in self.clips:
                    row = self.clips[clip_id]
                    yield {
                        "id": clip_id, "audio_url": row["audio_url"], "audio_path": row["audio_path"],
                        "source_url": row["source_url"], "language_id": row["language_id"],
                        "start": row["start"], "end": row["end"], "transcript": value,
                        "source_word_start": word_start, "source_word_end": word_end, "updated_at": updated,
                    }


class LabelHandler(BaseHTTPRequestHandler):
    def reply(self, content, mime, status=200, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def json_reply(self, value, status=200):
        self.reply(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status,
                   {"Cache-Control": "no-store"})

    def serve_audio(self, clip_id):
        data = self.server.workspace.audio(clip_id)
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=600"}
        byte_range = self.headers.get("Range")
        if not byte_range:
            self.reply(data, "audio/mpeg", headers=headers)
            return
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
        if match and any(match.groups()):
            if match[1]:
                start = int(match[1])
                end = min(int(match[2]), len(data) - 1) if match[2] else len(data) - 1
            else:
                start = max(0, len(data) - int(match[2]))
                end = len(data) - 1
            if start <= end:
                headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
                self.reply(data[start:end + 1], "audio/mpeg", 206, headers)
                return
        self.reply(b"", "audio/mpeg", 416, {"Content-Range": f"bytes */{len(data)}"})

    def do_GET(self):
        path = urlsplit(self.path).path
        workspace = self.server.workspace
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                  "/style.css": ("style.css", "text/css")}
        try:
            if path in assets:
                file, mime = assets[path]
                self.reply((UI / file).read_bytes(), mime + "; charset=utf-8")
            elif path == "/api/clips":
                self.json_reply(workspace.list_clips())
            elif path.startswith("/api/clip/"):
                self.json_reply(workspace.clip(path.removeprefix("/api/clip/")))
            elif path.startswith("/audio/"):
                self.serve_audio(path.removeprefix("/audio/"))
            elif path == "/labels.jsonl":
                results = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in workspace.export())
                self.reply(results.encode(), "application/x-ndjson; charset=utf-8", headers={
                    "Content-Disposition": 'attachment; filename="vov4_labels.jsonl"', "Cache-Control": "no-store",
                })
            else:
                self.json_reply({"error": "Not found"}, 404)
        except (KeyError, FileNotFoundError):
            self.json_reply({"error": "Clip not found"}, 404)
        except (subprocess.SubprocessError, OSError) as exc:
            if not isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                self.json_reply({"error": "Unable to serve the clip"}, 500)

    do_HEAD = do_GET

    def do_POST(self):
        path = urlsplit(self.path).path
        if not path.startswith("/api/label/"):
            self.json_reply({"error": "Not found"}, 404)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a JSON label")
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("Invalid label size")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a label object")
            self.json_reply(self.server.workspace.save(path.removeprefix("/api/label/"), payload))
        except KeyError:
            self.json_reply({"error": "Clip not found"}, 404)
        except ValueError as exc:
            self.json_reply({"error": str(exc)}, 400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("vov4_dataset"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    root = args.dataset.resolve()
    with ThreadingHTTPServer(("127.0.0.1", args.port), LabelHandler) as server:
        server.workspace = Workspace(root, args.labels or root / "labeler" / "labels.sqlite")
        print(f"VOV4 Labeler: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
