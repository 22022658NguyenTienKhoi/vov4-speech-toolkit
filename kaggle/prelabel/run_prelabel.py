"""Resumable GipFormer prelabeling on Kaggle, with periodic HF checkpoints."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError

import prelabel_core as core

MODEL_REVISION = 'dd9227dcd8705c13f33bdbe59728d546ab94480f'


def load_model(model_dir, threads, provider):
    import sherpa_onnx
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / 'encoder.onnx'), decoder=str(model_dir / 'decoder.onnx'),
        joiner=str(model_dir / 'joiner.onnx'), tokens=str(model_dir / 'tokens.txt'),
        sample_rate=16000, feature_dim=80, num_threads=threads,
        decoding_method='modified_beam_search', max_active_paths=4, provider=provider,
    )
    def transcribe(arrays):
        streams = []
        for array in arrays:
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, array)
            streams.append(stream)
        recognizer.decode_streams(streams)
        return [stream.result.text.strip() for stream in streams]
    return transcribe


def open_checkpoint(path, settings):
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS settings(config TEXT NOT NULL)')
    encoded = json.dumps(settings, sort_keys=True)
    saved = db.execute('SELECT config FROM settings').fetchone()
    if saved and saved[0] != encoded:
        db.close()
        raise ValueError('Checkpoint settings or input manifest changed. Use a new --run-name/output directory.')
    if not saved:
        db.execute('INSERT INTO settings VALUES (?)', (encoded,))
    db.execute('CREATE TABLE IF NOT EXISTS recording(audio_url TEXT PRIMARY KEY, language_id TEXT NOT NULL, error TEXT, segments TEXT)')
    db.commit()
    return db


def checkpoint(db, output, expected, settings, api, repo, remote_path):
    core.publish(db, output, expected, False)
    summary_path = output / 'summary.json'
    report = json.loads(summary_path.read_text(encoding='utf-8'))
    report.update(run=settings, complete=report['files'] == expected and report['failed'] == 0)
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    # sqlite backup gives a coherent checkpoint even if the source DB uses a journal.
    with closing(sqlite3.connect(output / 'checkpoint.sqlite')) as backup:
        db.backup(backup)
    if api:
        for attempt in range(4):
            try:
                api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=output,
                    path_in_repo=remote_path,
                    allow_patterns=['checkpoint.sqlite', 'segments.jsonl', 'aligned.jsonl', 'summary.json'],
                    commit_message=f"GipFormer {remote_path}: {report['files']}/{expected} recordings")
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * 2**attempt)
        print(f"Saved to HF: {repo}/{remote_path} ({report['files']}/{expected})", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/prelabel'))
    parser.add_argument('--repo', default='zerostratos/vov4-speech-prelabels')
    parser.add_argument('--run-name', default='kaggle-v1')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--provider', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--checkpoint-every', type=int, default=100)
    parser.add_argument('--checkpoint-minutes', type=float, default=10)
    parser.add_argument('--max-hours', type=float, default=9, help='Stop cleanly before the notebook time limit')
    parser.add_argument('--max-recordings', type=int, help='Optional smoke-test limit; does not mark a shard complete')
    parser.add_argument('--no-upload', action='store_true', help='Local smoke test only')
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error('Require 0 <= shard-index < num-shards')
    for field in ('threads', 'batch_size', 'checkpoint_every', 'checkpoint_minutes', 'max_hours'):
        if getattr(args, field) <= 0:
            parser.error(f'{field} must be positive')
    if args.max_recordings is not None and args.max_recordings < 1:
        parser.error('max-recordings must be positive')
    if not args.run_name.replace('-', '').replace('_', '').isalnum():
        parser.error('run-name must contain only letters, numbers, hyphens and underscores')
    manifest = args.dataset / 'metadata_filtered.jsonl'
    all_rows = core.select_recordings(manifest, None)
    rows = all_rows[args.shard_index::args.num_shards]
    if not rows:
        parser.error('This shard is empty')
    if len({r['audio_url'] for r in all_rows}) != len(all_rows):
        raise ValueError('Duplicate recording IDs in manifest')
    # Fail before model loading if a Kaggle input attachment is missing or incomplete.
    for row in rows:
        relative = Path(row['audio_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe audio path in manifest')
        if not (args.dataset / relative).is_file() and not (args.dataset / relative.name).is_file():
            raise FileNotFoundError(relative)
    settings = dict(core.CONFIG, model_revision=MODEL_REVISION, pipeline_version=1,
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    run_name=args.run_name, shard_index=args.shard_index, num_shards=args.num_shards,
                    total_recordings=len(all_rows), decoding_method='modified_beam_search', max_active_paths=4)
    remote_path = f'prelabels/{args.run_name}/shard-{args.shard_index:03d}-of-{args.num_shards:03d}'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    api = None if args.no_upload else HfApi()
    if api:
        # Access failures must stop the run before spending time on inference.
        if not api.repo_info(args.repo, repo_type='dataset').private:
            raise RuntimeError('Expected the existing private VOV4 dataset')
        if not (output / 'segments.sqlite').exists():
            try:
                saved = hf_hub_download(args.repo, f'{remote_path}/checkpoint.sqlite', repo_type='dataset')
            except EntryNotFoundError:
                pass
            else:
                shutil.copyfile(saved, output / 'segments.sqlite')
    started = time.monotonic()
    with closing(open_checkpoint(output / 'segments.sqlite', settings)) as db:
        done = {row[0] for row in db.execute('SELECT audio_url FROM recording WHERE error IS NULL')}
        pending = [row for row in rows if row['audio_url'] not in done]
        # Verify checkpoint upload permissions and persist configuration before inference.
        checkpoint(db, output, len(rows), settings, api, args.repo, remote_path)
        if not pending:
            return
        model_dir = args.model_dir or Path(snapshot_download(core.MODEL, revision=MODEL_REVISION,
            allow_patterns=['encoder.onnx', 'decoder.onnx', 'joiner.onnx', 'tokens.txt']))
        transcribe = load_model(model_dir, args.threads, args.provider)
        last_save = time.monotonic()
        processed = 0
        consecutive_errors = 0
        try:
            for row in pending:
                if time.monotonic() - started > args.max_hours * 3600:
                    print('Time budget reached. Rerun this shard to resume.', flush=True)
                    break
                if args.max_recordings and processed >= args.max_recordings:
                    break
                try:
                    segments = core.process(row, args.dataset, transcribe, args.batch_size)
                    if not segments:
                        raise ValueError('No segments generated')
                    error = None
                    consecutive_errors = 0
                except (ValueError, RuntimeError, OSError, core.subprocess.SubprocessError) as exc:
                    segments, error = [], str(exc)
                    consecutive_errors += 1
                    print(json.dumps({'audio_url': row['audio_url'], 'error': error}), flush=True)
                with db:
                    db.execute('INSERT OR REPLACE INTO recording VALUES (?, ?, ?, ?)',
                               (row['audio_url'], row['language_id'], error, json.dumps(segments, ensure_ascii=False)))
                processed += 1
                if processed % 10 == 0:
                    print(json.dumps({'processed_this_run': processed, 'elapsed_seconds': round(time.monotonic()-started)}), flush=True)
                if processed % args.checkpoint_every == 0 or time.monotonic()-last_save >= args.checkpoint_minutes*60:
                    checkpoint(db, output, len(rows), settings, api, args.repo, remote_path)
                    last_save = time.monotonic()
                if consecutive_errors >= 5:
                    raise RuntimeError('Five consecutive recording failures; saved progress, stopping for inspection')
        finally:
            report = checkpoint(db, output, len(rows), settings, api, args.repo, remote_path)
        print('SHARD COMPLETE' if report['complete'] else 'SHARD INCOMPLETE: rerun to resume/retry', flush=True)


if __name__ == '__main__':
    main()
