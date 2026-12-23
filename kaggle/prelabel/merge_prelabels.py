"""Validate every completed Kaggle shard, then publish canonical HF prelabels."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from huggingface_hub import HfApi, hf_hub_download
import prelabel_core as core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='zerostratos/vov4-speech-prelabels')
    parser.add_argument('--run-name', default='kaggle-v1')
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/merged'))
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    if args.num_shards < 1:
        parser.error('num-shards must be positive')
    api = HfApi()
    revision = api.repo_info(args.repo, repo_type='dataset').sha
    manifest = Path(hf_hub_download(args.repo, 'metadata_filtered.jsonl', repo_type='dataset', revision=revision))
    rows = core.select_recordings(manifest, None)
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    # A fresh aggregate is constructed each time; no partial aggregate is published.
    with closing(sqlite3.connect(':memory:')) as merged:
        merged.execute('CREATE TABLE recording(audio_url TEXT PRIMARY KEY, language_id TEXT NOT NULL, error TEXT, segments TEXT)')
        common = None
        for index in range(args.num_shards):
            prefix = f'prelabels/{args.run_name}/shard-{index:03d}-of-{args.num_shards:03d}'
            path = Path(hf_hub_download(args.repo, f'{prefix}/checkpoint.sqlite', repo_type='dataset', revision=revision))
            with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as source:
                config = json.loads(source.execute('SELECT config FROM settings').fetchone()[0])
                if (config['manifest_sha256'] != fingerprint or config['num_shards'] != args.num_shards
                        or config['shard_index'] != index or config['run_name'] != args.run_name):
                    raise ValueError(f'Shard configuration mismatch: {prefix}')
                comparable = {key: value for key, value in config.items() if key != 'shard_index'}
                if common is not None and comparable != common:
                    raise ValueError('Shards use different model/segmentation settings')
                common = comparable
                expected = {row['audio_url']: row for row in rows[index::args.num_shards]}
                actual = set()
                for record in source.execute('SELECT audio_url,language_id,error,segments FROM recording'):
                    url, language, error, encoded = record
                    if url not in expected or error is not None or language != expected[url]['language_id']:
                        raise ValueError(f'Invalid or failed recording in {prefix}: {url}')
                    segments = json.loads(encoded)
                    if not segments or any(s['audio_url'] != url or s['language_id'] != language for s in segments):
                        raise ValueError(f'Invalid segment ownership in {prefix}')
                    merged.execute('INSERT INTO recording VALUES (?,?,?,?)', record)
                    actual.add(url)
                if actual != expected.keys():
                    raise ValueError(f'Incomplete shard {index}: {len(actual)}/{len(expected)} recordings')
        if merged.execute('SELECT COUNT(*) FROM recording').fetchone()[0] != len(rows):
            raise ValueError('Combined coverage differs from the manifest')
        core.CONFIG.update({key: value for key, value in common.items() if key in core.CONFIG})
        core.publish(merged, args.output, len(rows), False)
    summary_path = args.output / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    summary.update(complete=True, run=common, source_hf_revision=revision)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.upload:
        api.upload_folder(repo_id=args.repo, repo_type='dataset', folder_path=args.output,
                          path_in_repo='prelabels', allow_patterns=['segments.jsonl', 'aligned.jsonl', 'summary.json'],
                          commit_message=f'Publish complete GipFormer prelabels: {len(rows)} recordings')
    print(f'Validated all {len(rows)} recordings; canonical prelabels ' + ('uploaded.' if args.upload else 'saved locally.'))


if __name__ == '__main__':
    main()
