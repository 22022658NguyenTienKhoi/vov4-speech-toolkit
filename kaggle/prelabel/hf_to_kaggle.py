"""Verify the complete HF audio dataset, then stage/create a private Kaggle copy."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess

from huggingface_hub import HfApi, hf_hub_download


def audio_path(value):
    path = PurePosixPath(value.replace('\\', '/'))
    if path.is_absolute() or len(path.parts) != 2 or path.parts[0] != 'audio' or '..' in path.parts:
        raise ValueError(f'Unexpected audio path: {value}')
    return path.as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='zerostratos/vov4-speech-prelabels')
    parser.add_argument('--kaggle-id', required=True, help='Your Kaggle username/dataset-slug')
    parser.add_argument('--source', type=Path, help='Reuse existing local VOV4 audio instead of downloading')
    parser.add_argument('--stage', type=Path, required=True, help='Dedicated, initially empty staging directory')
    parser.add_argument('--publish', action='store_true', help='Create the private Kaggle dataset after verification')
    parser.add_argument('--version', action='store_true', help='Upload a new version of an existing dataset')
    args = parser.parse_args()
    if len(args.kaggle_id.split('/')) != 2:
        parser.error('--kaggle-id must be owner/slug')
    if args.version and not args.publish:
        parser.error('--version requires --publish')
    api = HfApi()
    revision = api.repo_info(args.repo, repo_type='dataset').sha
    manifest = Path(hf_hub_download(args.repo, 'metadata_filtered.jsonl', repo_type='dataset', revision=revision))
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    expected = [audio_path(row['audio_path']) for row in rows]
    if len(set(expected)) != len(expected) or len({Path(p).name for p in expected}) != len(expected):
        raise ValueError('Duplicate audio paths or basenames in manifest')
    remote = {item.path: item.size for item in api.list_repo_tree(args.repo, repo_type='dataset',
               revision=revision, recursive=True) if hasattr(item, 'size')}
    missing = set(expected) - remote.keys()
    if missing:
        raise RuntimeError(f'HF audio upload is incomplete: {len(missing)} files missing. Retry after it finishes.')
    stage = args.stage.resolve()
    stage.mkdir(parents=True, exist_ok=True)
    allowed = {Path(p).name for p in expected} | {'metadata_filtered.jsonl', 'hf-source.json', 'dataset-metadata.json'}
    unexpected = [p.name for p in stage.iterdir() if p.name not in allowed]
    if unexpected:
        raise ValueError(f'Staging directory contains unrelated files: {unexpected[:5]}')
    for index, relative in enumerate(expected, 1):
        source = args.source / relative if args.source else Path(hf_hub_download(
            args.repo, relative, repo_type='dataset', revision=revision))
        if source.stat().st_size != remote[relative]:
            raise ValueError(f'Local/remote size mismatch: {relative}')
        target = stage / Path(relative).name
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        if target.stat().st_size != remote[relative]:
            raise ValueError(f'Invalid staged file: {target}')
        if index % 100 == 0:
            print(f'Staged {index}/{len(expected)} audio files', flush=True)
    shutil.copyfile(manifest, stage / 'metadata_filtered.jsonl')
    (stage / 'hf-source.json').write_text(json.dumps({
        'repo': args.repo, 'revision': revision, 'audio_files': len(expected),
        'audio_bytes': sum(remote[p] for p in expected), 'layout': 'flat audio basenames',
    }, indent=2) + '\n', encoding='utf-8')
    (stage / 'dataset-metadata.json').write_text(json.dumps({
        'id': args.kaggle_id, 'title': 'VOV4 speech recordings and article transcripts',
        'licenses': [{'name': 'other'}],
        'description': 'VOV4 source recordings and accompanying article text. Source rights remain with VOV4. '
                       f'Copied from https://huggingface.co/datasets/{args.repo} at revision {revision}. '
                       'Audio is stored under its basename; the manifest preserves original audio/ paths.',
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Verified and staged all {len(expected)} recordings in {stage}', flush=True)
    if args.publish:
        if args.version:
            # Refuse to accidentally update a public dataset with private source audio.
            from kaggle.api.kaggle_api_extended import KaggleApi
            kaggle_api = KaggleApi()
            kaggle_api.authenticate()
            if not kaggle_api.dataset_view(args.kaggle_id).is_private:
                raise RuntimeError('Refusing to update a public Kaggle dataset')
        command = ['kaggle', 'datasets', 'version' if args.version else 'create', '-p', str(stage), '-t', '-r', 'skip']
        if args.version:
            command += ['-m', f'Complete VOV4 audio from HF {revision[:12]}']
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
