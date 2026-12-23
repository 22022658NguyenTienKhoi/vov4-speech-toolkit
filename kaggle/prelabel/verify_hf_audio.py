"""Compare local manifest/audio sizes with a fixed Hugging Face dataset revision."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def verify(dataset, repo):
    api = HfApi()
    revision = api.repo_info(repo, repo_type='dataset').sha
    remote = {item.path: item.size for item in api.list_repo_tree(repo, repo_type='dataset',
              revision=revision, recursive=True) if hasattr(item, 'size')}
    local_manifest = dataset / 'metadata_filtered.jsonl'
    rows = [json.loads(line) for line in local_manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    expected = {row['audio_path'].replace('\\', '/') for row in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate audio paths in local manifest')
    missing = sorted(expected - remote.keys())
    mismatched = sorted(name for name in expected & remote.keys()
                        if (dataset / name).stat().st_size != remote[name])
    manifest_equal = False
    if 'metadata_filtered.jsonl' in remote:
        downloaded = Path(hf_hub_download(repo, 'metadata_filtered.jsonl', repo_type='dataset', revision=revision))
        manifest_equal = downloaded.read_bytes() == local_manifest.read_bytes()
    return dict(repo=repo, revision=revision, checked_at=datetime.now(timezone.utc).isoformat(),
                expected_audio=len(expected), uploaded_audio=len(expected & remote.keys()),
                uploaded_audio_bytes=sum(remote[name] for name in expected & remote.keys()),
                missing_audio=missing, size_mismatches=mismatched, metadata_identical=manifest_equal,
                complete=not missing and not mismatched and manifest_equal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--repo', default='zerostratos/vov4-speech-prelabels')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = verify(args.dataset, args.repo)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({**report, 'missing_audio': len(report['missing_audio']),
                      'size_mismatches': len(report['size_mismatches'])}, indent=2))
    raise SystemExit(0 if report['complete'] else 1)


if __name__ == '__main__':
    main()
