"""Offline checks for resume integrity, shard coverage, and safe final publication."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import merge_prelabels
import prelabel_core as core
import run_prelabel
from hf_to_kaggle import audio_path


class WorkflowTests(unittest.TestCase):
    def test_silence_cuts_cover_audio_and_obey_maximum(self):
        for duration in (0.1, 4.1, 4.95, 5, 9.99, 31.0, 599.9):
            ranges = core.choose_boundaries(duration, [3.8, 8.1, 12.2, 16.5], 4, 4.95, 2)
            self.assertAlmostEqual(ranges[0][0], 0)
            self.assertAlmostEqual(ranges[-1][1], duration, places=3)
            for index, (start, end) in enumerate(ranges):
                self.assertGreater(end, start)
                self.assertLessEqual(end - start, 4.951)
                if index:
                    self.assertEqual(start, ranges[index - 1][1])

    def test_checkpoint_survives_resume_and_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'segments.sqlite'
            settings = {'manifest': 'one', 'shard': 0}
            with closing(run_prelabel.open_checkpoint(path, settings)) as db:
                db.execute('INSERT INTO recording VALUES (?,?,?,?)', ('url', 'taynung', None, '[]'))
                db.commit()
            with closing(run_prelabel.open_checkpoint(path, settings)) as db:
                self.assertEqual(db.execute('SELECT audio_url FROM recording WHERE error IS NULL').fetchall(), [('url',)])
            with self.assertRaises(ValueError):
                run_prelabel.open_checkpoint(path, {'manifest': 'different', 'shard': 0})

    def test_kaggle_layout_rejects_path_traversal(self):
        self.assertEqual(audio_path('audio/example.opus'), 'audio/example.opus')
        for value in ('../secret', '/audio/file', 'audio/../file', 'other/file'):
            with self.assertRaises(ValueError):
                audio_path(value)

    def run_merge_fixture(self, failure=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'metadata_filtered.jsonl'
            rows = [dict(audio_url=f'url-{i}', source_url=f'page-{i}', audio_path=f'audio/{i}.opus',
                         language_id='taynung', duration=4, transcript='one two three four') for i in range(4)]
            manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            shards = {}
            for index in range(2):
                path = root / f'shard-{index}.sqlite'
                settings = dict(core.CONFIG, manifest_sha256=digest, shard_index=index,
                                num_shards=2, run_name='test')
                with closing(run_prelabel.open_checkpoint(path, settings)) as db:
                    for row in rows[index::2]:
                        if failure == 'missing' and row['audio_url'] == 'url-3':
                            continue
                        segment = dict(row, pseudo_transcript='one two three four', aligned_transcript=None,
                                       start=0, end=4, segment_index=0)
                        error = 'decode error' if failure == 'error' and row['audio_url'] == 'url-3' else None
                        db.execute('INSERT INTO recording VALUES (?,?,?,?)',
                                   (row['audio_url'], row['language_id'], error, json.dumps([segment])))
                    db.commit()
                shards[f'prelabels/test/shard-{index:03d}-of-002/checkpoint.sqlite'] = str(path)

            class FakeApi:
                uploads = []
                def repo_info(self, *args, **kwargs):
                    return type('Info', (), {'sha': 'fixed-revision'})()
                def upload_folder(self, **kwargs):
                    self.uploads.append(kwargs)

            def download(repo, name, **kwargs):
                self.assertEqual(kwargs['revision'], 'fixed-revision')
                return str(manifest) if name == 'metadata_filtered.jsonl' else shards[name]

            argv = ['merge_prelabels.py', '--run-name', 'test', '--num-shards', '2',
                    '--output', str(root / 'merged'), '--upload']
            with patch.object(merge_prelabels, 'HfApi', FakeApi), \
                    patch.object(merge_prelabels, 'hf_hub_download', download), patch.object(sys, 'argv', argv):
                if failure:
                    with self.assertRaises(ValueError):
                        merge_prelabels.main()
                    self.assertEqual(FakeApi.uploads, [])
                else:
                    merge_prelabels.main()
                    summary = json.loads((root / 'merged/summary.json').read_text())
                    self.assertEqual(summary['files'], 4)
                    self.assertTrue(summary['complete'])
                    self.assertEqual(len(FakeApi.uploads), 1)

    def test_complete_merge_uploads_once(self):
        self.run_merge_fixture()

    def test_missing_recording_blocks_final_upload(self):
        self.run_merge_fixture('missing')

    def test_failed_recording_blocks_final_upload(self):
        self.run_merge_fixture('error')


if __name__ == '__main__':
    unittest.main()
