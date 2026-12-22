"""Exercise the no-credential request gate with real local Git objects."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gcp import request


class Requests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        original = Path.cwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, original)
        self.git('init', '-q', '-b', 'main')
        self.git('config', 'user.name', 'Fixture')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('config', 'commit.gpgsign', 'false')
        self.git('commit', '--allow-empty', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD')
        self.spec = dict(base_sha=self.base, mode='run', zone='us-central1-a', gpus='auto',
                         confirm='RUN-ONCE', publish_summary=False)
        self.env = dict(GITHUB_EVENT_NAME='push', GITHUB_RUN_ATTEMPT='1',
                        GITHUB_EVENT_PATH='event', GITHUB_OUTPUT='out', ATG_REQUESTS='private',
                        GITHUB_REF='refs/heads/main', GITHUB_TRIGGERING_ACTOR='tf1991-06',
                        GITHUB_ACTOR_ID='47975273')

    def git(self, *args):
        return subprocess.check_output(['git', *args], text=True).strip()

    def push(self, extra=False):
        Path('gcp').mkdir()
        Path(request.FILE).write_text(json.dumps(self.spec))
        if extra:
            Path('anything').write_text('unauthorized')
        self.git('add', '.')
        self.git('commit', '-qm', 'request')
        self.env['GITHUB_SHA'] = self.git('rev-parse', 'HEAD')
        Path('event').write_text(json.dumps(dict(before=self.base, after=self.env['GITHUB_SHA'])))

    def invoke(self, **kwargs):
        Path('out').unlink(missing_ok=True)
        with patch.dict(os.environ, dict(self.env, **kwargs), clear=False):
            request.main()
        return Path('out').read_text().splitlines() if Path('out').exists() else []

    def test_request_only(self):
        self.push()
        self.assertIn('mode=run', self.invoke())
        self.assertIn('publish_summary=false', self.invoke())
        self.assertEqual(self.invoke(ATG_REQUESTS=''), [])
        self.assertEqual(self.invoke(GITHUB_RUN_ATTEMPT='2'), [])
        self.assertEqual(self.invoke(GITHUB_ACTOR_ID='9999'), [])
        self.assertEqual(self.invoke(GITHUB_REF='refs/heads/next'), [])

    def test_changed_code_is_not_a_request(self):
        self.push(extra=True)
        self.assertEqual(self.invoke(), [])

    def test_check_and_summary_policy(self):
        self.spec.update(mode='check', confirm='')
        self.push()
        self.assertIn('mode=check', self.invoke())
        self.assertIn('confirm=', self.invoke())

    def test_summary_requires_two_opt_ins(self):
        self.spec.update(publish_summary=True)
        self.push()
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertIn('publish_summary=true', self.invoke(ATG_REQUESTS='summary'))

    def test_reject_stale_unconfirmed_or_injected_requests(self):
        for k, v in [('base_sha', '0'*40), ('zone', 'us-central1-a\nmalicious=1'), ('gpus', '4'),
                     ('confirm', ''), ('mode', 'other'), ('publish_summary', 1), ('extra', 1)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                request.validate(json.dumps(dict(self.spec, **{k:v})).encode(), self.base, 'private')
