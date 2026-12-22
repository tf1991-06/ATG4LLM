"""Offline GCE and Storage tests. No credentials, subprocesses, or VM required."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from gcp import controller as c
from test_report import fixture, zip_bytes


class Fake:
    def __init__(self):
        self.quota = 2
        self.used = self.busy = self.fail = False
        self.manifest = self.vm = self.sent = None
        self.posts = self.deletes = 0
        self.data = zip_bytes(fixture())
        self.corrupt = False

    def request(self, host, path):
        if host == c.CRM:
            return b'{"projectNumber":"123456789012"}'
        if host == c.GCS and 'prefix=budget' in path:
            return b'{}'
        raise AssertionError(path)

    def read(self, cfg, name, limit=None):
        if name == c.LOCK:
            return b'{}' if self.used else None
        if name == cfg.prefix + '/status.json':
            if self.fail:
                return b'{"state":"failed"}'
            return json.dumps(dict(state='success', sha256=hashlib.sha256(self.data).hexdigest())).encode()
        if name == cfg.prefix + '/results.zip':
            return b'bad' if self.corrupt else self.data
        raise AssertionError(name)

    def reserve(self, cfg, manifest):
        if self.used:
            raise ValueError('Budget lock')
        self.manifest = manifest
        self.used = True

    def compute(self, path, method='GET', data=None, missing=False):
        if method == 'POST':
            assert self.used and self.vm is None
            self.posts += 1
            self.vm = self.sent = dict(data, status='RUNNING')
            return {'status': 'DONE'}
        if method == 'DELETE':
            assert self.vm is not None
            self.deletes += 1
            self.vm = None
            return {'status': 'DONE'}
        if '/images/family/' in path:
            return dict(status='READY', name=c.FAMILY + '-v20260901')
        if '/aggregated/instances' in path:
            return {'items': {'one': dict(instances=[{}])}} if self.busy else {}
        if '/instances/' in path:
            return self.vm
        if 'fields=quotas' in path:
            return dict(quotas=[dict(metric='NVIDIA_A100_80GB_GPUS', limit=self.quota, usage=0)])
        if 'fields=name' in path:
            return {}
        raise AssertionError(path)


class Controller(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = dict(ATG_PROJECT='atg-sample', ATG_NUMBER='123456789012',
                        ATG_MODE='run', ATG_GPUS='auto', ATG_ZONE='us-central1-c',
                        ATG_CONFIRM='RUN-ONCE', GITHUB_REPOSITORY_ID='1505498751',
                        GITHUB_REPOSITORY_OWNER_ID='47975273', GITHUB_ACTOR_ID='47975273',
                        GITHUB_TRIGGERING_ACTOR='tf1991-06', GITHUB_EVENT_NAME='workflow_dispatch',
                        GITHUB_REF='refs/heads/main', GITHUB_RUN_ID='100', GITHUB_RUN_ATTEMPT='1',
                        GITHUB_SHA='b'*40, RUNNER_TEMP=tmp.name,
                        GITHUB_WORKFLOW_REF='tf1991-06/ATG4LLM/.github/workflows/atg-gcp.yml@refs/heads/main')
        self.api = Fake()
        self.cfg = c.Config(self.env)

    def test_boot_and_payload(self):
        for name in ('setup.sh', 'boot.sh', 'worker/gpu_env.sh'):
            script = (c.HERE / name).read_text().split("<<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
            compile(script, name, 'exec')
        p = c.package()
        payload = base64.b64decode(p['atg-payload'], validate=True)
        self.assertEqual(hashlib.sha256(payload).hexdigest(), p['atg-sha256'])
        with ZipFile(io.BytesIO(payload)) as zipfile:
            self.assertEqual(set(zipfile.namelist()), set(c.WORKER))
            self.assertEqual(len(c.WORKER), 28)
            self.assertIsNone(zipfile.testzip())

    def test_no_arbitrary_inputs(self):
        for k in ('ATG_PROJECT', 'ATG_NUMBER', 'ATG_GPUS', 'ATG_ZONE', 'ATG_CONFIRM',
                  'GITHUB_EVENT_NAME', 'GITHUB_ACTOR_ID', 'GITHUB_REPOSITORY_ID',
                  'GITHUB_TRIGGERING_ACTOR', 'GITHUB_REF', 'GITHUB_WORKFLOW_REF'):
            with self.subTest(k=k), self.assertRaises(ValueError):
                c.Config(dict(self.env, **{k: 'INVALID'}))

    def test_check_is_read_only(self):
        c.execute(self.api, c.Config(dict(self.env, ATG_MODE='check', ATG_CONFIRM='')))
        self.assertFalse(self.api.used)
        self.assertEqual(self.api.posts + self.api.deletes, 0)

    def test_no_quota_or_existing_vm(self):
        for self.api.quota, self.api.busy in [(0, False), (2, True)]:
            with self.assertRaises(ValueError):
                c.execute(self.api, self.cfg)
            self.assertFalse(self.api.used)

    def test_one_reservation_per_project(self):
        with patch.object(c.API, 'request') as send:
            c.API().reserve(self.cfg, {'test': 1})
            self.assertIn('ifGenerationMatch=0', send.call_args.args[1])
        c.execute(self.api, self.cfg)
        self.assertEqual(self.api.sent['scheduling']['maxRunDuration']['seconds'], '10800')
        self.assertEqual(self.api.sent['scheduling']['instanceTerminationAction'], 'DELETE')
        self.assertTrue(self.api.sent['disks'][0]['autoDelete'])
        self.assertTrue(self.api.sent['machineType'].endswith('a2-ultragpu-2g'))
        self.assertEqual(self.api.posts, 1)
        self.assertEqual(self.api.deletes, 1)
        self.assertFalse((self.cfg.temp / 'atg-public').exists())
        with self.assertRaisesRegex(ValueError, 'already reserved'):
            c.execute(self.api, c.Config(dict(self.env, GITHUB_RUN_ATTEMPT='2')))
        self.assertEqual(self.api.posts, 1)

    def test_one_gpu_and_optional_summary(self):
        self.api.quota = 1
        cfg = c.Config(dict(self.env, ATG_PUBLIC='true'))
        c.execute(self.api, cfg)
        self.assertTrue(self.api.sent['machineType'].endswith('a2-ultragpu-1g'))
        self.assertEqual(len(list(cfg.public.glob('*.csv'))), 5)

    def test_failures_clean_up_and_keep_reservation(self):
        for prop in ('fail', 'corrupt'):
            api = Fake()
            setattr(api, prop, True)
            with self.assertRaises(ValueError):
                c.execute(api, self.cfg)
            self.assertEqual(api.deletes, 1)
            self.assertTrue(api.used)
            c.cleanup(api, self.cfg)
            self.assertEqual(api.deletes, 1)

    def test_never_delete_unowned_vm(self):
        self.cfg.marker.write_text('b'*32)
        self.api.vm = {'labels': {'atg-owner': 'a'*32, 'atg-run': self.cfg.run}}
        with self.assertRaisesRegex(ValueError, 'ownership'):
            c.cleanup(self.api, self.cfg)
        self.assertEqual(self.api.deletes, 0)
