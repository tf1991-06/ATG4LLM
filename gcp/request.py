"""Parse an opt-in, single-file request before a separate job gets id-token permission."""
import json
import os
from pathlib import Path
import re
import subprocess

FILE = 'gcp/request.json'


def git(*args):
    return subprocess.check_output(['git', *args], timeout=20)


def validate(raw, base, policy):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('Duplicate field')
        return obj

    if len(raw) > 1024 or policy not in ('private', 'summary'):
        raise ValueError('Invalid request size or policy')
    d = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    fields = {'base_sha', 'mode', 'gpus', 'zone', 'confirm', 'publish_summary'}
    if type(d) is not dict or set(d) != fields or not re.fullmatch('[0-9a-f]{40}', base):
        raise ValueError('Bad request schema')
    if d['base_sha'] != base or d['mode'] not in ('check', 'run'):
        raise ValueError('Outdated base or invalid mode')
    paid = d['mode'] == 'run'
    if d['confirm'] != ('RUN-ONCE' if paid else ''):
        raise ValueError('Incorrect confirmation')
    if d['gpus'] not in ('1', '2', 'auto') or d['zone'] not in ('us-central1-a', 'us-central1-c'):
        raise ValueError('Unsupported machine')
    publish = d['publish_summary']
    if type(publish) is not bool or (publish and (policy != 'summary' or not paid)):
        raise ValueError('Public results not authorized')
    return dict(mode=d['mode'], gpus=d['gpus'], zone=d['zone'], confirm=d['confirm'],
                publish_summary='true' if publish else 'false')


def main():
    env = os.environ
    policy = env.get('ATG_REQUESTS', '')
    if policy not in ('private', 'summary') or env.get('GITHUB_EVENT_NAME') != 'push':
        return
    if env.get('GITHUB_RUN_ATTEMPT') != '1' or env.get('GITHUB_REF') != 'refs/heads/main':
        return
    if env.get('GITHUB_ACTOR_ID') != '47975273' or env.get('GITHUB_TRIGGERING_ACTOR') != 'tf1991-06':
        return
    event = json.loads(Path(env['GITHUB_EVENT_PATH']).read_text())
    before = event.get('before', '')
    if event.get('forced') or event.get('deleted') or event.get('created'):
        return
    if not re.fullmatch('[0-9a-f]{40}', before) or event.get('after') != env['GITHUB_SHA']:
        return
    if git('rev-list', '--parents', '-1', 'HEAD').decode().split() != [env['GITHUB_SHA'], before]:
        return
    if git('diff', '--name-only', '-z', before, 'HEAD') != FILE.encode() + b'\0':
        return
    if not git('ls-tree', 'HEAD', '--', FILE).startswith(b'100644 blob '):
        return
    values = validate(git('show', 'HEAD:' + FILE), before, policy)
    with open(env['GITHUB_OUTPUT'], 'a') as out:
        for k, v in values.items():
            print(f'{k}={v}', file=out)


if __name__ == '__main__':
    main()
