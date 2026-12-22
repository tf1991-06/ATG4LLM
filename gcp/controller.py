"""Run the fixed ATG comparison once. All cloud calls use the runner's federated identity."""
import base64
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import quote, urlencode
import uuid
import zipfile

if __package__:
    from . import report
else:
    import report

HERE = Path(__file__).resolve().parent
SIZES = ('0.8', '2', '4', '9')
WORKER = """PLAN.md PLAN.sha256 ORIGINAL_PLAN.md run_cuda.py solver_cuda.py generic_block.py
gpublock.py tri_geom.py score_probes.py compare.py validate_sizes.py stats_sizes.py
public_inputs.py split.json corpora.json fetch_size.py export_partial.py gpu_env.sh
cloud_worker.sh requirements-gpu.txt""".split()
WORKER += [f'm{s}/{name}.json' for s in SIZES for name in ('config', 'meta')]
REGION = 'us-central1'
ZONES = ('us-central1-a', 'us-central1-c')
FAMILY = 'pytorch-2-9-cu129-ubuntu-2404-nvidia-580'
IMAGE_PROJECT = 'deeplearning-platform-release'
LOCK = 'budget/first-run.json'
GCE = 'compute.googleapis.com'
GCS = 'storage.googleapis.com'
CRM = 'cloudresourcemanager.googleapis.com'
MAX_ZIP = 32 * 1024**2
HOURS = 3
USD_GPU_HOUR = 5.06879789  # Published Iowa VM example, not a live quote.
RESERVE_USD = 15


def require(ok, message):
    if not ok:
        raise ValueError(message)


def package():
    """No checkout-wide archive. In particular, exclude the runner's credentials."""
    dst = io.BytesIO()
    with zipfile.ZipFile(dst, 'w') as archive:
        for name in sorted(WORKER):
            src = HERE / 'worker' / name
            require(src.is_file() and not src.is_symlink(), 'Invalid worker file: ' + name)
            data = src.read_bytes()
            info = zipfile.ZipInfo(name)
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    packed = dst.getvalue()
    encoded = base64.b64encode(packed).decode('ascii')
    boot = (HERE / 'boot.sh').read_text()
    require(len(encoded) < 240*1024 and len(boot.encode()) < 240*1024, 'Metadata payload too large')
    return {'startup-script': boot, 'atg-payload': encoded, 'atg-sha256': hashlib.sha256(packed).hexdigest()}


class Config:
    def __init__(self, env):
        self.project = env.get('ATG_PROJECT', '')
        self.number = env.get('ATG_NUMBER', '')
        self.zone = env.get('ATG_ZONE', '')
        self.gpus = env.get('ATG_GPUS', '')
        self.mode = env.get('ATG_MODE', '')
        require(re.fullmatch('[a-z][a-z0-9-]{4,28}[a-z0-9]', self.project), 'Set GCP_PROJECT_ID')
        require(re.fullmatch('[1-9][0-9]{4,19}', self.number), 'Set GCP_PROJECT_NUMBER')
        require(self.zone in ZONES and self.gpus in ('auto', '1', '2'), 'Invalid zone or GPU count')
        require(self.mode in ('check', 'run'), 'Invalid mode')
        require(self.mode != 'run' or env.get('ATG_CONFIRM') == 'RUN-ONCE', 'Paid mode requires RUN-ONCE')
        expected = {
            'GITHUB_REPOSITORY_ID': '1505498751', 'GITHUB_REPOSITORY_OWNER_ID': '47975273',
            'GITHUB_ACTOR_ID': '47975273', 'GITHUB_TRIGGERING_ACTOR': 'tf1991-06',
            'GITHUB_REF': 'refs/heads/main',
            'GITHUB_WORKFLOW_REF': 'tf1991-06/ATG4LLM/.github/workflows/atg-gcp.yml@refs/heads/main',
        }
        for key, value in expected.items():
            require(env.get(key) == value, 'Unauthorized launch context: ' + key)
        event = env.get('GITHUB_EVENT_NAME')
        if event == 'push':
            policy = env.get('ATG_REQUESTS')
            require(policy in ('private', 'summary') and env.get('GITHUB_RUN_ATTEMPT') == '1',
                    'Request mode is not enabled or a rerun was requested')
            require(env.get('ATG_PUBLIC') != 'true' or policy == 'summary', 'Publication not authorized')
        else:
            require(event == 'workflow_dispatch', 'Invalid event')
        run, attempt = env.get('GITHUB_RUN_ID', ''), env.get('GITHUB_RUN_ATTEMPT', '')
        require(all(re.fullmatch('[1-9][0-9]{0,19}', x) for x in (run, attempt)), 'Invalid run identity')
        self.run = run + '-' + attempt
        self.vm = 'atg-' + self.run
        self.prefix = 'runs/' + self.run
        self.bucket = self.project + '-atg4llm-' + self.number
        self.base = '/compute/v1/projects/' + self.project
        self.zonal = self.base + '/zones/' + self.zone
        self.instance = self.zonal + '/instances/' + self.vm
        self.temp = Path(env['RUNNER_TEMP'])
        self.marker = self.temp / (self.vm + '.owner')
        self.public = self.temp / 'atg-public' if env.get('ATG_PUBLIC') == 'true' else None
        self.commit = env.get('GITHUB_SHA', '')
        require(re.fullmatch('[0-9a-f]{40}', self.commit), 'Invalid commit')


class API:
    """Avoid credentials in URLs, subprocess arguments, metadata, archives and logs."""
    def __init__(self):
        self.token = ''
        self.expires = 0

    def request(self, host, path, method='GET', data=None, missing=False, limit=4*1024**2):
        require(host in (GCE, GCS, CRM) and path.startswith('/'), 'Invalid API endpoint')
        raw = None if data is None else json.dumps(data).encode()
        for attempt in range(4 if method == 'GET' else 1):
            if time.monotonic() >= self.expires or not self.token:
                self.token = subprocess.check_output(
                    ['gcloud', 'auth', 'print-access-token'], text=True, timeout=60
                ).strip()
                require(self.token, 'Failed to obtain a short-lived access token')
                self.expires = time.monotonic() + 2400
            conn = http.client.HTTPSConnection(host, timeout=45)
            try:
                conn.request(method, path, body=raw, headers={
                    'Authorization': 'Bearer ' + self.token, 'Content-Type': 'application/json'
                })
                response = conn.getresponse()
                status = response.status
                blob = response.read(limit + 1)
                require(len(blob) <= limit, 'Response size limit exceeded')
                if 200 <= status < 300:
                    return blob
                if status == 404 and missing:
                    return None
                if status == 412:
                    raise ValueError('Budget lock already exists. No automatic retry.')
                if status == 401:
                    self.expires = 0
                if status not in (401, 408, 429, 500, 502, 503, 504) or method != 'GET' or attempt == 3:
                    raise ValueError(f'{host} {method} returned HTTP {status}. Check IAM, quota and setup.')
            except (OSError, http.client.HTTPException):
                if method != 'GET' or attempt == 3:
                    raise
            finally:
                conn.close()
            time.sleep(2 ** attempt)
        raise RuntimeError('Request failed')

    def compute(self, path, **kwargs):
        raw = self.request(GCE, path, **kwargs)
        return None if raw is None else json.loads(raw)

    def read(self, cfg, name, limit=65536):
        path = f'/storage/v1/b/{cfg.bucket}/o/' + quote(name, safe='') + '?alt=media'
        return self.request(GCS, path, missing=True, limit=limit)

    def reserve(self, cfg, manifest):
        query = urlencode(dict(uploadType='media', name=LOCK, ifGenerationMatch='0', fields='generation'))
        self.request(GCS, f'/upload/storage/v1/b/{cfg.bucket}/o?{query}', method='POST', data=manifest)


def free(info, key, default=0):
    for item in info.get('quotas', []):
        if item['metric'] == key:
            return max(0, int(float(item['limit']) - float(item.get('usage', 0))))
    return default


def preflight(api, cfg):
    meta = json.loads(api.request(CRM, '/v1/projects/' + cfg.project + '?fields=projectNumber'))
    require(str(meta['projectNumber']) == cfg.number, 'GCP project number does not match')
    project = api.compute(cfg.base + '?fields=quotas')
    region = api.compute(cfg.base + '/regions/' + REGION + '?fields=quotas')
    quota = min(2, free(project, 'GPUS_ALL_REGIONS', 2), free(region, 'NVIDIA_A100_80GB_GPUS'))
    print('Available A100 80GB quota (capped at two):', quota)
    gpus = quota if cfg.gpus == 'auto' else int(cfg.gpus)
    require(1 <= gpus <= quota, 'Insufficient A100 80GB quota in us-central1 or global GPU quota')
    cost = HOURS * USD_GPU_HOUR * gpus
    require(cost + RESERVE_USD <= 50, 'VM cost estimate exceeds budget with reserve')
    print(f'VM estimate at published example rate: USD {cost:.2f} for {HOURS}h, plus other charges.')
    print('Not a live quote or a billing cap. Quota is not a capacity reservation.')
    machine = 'a2-ultragpu-' + str(gpus) + 'g'
    api.compute(cfg.zonal + '/machineTypes/' + machine + '?fields=name')
    api.compute(cfg.base + '/global/networks/default?fields=name')
    api.compute(cfg.base + '/regions/' + REGION + '/subnetworks/default?fields=name')
    image = api.compute(f'/compute/v1/projects/{IMAGE_PROJECT}/global/images/family/{FAMILY}?fields=name,status')
    require(image['status'] == 'READY' and re.fullmatch(FAMILY + '-[a-z0-9-]+', image['name']),
            'No matching PyTorch DLVM image')
    require(api.read(cfg, LOCK) is None, 'Paid attempt already reserved. Review the private lock and costs.')
    api.request(GCS, f'/storage/v1/b/{cfg.bucket}/o?maxResults=1&prefix=budget%2F&fields=items(name)')
    listing = api.compute(cfg.base + '/aggregated/instances?maxResults=1')
    require(not any(scope.get('instances') for scope in listing.get('items', {}).values())
            and not listing.get('nextPageToken'), 'Use an empty dedicated project')
    print('Preflight passed:', cfg.zone, machine, image['name'])
    return gpus, machine, image['name']


def body(cfg, plan, owner, payload):
    gpus, machine, image = plan
    attrs = {**payload, 'atg-gpus': str(gpus), 'atg-bucket': cfg.bucket, 'atg-prefix': cfg.prefix,
             'block-project-ssh-keys': 'TRUE'}
    return {
        'name': cfg.vm, 'machineType': f'zones/{cfg.zone}/machineTypes/{machine}',
        'labels': {'atg-owner': owner, 'atg-run': cfg.run},
        'scheduling': {'automaticRestart': False, 'onHostMaintenance': 'TERMINATE',
                       'provisioningModel': 'STANDARD', 'maxRunDuration': {'seconds': str(3600*HOURS)},
                       'instanceTerminationAction': 'DELETE'},
        'disks': [{'boot': True, 'autoDelete': True, 'type': 'PERSISTENT', 'initializeParams': {
            'diskSizeGb': '200', 'diskType': f'zones/{cfg.zone}/diskTypes/pd-balanced',
            'sourceImage': f'projects/{IMAGE_PROJECT}/global/images/{image}'}}],
        'networkInterfaces': [{'subnetwork': f'regions/{REGION}/subnetworks/default',
                               'accessConfigs': [{'name': 'External NAT', 'type': 'ONE_TO_ONE_NAT'}]}],
        'serviceAccounts': [{'email': f'atg-worker@{cfg.project}.iam.gserviceaccount.com',
                             'scopes': ['https://www.googleapis.com/auth/devstorage.read_write']}],
        'metadata': {'items': [{'key': k, 'value': v} for k, v in attrs.items()]},
    }


def wait(api, cfg, operation, timeout):
    end = time.monotonic() + timeout
    while operation.get('status') != 'DONE':
        require(time.monotonic() < end, 'Compute Engine operation timed out')
        time.sleep(5)
        operation = api.compute(cfg.zonal + '/operations/' + quote(operation['name'], safe=''))
    if operation.get('error'):
        codes = [str(e.get('code', 'UNKNOWN')) for e in operation['error'].get('errors', [])]
        raise ValueError('Compute Engine operation failed: ' + ', '.join(codes))


def inspect_vm(api, cfg, owner):
    vm = api.compute(cfg.instance + '?fields=labels,status,scheduling,disks(boot,autoDelete)', missing=True)
    if vm is not None:
        labels = vm.get('labels', {})
        require(labels.get('atg-owner') == owner and labels.get('atg-run') == cfg.run,
                'VM ownership mismatch. Refusing to modify it.')
    return vm


def cleanup(api, cfg):
    if not cfg.marker.is_file():
        return
    owner = cfg.marker.read_text()
    require(re.fullmatch('[a-f0-9]{32}', owner), 'Invalid VM ownership marker')
    if inspect_vm(api, cfg, owner) is not None:
        op = api.compute(cfg.instance, method='DELETE', missing=True)
        if op is not None:
            wait(api, cfg, op, 210)
        require(inspect_vm(api, cfg, owner) is None, 'VM still present after deletion')
    cfg.marker.unlink()
    print('Confirmed absent:', cfg.vm, cfg.zone)


def execute(api, cfg):
    payload = package()
    plan = preflight(api, cfg)
    if cfg.mode == 'check':
        print('No reservation, storage write or VM creation requested.')
        return
    owner = uuid.uuid4().hex
    request = body(cfg, plan, owner, payload)
    manifest = dict(run=cfg.run, vm=cfg.vm, zone=cfg.zone, commit=cfg.commit,
                    machine=plan[1], image=plan[2], max_seconds=3600*HOURS,
                    worker_sha256=payload['atg-sha256'], started=int(time.time()))
    # One permanent conditional create, even across reruns or different runners.
    # Do not remove this object automatically, including after a failed insert.
    api.reserve(cfg, manifest)
    print('Reserved paid attempt:', cfg.vm, cfg.zone, cfg.prefix)
    with cfg.marker.open('x') as f:
        f.write(owner)
    try:
        deadline = time.monotonic() + 166*60
        op = api.compute(cfg.zonal + '/instances?requestId=' + str(uuid.uuid4()), method='POST', data=request)
        wait(api, cfg, op, 600)
        vm = inspect_vm(api, cfg, owner)
        require(vm is not None, 'VM missing after creation')
        sched = vm['scheduling']
        require(sched.get('instanceTerminationAction') == 'DELETE'
                and int(sched['maxRunDuration']['seconds']) == 3600*HOURS
                and any(d.get('boot') and d.get('autoDelete') for d in vm['disks']),
                'Missing time limit or boot disk auto-deletion')
        print('VM started with a server-side time limit.')
        iteration = 0
        while time.monotonic() < deadline:
            raw = api.read(cfg, cfg.prefix + '/status.json')
            if raw is not None:
                status = json.loads(raw)
                require(status.get('state') == 'success', 'Worker failed. See private partial.zip and status.json.')
                data = api.read(cfg, cfg.prefix + '/results.zip', MAX_ZIP)
                require(data and hashlib.sha256(data).hexdigest() == status.get('sha256'), 'Missing or damaged archive')
                report.verify(data, cfg.public)
                print('Verified all 180 paths. Private results at', cfg.prefix + '/results.zip')
                return
            if iteration % 5 == 0:
                vm = inspect_vm(api, cfg, owner)
                require(vm and vm.get('status') in ('PROVISIONING', 'STAGING', 'RUNNING'),
                        'VM stopped before reporting completion')
                print('Waiting for the worker. Poll', iteration + 1)
            iteration += 1
            time.sleep(45)
        raise TimeoutError('Deadline exceeded. Inspect the private progress folder.')
    finally:
        cleanup(api, cfg)


def main(command):
    if command == 'package':
        print('Worker SHA-256:', package()['atg-sha256'])
        return
    cfg = Config(os.environ)
    require(command in ('config', 'execute', 'cleanup'), 'Bad command')
    if command == 'execute':
        execute(API(), cfg)
    elif command == 'cleanup' and cfg.mode == 'run':
        cleanup(API(), cfg)


if __name__ == '__main__':
    main(sys.argv[1])
