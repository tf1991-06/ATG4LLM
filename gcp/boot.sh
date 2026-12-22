#!/usr/bin/env bash
# Compute Engine startup script. The guest only needs create access to its results.
set -euo pipefail
umask 077
exec /usr/bin/python3 -I -u - <<'PY'
import base64
import csv
import grp
import hashlib
import http.client
import io
import json
import os
import pwd
import re
import signal
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

LIMIT = 32 * 1024**2
SIZES = ("0.8", "2", "4", "9")


def metadata(path):
    # Fixed host and paths. No proxy, redirects, credential files or token logging.
    for attempt in range(4):
        conn = http.client.HTTPConnection("metadata.google.internal", timeout=5)
        try:
            conn.request("GET", "/computeMetadata/v1/instance/" + path,
                         headers={"Metadata-Flavor": "Google"})
            resp = conn.getresponse()
            if resp.status == 200 and resp.getheader("Metadata-Flavor") == "Google":
                return resp.read(262145).strip()
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(1 + attempt)
    raise RuntimeError("metadata unavailable")


def attr(key):
    return metadata("attributes/atg-" + key).decode("ascii")


def upload(bucket, prefix, filename, data):
    if not (re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,61}[a-z0-9]", bucket)
            and re.fullmatch(r"runs/[0-9]+-[0-9]+", prefix)
            and re.fullmatch(r"(?:status\.json|(?:results|partial|progress/[0-9]{4})\.zip)", filename)
            and 0 < len(data) <= LIMIT):
        raise ValueError("invalid destination or size")
    qs = urlencode({"name": prefix + "/" + filename, "ifGenerationMatch": 0,
                    "uploadType": "media", "fields": "size"})
    url = f"/upload/storage/v1/b/{bucket}/o?{qs}"
    content_type = "application/json" if filename == "status.json" else "application/zip"
    for attempt in range(3):
        conn = http.client.HTTPSConnection("storage.googleapis.com", timeout=35)
        try:
            token = json.loads(metadata("service-accounts/default/token"))["access_token"]
            headers = {"Content-Type": content_type, "Authorization": "Bearer " + token}
            conn.request("POST", url, body=data, headers=headers)
            resp = conn.getresponse()
            if resp.status in (200, 201):
                return
            if resp.status in (400, 403, 404, 412):
                print("Storage upload rejected", resp.status)
                break
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(2 ** attempt)
    raise RuntimeError("storage upload failed")


def unpack():
    data = base64.b64decode(attr("payload"), validate=True)
    if hashlib.sha256(data).hexdigest() != attr("sha256"):
        raise ValueError("payload checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = z.infolist()
        if sum(f.file_size for f in files) > 2 * 1024**2:
            raise ValueError("payload too large")
        for f in files:
            if not re.fullmatch(r"(?:m(?:0\.8|2|4|9)/)?[A-Za-z0-9_][A-Za-z0-9_.-]*", f.filename):
                raise ValueError("payload path")
            z.extract(f, ".")


def snapshot(complete=False):
    path = Path("ATG_results.zip")
    if path.is_symlink() or path.stat().st_size > LIMIT:
        raise ValueError("invalid result file")
    data = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(f.file_size for f in z.infolist()) > 128 * 1024**2 or z.testzip():
            raise ValueError("corrupt results")
        if complete:
            for size in SIZES:
                for draw in range(3):
                    for order in ("SNQ", "NQS", "QSN"):
                        for arm in "ABCDE":
                            z.getinfo(f"m{size}/scores/d{draw}_{order}_{arm}.npz")
            rows = list(csv.DictReader(io.StringIO(z.read("analysis/status.csv").decode())))
            if len(rows) != 4 or {r["size"] for r in rows} != {s + "B" for s in SIZES}:
                raise ValueError("missing size")
            if not all(r["ready"] == "1" and r["files"] == "45" for r in rows):
                raise ValueError("incomplete comparison")
            for name in ("checks", "summary", "acquisition", "contrasts"):
                z.getinfo("analysis/" + name + ".csv")
    return data


def run(bucket, prefix):
    count = attr("gpus")
    if count not in ("1", "2"):
        raise ValueError("GPU count")
    unpack()
    # Deadline includes dependency installation, public downloads and analysis.
    started = time.monotonic()
    with open("worker.log", "wb") as log:
        job = subprocess.Popen(
            ["/bin/bash", "cloud_worker.sh", count], stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        progress = 1
        try:
            while job.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed >= 145 * 60:
                    return 124
                if elapsed >= 20 * 60 * progress and progress <= 7:
                    try:
                        upload(bucket, prefix, f"progress/{progress:04}.zip", snapshot())
                    except Exception as exc:
                        print("Intermediate checkpoint unavailable", type(exc).__name__)
                    progress += 1
                try:
                    job.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGKILL)
                job.wait(timeout=15)
        return job.returncode if job.returncode >= 0 else 128 - job.returncode


def main():
    bucket, prefix = attr("bucket"), attr("prefix")
    status = {"state": "failed", "exit_code": 1}
    try:
        # No unpacking, pip installation or model execution as root.
        account = pwd.getpwnam("nobody")
        groups = [g.gr_gid for g in grp.getgrall() if g.gr_name in ("video", "render")]
        os.setgroups(groups)
        os.setgid(account.pw_gid)
        os.setuid(account.pw_uid)
        home = tempfile.mkdtemp(prefix="atg-", dir="/var/tmp")
        os.chdir(home)
        os.environ.update(HOME=home, USER=account.pw_name, LOGNAME=account.pw_name)
        code = run(bucket, prefix)
        if code == 0:
            data = snapshot(complete=True)
            upload(bucket, prefix, "results.zip", data)
            status = {"state": "success", "sha256": hashlib.sha256(data).hexdigest()}
        else:
            status["exit_code"] = code
    except Exception as exc:
        print("Worker failed", type(exc).__name__)
    if status["state"] == "failed" and Path("ATG_results.zip").is_file():
        try:
            upload(bucket, prefix, "partial.zip", snapshot())
        except Exception as exc:
            print("Partial upload failed", type(exc).__name__)
    upload(bucket, prefix, "status.json", json.dumps(status).encode())
    return status.get("exit_code", 0)


try:
    raise SystemExit(main())
except Exception as exc:
    print("Unable to publish job status", type(exc).__name__)
    raise SystemExit(1) from None
PY
