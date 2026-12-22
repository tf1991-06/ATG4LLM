#!/usr/bin/env bash
# Run in an authenticated Cloud Shell. Usage: bash gcp/setup.sh PROJECT_ID
# Creates a dedicated, keyless deployment. Does not start a VM or remove a lock.
set -euo pipefail
if [[ $# -ne 1 || ! $1 =~ ^[a-z][a-z0-9-]{4,28}[a-z0-9]$ ]]; then
  printf '%s\n' 'Usage: bash gcp/setup.sh PROJECT_ID' >&2
  exit 2
fi
command -v gcloud >/dev/null || { echo 'Google Cloud CLI required.' >&2; exit 2; }
python3 -u - "$1" <<'PY'
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

project = sys.argv[1]
pool = "atg-gh"
provider = "atg-actions"
role_id = "atgGpuLauncher"
custom_role = f"projects/{project}/roles/{role_id}"
pool_args = ["iam", "workload-identity-pools"]
provider_args = [*pool_args, "providers"]
location = ["--location=global"]
parent = [*location, "--workload-identity-pool=" + pool]
sa_args = ["iam", "service-accounts"]
buckets = ["storage", "buckets"]
names = ("atg-launcher", "atg-worker")
launcher, worker = emails = [f"{name}@{project}.iam.gserviceaccount.com" for name in names]
runner, guest = ["serviceAccount:" + sa for sa in emails]
repo_id = "1505498751"
owner_id = "47975273"
workflow = "tf1991-06/ATG4LLM/.github/workflows/atg-gcp.yml@refs/heads/main"
marker = "ATG4LLM GitHub " + repo_id
issuer = "https://token.actions.githubusercontent.com"
mapping = {"google.subject": "assertion.repository_id + '-' + assertion.actor_id",
           "attribute.repository_id": "assertion.repository_id"}
claims = {"repository_id": repo_id, "repository_owner_id": owner_id,
          "actor_id": owner_id,
          "workflow_ref": workflow, "ref": "refs/heads/main",
          "runner_environment": "github-hosted"}
condition = " && ".join(f"assertion.{k} == '{v}'" for k, v in claims.items())
condition += " && (assertion.event_name == 'workflow_dispatch' || assertion.event_name == 'push')"
permissions = set("""
compute.projects.get compute.regions.get compute.zones.get compute.zoneOperations.get
compute.machineTypes.get compute.networks.get compute.subnetworks.get
compute.subnetworks.use compute.subnetworks.useExternalIp compute.disks.create
compute.instances.create compute.instances.delete compute.instances.get compute.instances.list
compute.instances.setMetadata compute.instances.setLabels compute.instances.setServiceAccount
serviceusage.services.use resourcemanager.projects.get
""".split())


def require(ok, message):
    if not ok:
        sys.exit("STOP: " + message)


def call(*args, write=False):
    fmt = "none" if write else "json"
    cmd = ["gcloud", *args, "--project=" + project, "--quiet", "--format=" + fmt]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if result.returncode:
        sys.exit(f"gcloud {' '.join(args[:3])} failed. Resolve the error and rerun setup.")
    if not write:
        if "list" in args and not result.stdout.strip():
            return []
        return json.loads(result.stdout)


def apply(*args):
    call(*args, write=True)


def ensure(items, key, value, create_args):
    if not any(item[key] == value for item in items):
        print("Creating", value)
        apply(*create_args)


def bind(target, resource, member, role, rule="None"):
    apply(*target, "add-iam-policy-binding", resource,
          "--member=" + member, "--role=" + role, "--condition=" + rule)


def check_bindings(policy, permitted, all_members=False):
    # Do not expand access to a service account already used by another principal.
    for binding in policy.get("bindings", []):
        for member in binding["members"]:
            if all_members or member in (runner, guest):
                entry = (member, binding["role"], binding.get("condition", {}).get("expression"))
                require(entry in permitted, "Unexpected IAM binding for " + member)


print("Checking dedicated project", project)
details = call("projects", "describe", project)
number = str(details["projectNumber"])
require(details["projectId"] == project and details["lifecycleState"] == "ACTIVE"
        and re.fullmatch("[0-9]+", number), "Invalid project or lifecycle state")
bucket = f"{project}-atg4llm-{number}"
uri = "gs://" + bucket
pool_name = f"projects/{number}/locations/global/workloadIdentityPools/{pool}"
principal = f"principal://iam.googleapis.com/{pool_name}/subject/{repo_id}-{owner_id}"
run_prefix = f"resource.name.startsWith('projects/_/buckets/{bucket}/objects/runs/')"
lifecycle = {"rule": [{"action": {"type": "Delete"},
                       "condition": {"age": 7, "matchesPrefix": ["runs/"]}}]}

print("Enabling APIs for Compute Engine, Cloud Storage and federated identity")
apply("services", "enable", "iam.googleapis.com", "iamcredentials.googleapis.com",
      "cloudresourcemanager.googleapis.com", "sts.googleapis.com",
      "compute.googleapis.com", "storage.googleapis.com")
require(not call("compute", "instances", "list", "--limit=1"),
        "Use a dedicated project with no existing VMs")
call("compute", "networks", "describe", "default")
call("compute", "networks", "subnets", "describe", "default", "--region=us-central1")

# Do not adopt another workload's pool, provider or service accounts.
ensure(call(*pool_args, "list", *location, "--show-deleted"), "name", pool_name,
       [*pool_args, "create", pool, *location, "--display-name=" + marker])
p = call(*pool_args, "describe", pool, *location)
require(p.get("displayName") == marker and not p.get("disabled") and p["state"] == "ACTIVE",
        "Unexpected or disabled identity pool")
providers = call(*provider_args, "list", *parent, "--show-deleted")
pname = pool_name + "/providers/" + provider
require(all(v["name"] == pname for v in providers), "Unexpected provider in identity pool")
ensure(providers, "name", pname, [
    *provider_args, "create-oidc", provider, *parent, "--issuer-uri=" + issuer,
    "--attribute-mapping=" + ",".join(k + "=" + v for k, v in mapping.items()),
    "--attribute-condition=" + condition])
p = call(*provider_args, "describe", provider, *parent)
oidc = p.get("oidc", {})
require(p["state"] == "ACTIVE" and not p.get("disabled")
        and p.get("attributeMapping") == mapping and p.get("attributeCondition") == condition
        and oidc.get("issuerUri") == issuer and not oidc.get("allowedAudiences")
        and not oidc.get("jwksJson")
        and oidc.get("discoveryUri") in (None, "", issuer + "/.well-known/openid-configuration"),
        "Provider mismatch. Do not broaden the trust policy.")

accounts = call(*sa_args, "list")
for name, email in zip(names, emails):
    display = marker + " " + name
    ensure(accounts, "email", email, [*sa_args, "create", name, "--display-name=" + display])
    sa = call(*sa_args, "describe", email)
    require(sa.get("displayName") == display and not sa.get("disabled")
            and sa["projectId"] == project, "Unexpected service account " + email)
    require(not call(*sa_args, "keys", "list", "--iam-account=" + email, "--managed-by=user"),
            "A user-managed key exists on " + email)
    allowed = ((principal, "roles/iam.workloadIdentityUser", None) if name == names[0]
               else (runner, "roles/iam.serviceAccountUser", None))
    check_bindings(call(*sa_args, "get-iam-policy", email), {allowed}, all_members=True)

ensure(call("iam", "roles", "list", "--show-deleted"), "name", custom_role, [
    "iam", "roles", "create", role_id, "--title=" + marker, "--stage=GA",
    "--permissions=" + ",".join(sorted(permissions))])
role = call("iam", "roles", "describe", role_id)
require(role["title"] == marker and role.get("stage") == "GA" and not role.get("deleted")
        and set(role["includedPermissions"]) == permissions, "Unexpected custom role")
check_bindings(call("projects", "get-iam-policy", project), {(runner, custom_role, None)})

# The object budget/first-run.json is outside runs/ and never expires automatically.
with tempfile.TemporaryDirectory() as directory:
    rules = Path(directory) / "lifecycle.json"
    rules.write_text(json.dumps(lifecycle))
    ensure(call(*buckets, "list", "--raw"), "name", bucket, [
        *buckets, "create", uri, "--location=us-central1", "--public-access-prevention",
        "--uniform-bucket-level-access", "--labels=atg-repository=" + repo_id,
        "--lifecycle-file=" + str(rules)])
b = call(*buckets, "describe", uri, "--raw")
security = b["iamConfiguration"]
require(str(b["projectNumber"]) == number and b["location"].lower() == "us-central1"
        and b.get("labels", {}).get("atg-repository") == repo_id
        and security.get("uniformBucketLevelAccess", {}).get("enabled")
        and security.get("publicAccessPrevention") == "enforced"
        and b.get("lifecycle") == lifecycle, "Unexpected bucket or lifecycle policy")
check_bindings(call(*buckets, "get-iam-policy", uri),
               {(runner, "roles/storage.objectViewer", None),
                (runner, "roles/storage.objectCreator", None),
                (guest, "roles/storage.objectCreator", run_prefix)})

print("Granting the launcher and worker separate roles")
bind(buckets, uri, runner, "roles/storage.objectViewer")
bind(buckets, uri, runner, "roles/storage.objectCreator")
bind(buckets, uri, guest, "roles/storage.objectCreator",
     "title=only-atg-runs,expression=" + run_prefix)
bind(sa_args, worker, runner, "roles/iam.serviceAccountUser")
bind(["projects"], project, runner, custom_role)
# Grant external access last. Only the one workflow and actor above can impersonate.
bind(sa_args, launcher, principal, "roles/iam.workloadIdentityUser")

print("\nGitHub Actions repository variables")
print("GCP_PROJECT_ID=" + project)
print("GCP_PROJECT_NUMBER=" + number)
print("\nPrivate bucket:", uri)
print("Setup complete. No GPU instance was started.")
PY
