"""Checks open pull requests and merges good forecasts by itself.

Merged automatically: pull requests that only add or change forecast files of models already registered here, sent by a GitHub user named in
that model's metadata (designated_github_users on the main branch), for the round now open, before its deadline, passing the hub's checks and
not wildly different from our own forecast. New or changed model descriptions wait for a person. Code and other
files are not accepted. In every case but a merge, a comment says why.

Runs with write access to the repository, so nothing from a pull request is ever executed: only this code, from the main branch, runs, and the
sent files are read as plain data.
"""
import base64
import datetime as dt
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import jsonschema
import pandas as pd
import yaml

from . import hub
from .rounds import JAPAN, ROOT, past

FORECAST = re.compile(r"model-output/([A-Za-z0-9_]{1,16}-[A-Za-z0-9_]{1,16})/(\d{4}-\d\d-\d\d)-\1\.csv")
METADATA = re.compile(r"model-metadata/([A-Za-z0-9_]{1,16}-[A-Za-z0-9_]{1,16})\.yml")
MAX_FILES, MAX_BYTES = 10, 5_000_000
GRACE = dt.timedelta(minutes=15)   # a pull request sent just before the deadline may be looked at a little later
FACTOR = 5                         # the average median may differ from our forecast's by this much
MARK = "<!-- japanhub check -->"


class GitHub:
    def __init__(self, repo, token):
        self.url, self.token = f"https://api.github.com/repos/{repo}", token

    def __call__(self, method, path, body=None):
        request = urllib.request.Request(self.url + path, method=method, data=None if body is None else json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "User-Agent": "japanhub"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.loads(reply.read() or b"null")


def users(model, root):
    f = root / "model-metadata" / f"{model}.yml"
    return [u.lower() for u in yaml.safe_load(f.read_text(encoding="utf8")).get("designated_github_users") or []] if f.exists() else None


def far_from_ours(file, ref, root):
    """Diseases whose average median is more than FACTOR times higher or lower than ours, for the same numbers."""
    other = hub.path(ref, hub.MODEL, root / "model-output")
    if not other.exists():
        return []
    a, b = (t[t["output_type_id"] == 0.5].set_index(["target", "location", "horizon"])["value"] for t in (pd.read_csv(f, dtype={"location": str}) for f in (file, other)))
    both = pd.concat([a, b], axis=1, join="inner", keys=["a", "b"]).groupby("target").mean() + 0.05   # so that near zero small differences do not count
    return list(both.index[(both.a > FACTOR * both.b) | (both.b > FACTOR * both.a)])


def judge(author, files, read, now, root=ROOT):
    """(problems, reasons to wait for a person). files: [{filename, status, sha}], read: sha -> bytes. Neither: it can be merged."""
    bad, wait = [], []
    if not files or len(files) > MAX_FILES:
        return [], [f"it changes {len(files)} files (1 to {MAX_FILES} can be checked automatically)"]
    names = {f["filename"] for f in files}
    rounds = past(root / "auxiliary-data" / "rounds.csv")
    with tempfile.TemporaryDirectory() as folder:
        for f in files:
            name, forecast, meta = f["filename"], FORECAST.fullmatch(f["filename"]), METADATA.fullmatch(f["filename"])
            if not (forecast or meta):
                bad.append(f"`{name[:150]}`: this hub only takes forecasts (`model-output/team-model/YYYY-MM-DD-team-model.csv`) and model descriptions (`model-metadata/team-model.yml`), no code or other files. For anything else, please open an issue")
                continue
            if f["status"] not in ("added", "modified"):
                wait.append(f"`{name}` would be {f['status']}")
                continue
            raw = read(f["sha"])
            if len(raw) > MAX_BYTES:
                bad.append(f"`{name}` is larger than {MAX_BYTES // 1_000_000} MB")
                continue
            if meta:
                wait.append(f"`{name}` is new or changed, which a person confirms once")
                try:
                    schema = json.loads((root / "hub-config" / "model-metadata-schema.json").read_text(encoding="utf8"))
                    content = yaml.safe_load(raw.decode("utf8"))
                    wrong = [e.message[:200] for e in jsonschema.Draft202012Validator(schema).iter_errors(content)][:10]
                    if not wrong and f"{content['team_abbr']}-{content['model_abbr']}" != meta[1]:
                        wrong = ["the name must be team_abbr-model_abbr.yml"]
                except (UnicodeDecodeError, yaml.YAMLError, RecursionError):
                    wrong = ["it cannot be read as YAML"]
                bad += [f"`{name}`: {w}" for w in wrong]
                continue
            model, ref = forecast.groups()
            allowed, open_until = users(model, root), next((dt.datetime.fromisoformat(r["due"]) for r in rounds if r["reference_date"] == ref), None)
            if allowed is None:
                if f"model-metadata/{model}.yml" not in names:
                    bad.append(f"`{model}` is not registered yet: please add `model-metadata/{model}.yml`")
            elif author.lower() not in allowed:
                wait.append(f"@{author} is not listed under `designated_github_users` in `model-metadata/{model}.yml`")
            if open_until is None:
                wait.append(f"the round {ref} is not open yet; this is checked again when it opens")
            elif now > open_until + GRACE:
                bad.append(f"the deadline of the round {ref} was {open_until:%Y-%m-%d %H:%M} Japan time")
            file = Path(folder) / model / f"{ref}-{model}.csv"
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(raw)
            try:
                wrong = [w for w in hub.check_file(file) if allowed is not None or not w.startswith("model-metadata/")]
                odd = [] if wrong else far_from_ours(file, ref, root)
            except Exception:   # whatever is in the file, it must not stop the check of other pull requests
                wrong, odd = ["it cannot be read as a forecast file"], []
            bad += [f"`{file.name}`: {w}" for w in wrong[:10]]
            wait += [f"`{file.name}`: the {t} forecasts are on average more than {FACTOR} times higher or lower than `{hub.MODEL}` (are they reports per clinic?)" for t in odd]
    return bad, wait


def comment_text(bad, wait):
    if bad:
        return "Some things need fixing. Push a new commit and this is checked again. / 修正が必要な点があります。新しいコミットをプッシュすると、もう一度確認します。\n\n" + "\n".join(f"- {b}" for b in bad)
    return "This needs a look by a person before it can be merged. / マージの前に管理者が確認します。\n\n" + "\n".join(f"- {w}" for w in wait)


def tell(github, number, text):
    """One comment per pull request, updated when something changes."""
    body = f"{MARK}\n{text}"
    mine = next((c for c in github("GET", f"/issues/{number}/comments?per_page=100") if c["user"]["login"] == "github-actions[bot]" and c["body"].startswith(MARK)), None)
    if mine is None:
        github("POST", f"/issues/{number}/comments", {"body": body})
    elif mine["body"] != body:
        github("PATCH", f"/issues/comments/{mine['id']}", {"body": body})


def handle(github, pull, now, root=ROOT):
    """'merged', 'problems', 'waiting' or 'skipped'."""
    number, head = pull["number"], pull["head"]["sha"]
    if pull["draft"] or pull["base"]["ref"] != "main" or pull["state"] != "open":
        return "skipped"
    files = github("GET", f"/pulls/{number}/files?per_page=100")
    bad, wait = judge(pull["user"]["login"], files, lambda sha: base64.b64decode(github("GET", f"/git/blobs/{sha}")["content"]), now, root)
    if github("GET", f"/pulls/{number}")["head"]["sha"] != head:
        return "skipped"   # changed meanwhile: the new version is checked by its own run
    if bad or wait:
        tell(github, number, comment_text(bad, wait))
        return "problems" if bad else "waiting"
    title = ", ".join(Path(f["filename"]).stem for f in files)
    github("PUT", f"/pulls/{number}/merge", {"sha": head, "merge_method": "squash", "commit_title": f"{title} (#{number})", "commit_message": ""})
    return "merged"


def run(number=None):
    """Check one pull request, or all open ones. True if the one asked for has problems, so that its check is shown as failed."""
    github, now, failed = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]), dt.datetime.now(JAPAN), False
    for pull in [github("GET", f"/pulls/{number}")] if number else github("GET", "/pulls?state=open&base=main&per_page=50"):
        try:
            result = handle(github, pull, now)
        except urllib.error.HTTPError as e:
            result = f"GitHub answered {e.code}"
        failed |= result.startswith("GitHub") or (result == "problems" and number is not None)
        print(f"#{pull['number']}: {result}")
    return failed
