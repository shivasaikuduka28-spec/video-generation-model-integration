"""Small client for fal.ai: upload a file, run a model, download the result."""
import base64
import hashlib
import mimetypes
import time

import requests

from common import Problem, env, log, poll

QUEUE = "https://queue.fal.run"


def _headers():
    return {"Authorization": f"Key {env('FAL_KEY')}"}


def _explain(resp):
    """Turn a fal error response into something readable."""
    try:
        body = resp.json()
        detail = body.get("detail") or body.get("error") or body
    except ValueError:
        detail = resp.text[:300]
    if isinstance(detail, list):  # validation errors
        detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('msg')}" for d in detail)
    low = str(detail).lower()
    if "balance" in low or "locked" in low or resp.status_code == 402:
        return f"Your fal.ai account is out of credit. Top it up at fal.ai/dashboard/billing. ({detail})"
    if resp.status_code in (401, 403):
        return f"fal.ai did not accept the FAL_KEY. Check that it was copied in full. ({detail})"
    return f"fal.ai said {resp.status_code}: {detail}"


def _get(url, tries=6):
    """GET that survives short network drops, so a paid job is never abandoned halfway."""
    for i in range(tries):
        try:
            r = requests.get(url, headers=_headers(), timeout=60)
            if r.status_code < 500 and r.status_code != 429:
                return r
        except (requests.ConnectionError, requests.Timeout):
            if i == tries - 1:
                raise
        time.sleep(min(2 ** i, 20))
    return r


def run(model, payload, timeout=2400, every=5):
    """Submit a job, wait for it, return its result as a dict."""
    r = requests.post(f"{QUEUE}/{model}", json=payload, headers=_headers(), timeout=120)
    if not r.ok:
        raise Problem(_explain(r))
    job = r.json()
    log(f"  sent to fal ({model}), job {job.get('request_id')}")

    def check():
        s = _get(job["status_url"])
        if not s.ok:
            raise Problem(_explain(s))
        s = s.json()
        if s.get("status") in ("IN_QUEUE", "IN_PROGRESS"):
            return None
        # A failed job is also reported as COMPLETED, with an "error" field.
        if s.get("status") != "COMPLETED" or s.get("error"):
            raise Problem(f"fal could not make this one: {s.get('error') or s}")
        return s

    poll(check, "fal", every=every, timeout=timeout)
    res = _get(job["response_url"])
    if not res.ok:
        raise Problem(_explain(res))
    return res.json()


def upload(path):
    """Give fal a file. Uses fal's own uploader; falls back to sending it inline."""
    try:
        import fal_client
        return fal_client.upload_file(str(path))
    except Exception as e:
        log(f"  upload service unavailable ({type(e).__name__}), sending the file inline")
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def download(url, dest, tries=6):
    """Save a finished file. Writes to a temp name first, so a half file is never reused."""
    part = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            with requests.get(url, stream=True, timeout=300) as v:
                v.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in v.iter_content(1 << 20):
                        f.write(chunk)
            part.replace(dest)
            return
        except requests.RequestException as e:
            code = e.response.status_code if e.response is not None else 0
            if i == tries - 1 or (400 <= code < 500 and code != 429):
                raise
            time.sleep(min(5 * 3 ** i, 120))  # 429 = "slow down", common on GitHub's shared computers


def model_file(path, url, sha256, what):
    """A free model file: downloaded once, and checked against its official fingerprint."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log(f"  downloading {what} (once): {path.name}")
        download(url, path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        if h.hexdigest() != sha256:
            path.unlink()
            raise Problem(f"{path.name} did not download correctly. Run it again.")
    return path
