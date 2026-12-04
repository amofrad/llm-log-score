"""Send requests collected by run.py --collect through the provider's Batch API (half price) and write the results
into the response cache, so that run.py then writes its output from the cache.

    python runner/run.py epp --model gpt61terra --penalty 3 --collect requests.jsonl --out ...
    python runner/batch.py --requests requests.jsonl --model gpt61terra --state batch_state/
    python runner/run.py epp --model gpt61terra --penalty 3 --out results/responses/gpt61terra/epp_L3.jsonl.gz

Resumable: the state folder records each chunk and its batch id. Requests that fail in a batch stay out of the
cache and are sent directly by the final run.py pass.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests
from run import client_for

OPENAI = "https://api.openai.com/v1"
ANTHROPIC = "https://api.anthropic.com/v1/messages/batches"
GEMINI = "https://generativelanguage.googleapis.com"


def check(r):
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:1000]}")
    return r


def openai_headers():
    return {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}


def anthropic_headers():
    return {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}


def gemini_headers():
    return {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}


def find(obj, name):
    """First value stored under name anywhere in nested dicts and lists."""
    if isinstance(obj, dict):
        if name in obj:
            return obj[name]
        obj = list(obj.values())
    if isinstance(obj, list):
        return next((v for v in (find(x, name) for x in obj) if v is not None), None)
    return None


def submit(provider, rows, name):
    if provider == "openai_responses":
        lines = "".join(json.dumps({"custom_id": r["key"], "method": "POST", "url": "/v1/responses", "body": r["body"]})
                        + "\n" for r in rows)
        f = check(requests.post(f"{OPENAI}/files", headers=openai_headers(), data={"purpose": "batch"},
                                files={"file": (name, lines.encode())}, timeout=600)).json()
        return check(requests.post(f"{OPENAI}/batches", headers=openai_headers(), timeout=120,
                                   json={"input_file_id": f["id"], "endpoint": "/v1/responses",
                                         "completion_window": "24h"})).json()["id"]
    if provider == "anthropic_messages":
        return check(requests.post(ANTHROPIC, headers=anthropic_headers(), timeout=600,
                                   json={"requests": [{"custom_id": r["key"], "params": r["body"]} for r in rows]}
                                   )).json()["id"]
    data = "".join(json.dumps({"key": r["key"], "request": r["body"]}) + "\n" for r in rows).encode()
    start = check(requests.post(f"{GEMINI}/upload/v1beta/files", timeout=120, json={"file": {"display_name": name}},
                                headers={**gemini_headers(), "X-Goog-Upload-Protocol": "resumable",
                                         "X-Goog-Upload-Command": "start",
                                         "X-Goog-Upload-Header-Content-Length": str(len(data)),
                                         "X-Goog-Upload-Header-Content-Type": "application/jsonl"}))
    up = check(requests.post(start.headers["x-goog-upload-url"], data=data, timeout=600,
                             headers={"X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"})).json()
    return check(requests.post(f"{GEMINI}/v1beta/models/{rows[0]['model']}:batchGenerateContent", timeout=120,
                               headers=gemini_headers(),
                               json={"batch": {"display_name": name,
                                               "input_config": {"file_name": up["file"]["name"]}}})).json()["name"]


def poll(provider, batch_id):
    """-> ("running" | "done" | "failed", batch)."""
    if provider == "openai_responses":
        b = check(requests.get(f"{OPENAI}/batches/{batch_id}", headers=openai_headers(), timeout=120)).json()
        s = b.get("status", "")
        return ("done" if s in ("completed", "expired", "cancelled") else "failed" if s == "failed" else "running"), b
    if provider == "anthropic_messages":
        b = check(requests.get(f"{ANTHROPIC}/{batch_id}", headers=anthropic_headers(), timeout=120)).json()
        return ("done" if b["processing_status"] == "ended" else "running"), b
    b = check(requests.get(f"{GEMINI}/v1beta/{batch_id}", headers=gemini_headers(), timeout=120)).json()
    state = str(find(b, "state") or "")
    if state.endswith("FAILED"):
        return "failed", b
    return ("done" if b.get("done") or state.endswith(("SUCCEEDED", "CANCELLED", "EXPIRED")) else "running"), b


def results(provider, batch):
    """Yield (key, raw response or None)."""
    if provider == "openai_responses":
        for fid in (batch.get("output_file_id"), batch.get("error_file_id")):
            if fid:
                text = check(requests.get(f"{OPENAI}/files/{fid}/content", headers=openai_headers(), timeout=600)).text
                for line in filter(str.strip, text.splitlines()):
                    r = json.loads(line)
                    body = (r.get("response") or {}).get("body")
                    yield r["custom_id"], body if (r.get("response") or {}).get("status_code") == 200 else None
    elif provider == "anthropic_messages":
        with requests.get(batch["results_url"], headers=anthropic_headers(), stream=True, timeout=600) as resp:
            for line in filter(None, check(resp).iter_lines()):
                r = json.loads(line)
                res = r.get("result") or {}
                yield r["custom_id"], res.get("message") if res.get("type") == "succeeded" else None
    else:
        url = f"{GEMINI}/download/v1beta/{find(batch, 'responsesFile')}:download"
        text = check(requests.get(url, params={"alt": "media"}, headers=gemini_headers(), timeout=600)).text
        for line in filter(str.strip, text.splitlines()):
            r = json.loads(line)
            yield r.get("key"), r.get("response") if (r.get("response") or {}).get("candidates") else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=20000, help="requests per batch")
    ap.add_argument("--poll", type=int, default=60, help="seconds between status checks")
    args = ap.parse_args()
    client = client_for(args.model, None)
    args.state.mkdir(parents=True, exist_ok=True)
    path = args.state / "state.json"
    state = json.loads(path.read_text()) if path.exists() else None
    if state is None:
        todo = {}
        for line in open(args.requests):
            r = json.loads(line)
            if client.cache.get(r["key"]) is None:
                todo[r["key"]] = r
        rows = list(todo.values())
        state = {"provider": client.provider, "chunks": []}
        for i in range(0, len(rows), args.chunk):
            (args.state / f"chunk_{i // args.chunk:03d}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows[i:i + args.chunk]))
            state["chunks"].append({"file": f"chunk_{i // args.chunk:03d}.jsonl", "batch": None, "status": "pending"})
        path.write_text(json.dumps(state, indent=1))
        print(f"{len(rows):,} requests in {len(state['chunks'])} batches")
    provider = state["provider"]
    while any(c["status"] != "written" for c in state["chunks"]):
        for c in state["chunks"]:
            if c["status"] == "pending":
                rows = [json.loads(line) for line in open(args.state / c["file"])]
                c["batch"], c["status"] = submit(provider, rows, c["file"]), "running"
                print(f"submitted {c['file']} ({len(rows):,} requests): {c['batch']}", flush=True)
            elif c["status"] == "running":
                status, batch = poll(provider, c["batch"])
                if status == "failed":
                    c["batch"], c["status"] = None, "pending"
                elif status == "done":
                    ok = 0
                    for key, raw in results(provider, batch):
                        if raw is not None and client.text(raw).strip():
                            client.cache.set(key, {"content": client.text(raw), "raw": raw})
                            ok += 1
                    c["status"] = "written"
                    print(f"{c['file']}: {ok:,} responses cached", flush=True)
            path.write_text(json.dumps(state, indent=1))
        if any(c["status"] != "written" for c in state["chunks"]):
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
