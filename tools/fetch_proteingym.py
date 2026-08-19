# -*- coding: utf-8 -*-
"""
fetch_proteingym.py — robust threaded downloader for ProteinGym DMS assays
==========================================================================
Downloads the 217 ProteinGym DMS substitution CSVs from
`viral-data-safety/evaluation-datasets` (HuggingFace) into
`data/proteingym_dms/<assay>.csv`.

Design for flaky/proxied networks (e.g. behind the GFW):
  * browser User-Agent (urllib's default UA is blocked -> 403/timeout),
  * per-file retries with exponential backoff,
  * 8 concurrent workers,
  * progress journal `data/fetch_progress.jsonl` + summary `data/fetch_status.json`.

Run:  python tools/fetch_proteingym.py [--limit N] [--workers 8] [--out data/proteingym_dms]
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
TREE_URL = (f"{HF_ENDPOINT}/api/datasets/viral-data-safety/evaluation-datasets/"
            f"tree/main/proteingym_dms")
BASE = (f"{HF_ENDPOINT}/datasets/viral-data-safety/evaluation-datasets/"
        f"resolve/main/proteingym_dms")


def _get(url: str, timeout: int = 60, retries: int = 6):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA,
                                                       "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(2 ** i, 30))
    raise last


def fetch_tree() -> list:
    cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "pg_tree.json")
    try:
        raw = _get(TREE_URL)
        d = json.loads(raw.decode("utf-8"))
        # new HF format: {"data": {"pages": {"tree": [...]}}}; old: list
        if isinstance(d, dict):
            pages = d.get("data", {}).get("pages", {})
            d = pages.get("tree", [])
        files = []
        for f in d:
            p = f.get("path", "")
            if p.lower().endswith(".csv"):
                files.append({"name": os.path.basename(p), "size": f.get("size", 0)})
        if files:
            with open(cache, "w") as fh:
                json.dump(files, fh)
            return files
    except Exception as e:  # noqa: BLE001
        print(f"[fetch] tree API failed ({type(e).__name__}); "
              f"trying cached manifest", flush=True)
    if os.path.isfile(cache):
        files = json.load(open(cache))
        if files:
            print(f"[fetch] using cached manifest ({len(files)} files)", flush=True)
            return files
    raise RuntimeError("tree API unreachable and no cached manifest")


def download_one(item: dict, outdir: str, progress_log: str):
    name = item["name"]
    dest = os.path.join(outdir, name)
    if os.path.isfile(dest) and os.path.getsize(dest) == item.get("size", 0) \
            and item.get("size"):
        _log(progress_log, {"name": name, "status": "exists",
                            "size": item.get("size")})
        return name, "exists"
    try:
        data = _get(f"{BASE}/{name}")
        with open(dest, "wb") as f:
            f.write(data)
        _log(progress_log, {"name": name, "status": "ok", "bytes": len(data)})
        return name, "ok"
    except Exception as e:  # noqa: BLE001
        _log(progress_log, {"name": name, "status": "fail", "error": str(e)[:120]})
        return name, "fail"


def _log(path: str, row: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all 217")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data/proteingym_dms")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    outdir = os.path.join(root, args.out)
    os.makedirs(outdir, exist_ok=True)
    progress_log = os.path.join(root, "data", "fetch_progress.jsonl")
    os.makedirs(os.path.dirname(progress_log), exist_ok=True)

    print(f"[fetch] tree from {TREE_URL}")
    try:
        files = fetch_tree()
    except Exception as e:  # noqa: BLE001
        print(f"[fetch] FATAL: {e}; retry later (rc=3)", flush=True)
        return 3
    print(f"[fetch] found {len(files)} DMS CSVs")
    if args.limit:
        files = files[: args.limit]
    files.sort(key=lambda f: f["size"])          # small first: fast early wins

    ok = fail = exist = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, it, outdir, progress_log): it["name"]
                for it in files}
        for i, fut in enumerate(as_completed(futs), 1):
            name, status = fut.result()
            ok += status == "ok"; fail += status == "fail"; exist += status == "exists"
            if i % 10 == 0 or i == len(files):
                print(f"[fetch] {i}/{len(files)}  ok={ok} exist={exist} fail={fail} "
                      f"({(time.time()-t0)/60:.1f} min)", flush=True)

    status = {"total": len(files), "ok": ok, "exist": exist, "fail": fail,
              "minutes": round((time.time() - t0) / 60, 2),
              "outdir": outdir}
    json.dump(status, open(os.path.join(root, "data", "fetch_status.json"), "w"),
              indent=2)
    print(f"[fetch] DONE {status}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
