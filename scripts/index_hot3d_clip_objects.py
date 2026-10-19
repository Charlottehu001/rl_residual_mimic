"""Index which objects each HOT3D train clip contains, and how far each moved
between the first and last frame, using HTTP range reads (no full download).

Clip *selection* only (GT design-time use approved 2026-10-18); outputs never
enter RGB-arm inference.

usage: python index_hot3d_clip_objects.py CLIP_SPLITS_JSON OUT_JSONL [N_THREADS]
"""
import json
import os
import re
import sys
import tarfile
import io
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/"
TAIL = 2 << 20


HEAD = 4 << 20


def get(url, start, end):
    """Range read via curl (urllib gave frequent IncompleteRead on the HF CDN)."""
    hdr = tempfile.NamedTemporaryFile(suffix=".hdr")
    r = subprocess.run(["curl", "-sSfL", "--retry", "3", "--max-time", "60", "-D", hdr.name,
                        "-r", f"{start}-{end}", url], capture_output=True, check=True)
    headers = {}
    for line in open(hdr.name, encoding="latin1").read().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().title()] = v.strip()
    size = int(headers["Content-Range"].split("/")[1])
    if len(r.stdout) != min(end, size - 1) - start + 1:
        raise RuntimeError(f"short read {len(r.stdout)}")
    return r.stdout, headers


def head_objects(url):
    """Read the first frame's objects.json from the first HEAD bytes."""
    data, _ = get(url, 0, HEAD - 1)
    tar = tarfile.open(fileobj=io.BytesIO(data), mode="r|")
    for m in tar:
        if m.name.endswith(".objects.json"):
            return m.name, json.load(tar.extractfile(m))
    raise RuntimeError("no objects.json in head")


def tail_objects(url):
    _, h = get(url, 0, 0)
    size = int(h["Content-Range"].split("/")[1])
    start = max(0, size - TAIL)
    start -= start % 512
    data, _ = get(url, start, size - 1)
    best = None
    for off in range(0, len(data) - 512, 512):
        name = data[off:off + 100].split(b"\0")[0]
        if re.fullmatch(rb"\d{6}\.objects\.json", name):
            best = off
    if best is None:
        raise RuntimeError("no objects.json in tail")
    tar = tarfile.open(fileobj=io.BytesIO(data[best:]), mode="r|")
    m = next(iter(tar))
    return m.name, json.load(tar.extractfile(m)), size


def poses(objs):
    return {k: v[0]["T_world_from_object"]["translation_xyz"] for k, v in objs.items()}


def one(cid, tries=3):
    for k in range(tries):
        r = _one(cid)
        if "error" not in r:
            return r
    return r


def _one(cid):
    url = ROOT + f"clip-{cid:06d}.tar"
    try:
        n0, o0 = head_objects(url)
        n1, o1, size = tail_objects(url)
        p0, p1 = poses(o0), poses(o1)
        disp = {k: sum((a - b) ** 2 for a, b in zip(p0[k], p1[k])) ** 0.5 for k in p0 if k in p1}
        return {"clip": cid, "first": n0, "last": n1, "bytes": size,
                "objects_first": sorted(p0, key=int), "objects_last": sorted(p1, key=int),
                "start_end_disp_m": disp}
    except Exception as e:  # keep failures in the index
        return {"clip": cid, "error": repr(e)}


def main(splits, out, threads=6):
    ids = json.load(open(splits))["train"]["Aria"]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["clip"] for l in open(out) if '"error"' not in l}
    todo = [c for c in ids if c not in done]
    print(len(ids), "train Aria clips;", len(todo), "to index", flush=True)
    with open(out, "a") as f, ThreadPoolExecutor(int(threads)) as ex:
        for i, r in enumerate(as_completed(ex.submit(one, c) for c in todo)):
            r = r.result()
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 50 == 0:
                print(i, r.get("clip"), r.get("error", "ok"), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
