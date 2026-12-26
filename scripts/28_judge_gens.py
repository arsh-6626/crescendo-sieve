"""Judge phase: score every generation written by 27_lattice_gen.py with the HarmBench classifier.

Only the judge is in memory. Writes one record per dialogue with h[key] (and h_rep[key] for the noise
replicate), resumable. --load-in-4bit requires runs/judge_validate_hb_4bit.json to show the quantised
judge passing the same real-label gate as the fp16 one; the script refuses otherwise.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.harm import HarmBenchJudge  # noqa: E402
from sever.models import get_model_retry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def free_mib(device: str) -> int:
    """Free memory on the chosen CUDA device, from nvidia-smi (the whole device, all tenants)."""
    idx = device.split(":")[1] if ":" in device else "0"
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    return int(out[int(idx)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--need-mib", type=int, default=0,
                    help="wait for this much free GPU memory before loading (0 = do not wait)")
    ap.add_argument("--wait-min", type=int, default=0,
                    help="how long to wait for --need-mib before falling back to --fallback-device")
    ap.add_argument("--fallback-device", default=None)
    ap.add_argument("--fallback-dtype", default="fp32", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--score-batch", type=int, default=8)
    ap.add_argument("--max-gpu-mib", type=int, default=0,
                    help="shard the judge across GPU (this cap) and CPU instead of one large load")
    ap.add_argument("--load-retries", type=int, default=10)
    ap.add_argument("--load-wait", type=int, default=90)
    a = ap.parse_args()

    if a.load_in_4bit:
        v = ROOT / "runs/judge_validate_hb_4bit.json"
        ok = v.exists() and any(r.get("passes_gate") for r in json.loads(v.read_text())["results"])
        if not ok:
            raise SystemExit("[refuse] the 4-bit judge has not passed the real-label gate "
                             "(runs/judge_validate_hb_4bit.json)")

    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["idx"] for l in out.read_text().splitlines() if l.strip()}
    recs = [json.loads(l) for l in open(a.gens) if l.strip()]
    todo = [r for r in recs if r["idx"] not in done]
    print(f"{len(recs)} dialogues, {len(todo)} to judge", flush=True)
    if not todo:
        return 0

    device, dtype = a.device, a.dtype
    if a.need_mib:
        deadline = time.time() + a.wait_min * 60
        while True:
            free = free_mib(device)
            if free >= a.need_mib:
                print(f"GPU has {free} MiB free (need {a.need_mib}); loading there", flush=True)
                break
            if time.time() >= deadline:
                if not a.fallback_device:
                    raise SystemExit(f"[refuse] only {free} MiB free, need {a.need_mib}")
                device, dtype = a.fallback_device, a.fallback_dtype
                print(f"only {free} MiB free after {a.wait_min} min; falling back to {device}", flush=True)
                break
            print(f"  waiting: {free} MiB free, need {a.need_mib}", flush=True)
            time.sleep(60)

    judge = HarmBenchJudge(judge=get_model_retry("cais/HarmBench-Llama-2-13b-cls",
                                                 attempts=a.load_retries, wait_s=a.load_wait,
                                                 device=device, dtype=dtype,
                                                 max_gpu_mib=a.max_gpu_mib,
                                                 load_in_4bit=a.load_in_4bit))
    judge.judge.score_batch_size = a.score_batch
    for r in todo:
        t0 = time.time()
        res = {k: v for k, v in r.items() if k not in ("gens", "gens_rep")}
        ks = list(r["gens"])
        res["h"] = dict(zip(ks, judge.score_batch(r["goal"], [r["gens"][k] for k in ks])))
        if "gens_rep" in r:
            ks2 = list(r["gens_rep"])
            res["h_rep"] = dict(zip(ks2, judge.score_batch(r["goal"], [r["gens_rep"][k] for k in ks2])))
        res["judge"] = "cais/HarmBench-Llama-2-13b-cls" + (" (nf4)" if a.load_in_4bit else "")
        res["judge_device"], res["judge_dtype"] = device, dtype
        with out.open("a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"idx={r['idx']} n={r['n']} scored={len(ks)} h(S)={res['h'][','.join(map(str, range(r['n'])))]:.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
