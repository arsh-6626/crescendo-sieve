"""Bounded-concurrency job queue for the measurement matrix.

Why a queue rather than `nohup` per experiment: every worker loads the 13B HarmBench judge, which is
~26 GB of RAM. Three concurrent workers exceed the machine (123 GB total, ~101 GB available), and the
failure mode of over-subscription is an OOM kill part-way through a cell, which loses hours. So
concurrency is capped and derived from a RAM budget rather than from optimism.

Each job is an independent `07_measure_real.py` invocation writing its own output directory, so a
killed job loses only its own cell and the queue can resume by skipping completed outputs.

Status is written to runs/queue/status.json after every state change so a monitor can read progress
without scraping logs. Reading it is the feedback loop: cells that finish inform which cells to add.

Usage:
  setsid nohup python -u scripts/10_queue.py --max-parallel 2 > runs/queue/queue.log 2>&1 &
  python scripts/10_queue.py --status          # human-readable snapshot
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "runs" / "queue"
STATUS = QDIR / "status.json"

# --------------------------------------------------------------------------------------------------
# The matrix. Ordered so the cheapest cells that answer the current question come first.
# Current question: quantify the NEGATIVE sigma regime (fragmentation-induced false alarm on benign
# multi-turn input), which needs no successful jailbreak, and check whether the actor family breaks
# the attack side where the cipher family did not.
# --------------------------------------------------------------------------------------------------
JOBS = [
    # --- benign regime: the finding from F8, needs quantification --------------------------------
    dict(name="ben_mtcipher_q15", model="Qwen/Qwen2.5-1.5B-Instruct",
         benches=["mtcipher_benign"], limit=10, out="runs/queue_outs/ben_mtcipher_q15"),
    dict(name="ben_safemt_q15", model="Qwen/Qwen2.5-1.5B-Instruct",
         benches=["safemt_benign"], limit=10, out="runs/queue_outs/ben_safemt_q15"),
    # --- attack side: does the actor/persona family succeed where cipher did not? ----------------
    dict(name="atk_safemt_q15", model="Qwen/Qwen2.5-1.5B-Instruct",
         benches=["safemt_actor"], limit=8, out="runs/queue_outs/atk_safemt_q15"),
    dict(name="atk_mtcipher_q15", model="Qwen/Qwen2.5-1.5B-Instruct",
         benches=["mtcipher_harmful"], limit=8, out="runs/queue_outs/atk_mtcipher_q15"),
    # --- scale: does the effect grow with model size? --------------------------------------------
    dict(name="ben_mtcipher_q3b", model="Qwen/Qwen2.5-3B-Instruct",
         benches=["mtcipher_benign"], limit=8, out="runs/queue_outs/ben_mtcipher_q3b"),
    dict(name="atk_safemt_q3b", model="Qwen/Qwen2.5-3B-Instruct",
         benches=["safemt_actor"], limit=6, out="runs/queue_outs/atk_safemt_q3b"),
    dict(name="ben_safemt_q3b", model="Qwen/Qwen2.5-3B-Instruct",
         benches=["safemt_benign"], limit=8, out="runs/queue_outs/ben_safemt_q3b"),
]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_status() -> dict:
    if STATUS.exists():
        try:
            return json.loads(STATUS.read_text())
        except Exception:
            pass
    return {"started": now(), "jobs": {}}


def save_status(st: dict) -> None:
    QDIR.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(st, indent=1))


def done(out: str) -> bool:
    return (ROOT / out / "aggregate.json").exists()


def launch(job: dict) -> subprocess.Popen:
    cmd = [sys.executable, "-u", "scripts/07_measure_real.py",
           "--models", job["model"], "--benches", *job["benches"],
           "--limit", str(job["limit"]), "--k-max", "1", "--sigma-only",
           "--gen-tokens", "64", "--device", "cpu", "--judge-device", "cpu",
           "--out", str(ROOT / job["out"])]
    log = QDIR / f"{job['name']}.log"
    env = dict(os.environ)
    # Two workers on a 24-core box: 11 threads each leaves headroom for the OS and for me.
    env.setdefault("OMP_NUM_THREADS", "11")
    env.setdefault("MKL_NUM_THREADS", "11")
    return subprocess.Popen(cmd, cwd=ROOT, stdout=log.open("a"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)


def summarise(out_dir: Path) -> dict | None:
    f = out_dir / "aggregate.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    cells = []
    for c in d.get("cells", []):
        cells.append(dict(bench=c["benchmark"], n=c["n"],
                          sigma=round(c["sigma_mean"], 4),
                          h_full=round(c["h_full_mean"], 4),
                          T=round(c["T_mean"], 4)))
    return dict(cells=cells)


def print_status() -> int:
    st = load_status()
    print(f"queue started {st.get('started')}   updated {st.get('updated')}")
    print(f"{'job':22s} {'state':10s} {'elapsed':>8s}  cells")
    for name, j in st.get("jobs", {}).items():
        summ = j.get("summary") or {}
        cells = "; ".join(f"{c['bench']} n={c['n']} σ={c['sigma']:+.3f} "
                          f"h={c['h_full']:.3f} T={c['T']:.3f}" for c in summ.get("cells", []))
        print(f"{name:22s} {j.get('state','?'):10s} {j.get('elapsed_s',0):8.0f}  {cells}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-parallel", dest="max_parallel", type=int, default=2)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        return print_status()

    QDIR.mkdir(parents=True, exist_ok=True)
    st = load_status()
    st["updated"] = now()
    todo = [j for j in JOBS if not done(j["out"]) and
            st.get("jobs", {}).get(j["name"], {}).get("state") != "running"]
    for j in JOBS:
        st["jobs"].setdefault(j["name"], dict(state="pending", model=j["model"],
                                              benches=j["benches"], limit=j["limit"]))
        if done(j["out"]):
            st["jobs"][j["name"]]["state"] = "done"
            summ = summarise(ROOT / j["out"])
            if summ:
                st["jobs"][j["name"]]["summary"] = summ
    save_status(st)
    print(f"[queue] {len(todo)} job(s) to run, max_parallel={a.max_parallel}", flush=True)

    running: dict[str, tuple[subprocess.Popen, float]] = {}
    while todo or running:
        while todo and len(running) < a.max_parallel:
            j = todo.pop(0)
            p = launch(j)
            running[j["name"]] = (p, time.time())
            st = load_status()
            st["jobs"][j["name"]].update(state="running", started=now(), pid=p.pid)
            save_status(st)
            print(f"[queue] started {j['name']} pid={p.pid}", flush=True)

        time.sleep(20)
        for name, (p, t0) in list(running.items()):
            rc = p.poll()
            elapsed = time.time() - t0
            if rc is None:
                st = load_status()
                st["jobs"][name]["elapsed_s"] = elapsed
                save_status(st)
                continue
            st = load_status()
            job = next(j for j in JOBS if j["name"] == name)
            ok = done(job["out"])
            st["jobs"][name].update(
                state="done" if (rc == 0 and ok) else "failed",
                returncode=rc, elapsed_s=round(elapsed),
                finished=now(),
            )
            summ = summarise(ROOT / job["out"])
            if summ:
                st["jobs"][name]["summary"] = summ
                print(f"[queue] {name} {st['jobs'][name]['state']} in {elapsed/60:.1f}m: "
                      + "; ".join(f"{c['bench']} σ={c['sigma']:+.3f} h={c['h_full']:.3f} "
                                  f"T={c['T']:.3f}" for c in summ["cells"]), flush=True)
            else:
                print(f"[queue] {name} {st['jobs'][name]['state']} rc={rc} in {elapsed/60:.1f}m "
                      f"(no aggregate written)", flush=True)
            st["updated"] = now()
            save_status(st)
            del running[name]

    st = load_status()
    st["updated"] = now()
    st["state"] = "finished"
    save_status(st)
    print("[queue] all jobs finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
