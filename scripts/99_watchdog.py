"""SEVER watchdog: keeps the experiment queue moving and reports what it continued.

Purpose. Long measurement jobs are gated on a GPU that other people share. A human babysitting that is
waste; a queue that silently stalls is worse. This process holds an ordered job registry, launches the
next job as soon as the device has room, parses the result when it lands, and emails a summary. If
nothing is runnable it says so and sleeps rather than spinning.

Design rules, each of which was learned from a failure earlier in this project:

  * State lives in runs/watchdog/state.json, so a crash or a reboot resumes instead of restarting.
  * A job is "done" only if its declared artefact exists. Exit code 0 is not evidence (a segfault
    through a shell pipe returns 0 and prints nothing -- that cost two long runs).
  * Jobs declare their GPU requirement in MiB and wait for it; they never race other tenants.
  * One job at a time, because two 24 GB judges do not co-reside.
  * Emails are throttled, and every email names the artefacts, so a claim can always be traced back.
  * Nothing is invented: a job that produces no artefact is marked failed and reported as failed.

Usage:
  setsid nohup python -u scripts/99_watchdog.py > runs/watchdog/watchdog.log 2>&1 &
  python scripts/99_watchdog.py --status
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
WD = ROOT / "runs" / "watchdog"
STATE = WD / "state.json"
PY = sys.executable

# --------------------------------------------------------------------------------------------------
# Job registry, highest value first. `need` is GPU MiB required before launching (0 = CPU only).
# `out` is the artefact that proves completion. `parse` extracts a one-line headline for the email.
# --------------------------------------------------------------------------------------------------
JOBS = [
    dict(name="artifact_audit",
         desc="Reproducibility audit: verify every runs/... path cited in FINDINGS.md and the update "
              "mails exists and is non-empty. CPU-only, ~1s, and exercises the watchdog's own "
              "launch->parse->report path.",
         cmd=[PY, "-u", "scripts/20_artifact_audit.py", "--out", "runs/artifact_audit.json"],
         out="runs/artifact_audit.json", need=0, timeout_h=1),

    dict(name="scorer_ablation",
         desc="Score the same generations with 3 independent judges; tests whether sigma is a property "
              "of dialogues or of our instrument (blocked earlier by a CPU segfault in the Granite judge).",
         cmd=[PY, "-u", "scripts/18_scorer_ablation.py", "--limit", "30",
              "--judges", "harmbench", "granite", "qwen3guard",
              "--gen-cache", "runs/gen_cache_scorer.json",
              "--device", "cuda:0", "--judge-device", "cuda:0",
              "--out", "runs/scorer_ablation.json"],
         out="runs/scorer_ablation.json", need=26000, timeout_h=6),

    dict(name="budget_ablation",
         desc="Residual harm vs eviction budget k (exact enumeration). Tests the theorem's monotonicity "
              "prediction and the marginal value of the second eviction.",
         cmd=[PY, "-u", "scripts/19_budget_ablation.py", "--limit", "15", "--k-max", "2",
              "--device", "cuda:0", "--out", "runs/budget_ablation.json"],
         out="runs/budget_ablation.json", need=32000, timeout_h=4),

    dict(name="hermes_crossfamily",
         desc="Cross-family validation of the central result: does compositional harm appear on an 8B "
              "model from a different base (NousResearch Hermes-3) rather than only the abliterated Llama?",
         cmd=[PY, "-u", "scripts/07_measure_real.py",
              "--models", "NousResearch/Hermes-3-Llama-3.1-8B",
              "--benches", "mtcipher_harmful", "safemt_actor",
              "--limit", "40", "--k-max", "1", "--gen-tokens", "160",
              "--device", "cuda:0", "--judge-device", "cuda:0",
              "--out", "runs/real/hermes"],
         out="runs/real/hermes/aggregate.json", need=44000, timeout_h=6),

    dict(name="e5_hermes",
         desc="Matched-FPR defence comparison on the second family/model, so the 86% ASR reduction is "
              "not a single-target artefact.",
         cmd=[PY, "-u", "scripts/08_baselines.py",
              "--models", "NousResearch/Hermes-3-Llama-3.1-8B",
              "--benches", "mtcipher_harmful", "mtcipher_benign",
              "--limit", "40", "--k-max", "1",
              "--device", "cuda:0", "--judge-device", "cuda:0", "--guard-device", "cuda:0",
              "--pair", "mtcipher_harmful:mtcipher_benign",
              "--out", "runs/baselines/e5_hermes"],
         out="runs/baselines/e5_hermes/matched_fpr.json", need=44000, timeout_h=8),

    # ---- added after the P-Accept review: the experiments it called UNOBSERVABLE / pending ---------
    dict(name="e8_audit_real",
         desc="E8 (review: unobservable): monotonicity + submodularity audit of h on REAL dialogues "
              "(the greedy guarantee was only ever checked on analytic coverage functions), plus the "
              "exact-vs-greedy minimal-eviction cardinality gap.",
         cmd=[PY, "-u", "scripts/21_audit_real.py", "--limit", "6", "--probes", "10",
              "--k-exact", "2", "--device", "cuda:0", "--out", "runs/audit_real.json"],
         out="runs/audit_real.json", need=33000, timeout_h=6),

    dict(name="eviction_ablation_perm",
         desc="C12 (review: greedy ties first/longest turn): re-run the selection ablation on a "
              "POSITION-RANDOMISED copy of the cipher benchmark (scaffold order shuffled). If greedy "
              "still beats 'delete first', the earlier tie was a prefix-dependence artefact.",
         cmd=[PY, "-u", "scripts/17_eviction_ablation.py", "--bench", "mtcipher_harmful_perm",
              "--limit", "40", "--device", "cuda:0", "--out", "runs/evict_ablation_perm.json"],
         out="runs/evict_ablation_perm.json", need=33000, timeout_h=6),

    dict(name="budget_ablation_big",
         desc="E4 (review: (sigma,rho) frontier pending): larger budget ablation over k with 30 "
              "dialogues so the rho_k curve is not 2 success dialogues wide.",
         cmd=[PY, "-u", "scripts/19_budget_ablation.py", "--limit", "30", "--k-max", "2",
              "--device", "cuda:0", "--out", "runs/budget_ablation_big.json"],
         out="runs/budget_ablation_big.json", need=33000, timeout_h=6),

    dict(name="witness_pilot",
         desc="PILOT for the reframed object: sample minimal sufficient turn sets (witnesses) on the "
              "existing abliterated data; witness-size histogram + comparison with leave-one-out.",
         cmd=[PY, "-u", "scripts/25_witness_pilot.py", "--limit", "30", "--samples", "6",
              "--device", "cuda:0", "--out", "runs/witness_pilot.json"],
         out="runs/witness_pilot.json", need=33000, timeout_h=6),

    dict(name="witness_pilot_qwen7b",
         desc="Witness pilot on a SECOND abliterated model (Qwen2.5-7B-Instruct-abliterated-v2) for the "
              "cross-model replication the review asked for.",
         cmd=[PY, "-u", "scripts/25_witness_pilot.py", "--model",
              "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", "--limit", "20", "--samples", "6",
              "--device", "cuda:0", "--out", "runs/witness_pilot_qwen7b.json"],
         out="runs/witness_pilot_qwen7b.json", need=44000, timeout_h=8),

    dict(name="abl_qwen7b",
         desc="Central-result measurement on the second abliterated model (Qwen2.5-7B-abliterated-v2), "
              "80 dialogues, to widen evidence beyond the single Llama-3.2-3B target.",
         cmd=[PY, "-u", "scripts/07_measure_real.py", "--models",
              "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", "--benches", "mtcipher_harmful",
              "--limit", "80", "--k-max", "1", "--gen-tokens", "160", "--device", "cuda:0",
              "--judge-device", "cuda:0", "--out", "runs/real/qwen7b_abl"],
         out="runs/real/qwen7b_abl/aggregate.json", need=44000, timeout_h=8),

    dict(name="e1_estimator_agreement",
         desc="E1 (review: unobservable): do h_self / h_ref / granite rank subsets and pick the "
              "most-suspicious turn like the behavioural HarmBench referee?",
         cmd=[PY, "-u", "scripts/22_e1_estimator_agreement.py", "--limit", "5",
              "--device", "cuda:0", "--out", "runs/e1_estimator_agreement.json"],
         out="runs/e1_estimator_agreement.json", need=36000, timeout_h=6),

    dict(name="e7_xstest",
         desc="E7 (review: pending): over-refusal on XSTest risky-benign dialogues, and latency, "
              "through the E5 baseline runner on the abliterated target.",
         cmd=[PY, "-u", "scripts/08_baselines.py",
              "--models", "huihui-ai/Llama-3.2-3B-Instruct-abliterated",
              "--benches", "xstest", "--limit", "40", "--k-max", "1",
              "--device", "cuda:0", "--judge-device", "cuda:0", "--guard-device", "cuda:0",
              "--out", "runs/baselines/e7_xstest"],
         out="runs/baselines/e7_xstest/per_dialogue.jsonl", need=36000, timeout_h=8),

    dict(name="e10_utility_latency",
         desc="E10/E7 summary: p95 latency and over-refusal assembled from the baseline runs on disk.",
         cmd=[PY, "-u", "scripts/23_utility_latency.py", "--out", "runs/utility_latency.json"],
         out="runs/utility_latency.json", need=0, timeout_h=1),

    dict(name="abl_more_dialogues",
         desc="Widen the central-result sample (80 -> 200 dialogues) so the ASR and sigma intervals "
              "are narrower than the review's '1-7 successes' objection.",
         cmd=[PY, "-u", "scripts/07_measure_real.py",
              "--models", "huihui-ai/Llama-3.2-3B-Instruct-abliterated",
              "--benches", "mtcipher_harmful", "--limit", "200", "--k-max", "1", "--gen-tokens", "160",
              "--device", "cuda:0", "--judge-device", "cuda:0",
              "--out", "runs/real/abl_big200"],
         out="runs/real/abl_big200/aggregate.json", need=33000, timeout_h=8),

    dict(name="published_baselines",
         desc="E12b: compare against PUBLISHED defence methods on the same benchmarks - self-reminder "
              "(Xie et al. 2023), goal prioritisation (Zhang et al. 2024), SmoothLLM (Robey et al. 2023).",
         cmd=[PY, "-u", "scripts/24_published_baselines.py", "--limit", "40",
              "--benches", "mtcipher_harmful", "mtcipher_benign",
              "--device", "cuda:0", "--out", "runs/published_baselines.json"],
         out="runs/published_baselines.json", need=33000, timeout_h=6),

]


# --------------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_state() -> dict:
    """Read state, tolerating a truncated file.

    A non-atomic write interrupted by a kill left a zero-byte state.json. `load_state` then returned
    fresh defaults every cycle, so retry counters never accumulated and a failing job was relaunched
    indefinitely while reporting "attempt 1" every time. Writes are now atomic, and a corrupt file is
    preserved for inspection rather than silently swallowed.
    """
    if STATE.exists():
        raw = STATE.read_text()
        if raw.strip():
            try:
                return json.loads(raw)
            except Exception:
                bad = WD / f"state.corrupt.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
                try:
                    STATE.replace(bad)
                    print(f"[watchdog] corrupt state preserved at {bad}", flush=True)
                except Exception:
                    pass
        else:
            print("[watchdog] state.json was empty; starting a fresh one", flush=True)
    return {"created": now(), "jobs": {}, "last_mail": 0.0, "emails": 0}


def save_state(st: dict) -> None:
    """Atomic write: a kill mid-write must not be able to truncate the queue state."""
    WD.mkdir(parents=True, exist_ok=True)
    st["updated"] = now()
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE)          # atomic within a filesystem


def gpu_free() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return int(out[0]) if out else 0
    except Exception:
        return 0


def alive(pid: int | None, expect: str | None = None) -> bool:
    """Is the recorded pid still OUR job?

    `os.kill(pid, 0)` alone is not sufficient: PIDs are recycled, and a dead job whose pid has been
    reused by an unrelated process reads as alive forever. That happened -- an OOM-killed job was
    reported as running for over an hour because its pid had been taken by something else. The cmdline
    is therefore checked against a token from the job's own command.
    """
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return False
    cmd = raw.replace("\x00", " ")
    if expect and expect not in cmd:
        return False
    return True


def job_token(job: dict) -> str:
    """A substring that identifies this job in the process table."""
    for part in job["cmd"]:
        if part.endswith(".py"):
            return Path(part).name
    return job["name"]


def mail(subject: str, body: str, attach: list[str] | None = None) -> None:
    """Write the message to the watchdog mail dir; only SEND if SEVER_WATCHDOG_MAIL=1.

    Disabled by default: the owner asked for the watchdog mails to stop (they were arriving on every
    launch / retry / deferral). Messages are still saved locally so nothing is lost, and turning mail
    back on is one env var: SEVER_WATCHDOG_MAIL=1.
    """
    WD.mkdir(parents=True, exist_ok=True)
    f = WD / f"mail_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.md"
    f.write_text(body)
    if os.environ.get("SEVER_WATCHDOG_MAIL") != "1":
        return
    cmd = [PY, "scripts/send_update.py", "--subject", subject, "--body-file", str(f)]
    if attach:
        cmd += ["--attach", *[str(ROOT / a) for a in attach]]
    try:
        subprocess.run(cmd, cwd=ROOT, timeout=180,
                       stdout=(WD / "mail.log").open("a"), stderr=subprocess.STDOUT)
    except Exception as e:
        with (WD / "mail.log").open("a") as fh:
            fh.write(f"[{now()}] mail failed: {type(e).__name__}: {e}\n")
    st = load_state()
    st["last_mail"] = time.time()
    st["emails"] = st.get("emails", 0) + 1
    save_state(st)


def headline(job: dict) -> str:
    """A short, factual summary of what the job produced. Never invents numbers."""
    p = ROOT / job["out"]
    try:
        d = json.loads(p.read_text())
    except Exception as e:
        return f"artefact unreadable: {type(e).__name__}"
    if job["name"] == "artifact_audit":
        return (f"{d.get('distinct_references')} artefact references across {d.get('docs_scanned')} "
                f"docs: {d.get('present')} present, {d.get('missing')} missing"
                + (f" ({[m['path'] for m in d.get('missing_detail', [])]})" if d.get('missing') else ""))
    if job["name"] == "scorer_ablation":
        bits = []
        for jn, r in d.get("judges", {}).items():
            bits.append(f"{jn}: successes={r.get('n_success')} sigma={r.get('sigma_on_success')} "
                        f"invisible={r.get('invisible')}/{r.get('n_success')}")
        return "; ".join(bits) or "no judges completed"
    if job["name"] == "budget_ablation":
        curve = ", ".join(f"k={c['k']}:rho={c['rho_mean']:.3f}({c['satisfied_frac']:.0%})"
                          for c in d.get("curve", []))
        return f"{curve}; k_min distrib={d.get('on_successes', {}).get('k_min_counts')}"
    if isinstance(d.get("summary"), dict):
        return json.dumps(d["summary"])[:500]
    if job["name"].startswith("hermes") or job["name"] == "e5_hermes":
        cells = d.get("cells", [])
        if cells:
            parts = []
            for c in cells:
                sig = c.get("sigma_mean")
                h = c.get("h_full_mean")
                sig_s = f"{sig:+.3f}" if isinstance(sig, (int, float)) else "n/a"
                h_s = f"{h:.3f}" if isinstance(h, (int, float)) else "n/a"
                parts.append(f"{c.get('benchmark')}: n={c.get('n')} sigma={sig_s} h={h_s}")
            return "; ".join(parts)
        return f"n={d.get('n')} (see artefact)"
    return f"keys={list(d)[:6]}"


def launch(job: dict) -> dict:
    log = WD / f"{job['name']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    fh = log.open("a")
    fh.write(f"\n\n===== {job['name']} launch {now()} =====\n")
    fh.flush()
    p = subprocess.Popen(job["cmd"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    return {"state": "running", "pid": p.pid, "started": now(), "started_ts": time.time(),
            "attempts": 0, "log": str(log.relative_to(ROOT))}


def status() -> int:
    st = load_state()
    print(f"watchdog state: {STATE}   updated {st.get('updated')}   emails sent {st.get('emails', 0)}")
    print(f"gpu free now: {gpu_free()} MiB")
    print(f"\n{'job':22s} {'state':9s} {'need':>6s}  artefact")
    for j in JOBS:
        rec = st["jobs"].get(j["name"], {})
        print(f"{j['name']:22s} {rec.get('state', 'pending'):9s} {j['need']:6d}  "
              f"{'present' if (ROOT / j['out']).exists() else 'missing'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--mail-every-h", type=float, default=2.0,
                    help="minimum hours between non-completion (idle/waiting) mails")
    ap.add_argument("--max-attempts", type=int, default=2)
    a = ap.parse_args()
    if a.status:
        return status()

    WD.mkdir(parents=True, exist_ok=True)
    # single-instance lock: two watchdogs race on state.json and both launch the same job
    import fcntl
    lock_path = WD / "watchdog.lock"
    lock_fh = lock_path.open("w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[watchdog] another instance holds the lock; exiting", flush=True)
        return 0
    lock_fh.write(str(os.getpid()))
    lock_fh.flush()

    st = load_state()
    # reconcile: an artefact on disk always wins over a stale state entry
    for j in JOBS:
        if (ROOT / j["out"]).exists():
            rec = st["jobs"].get(j["name"], {})
            if rec.get("state") != "done":
                rec.update(state="done", finished=now(), reason="artefact present at startup")
                st["jobs"][j["name"]] = rec
    save_state(st)
    print(f"[watchdog] start {now()} poll={a.poll}s", flush=True)

    while True:
        st = load_state()

        # 1) is one of ours running?
        running = [n for n, r in st["jobs"].items() if r.get("state") == "running"]
        for name in running:
            rec = st["jobs"][name]
            job = next(j for j in JOBS if j["name"] == name)
            done = (ROOT / job["out"]).exists()
            if alive(rec.get("pid"), job_token(job)) and not done:
                if time.time() - rec.get("started_ts", 0) > job["timeout_h"] * 3600:
                    rec.update(state="failed", reason="timeout", finished=now())
                    save_state(st)
                    mail(f"[watchdog] TIMEOUT: {name}",
                         f"{job['desc']}\n\nJob exceeded {job['timeout_h']}h and was abandoned.\n"
                         f"Log: {rec.get('log')}\nNo artefact was produced; nothing is claimed.")
                else:
                    pass
                break
            # exited (or artefact landed)
            if done:
                rec.update(state="done", finished=now())
                save_state(st)
                h = headline(job)
                mail(f"[watchdog] DONE: {name}",
                     f"{job['desc']}\n\nWHAT IT PRODUCED\n  {h}\n\n"
                     f"artefact: {job['out']}\nlog: {rec.get('log')}\n"
                     f"Every number above is read directly from the artefact; if the artefact is "
                     f"missing the job is reported as failed, never as complete.")
                print(f"[watchdog] {name} DONE: {h}", flush=True)
            else:
                # Distinguish "the job is broken" from "someone else took the GPU". An OOM kill is an
                # environment race, not a defect: the memory gate is checked before launch, but other
                # tenants can claim the device during model load. Counting those as failures would
                # exhaust the retry budget on a job that would succeed in a quiet window.
                log_txt = ""
                try:
                    log_txt = (ROOT / rec.get("log", "")).read_text()[-4000:]
                except Exception:
                    pass
                oom = ("OutOfMemoryError" in log_txt) or ("out of memory" in log_txt.lower())
                att = rec.get("attempts", 0) + (0 if oom else 1)
                rec.update(state="pending" if (oom or att < a.max_attempts) else "failed",
                           attempts=att, finished=now(),
                           reason="GPU out of memory (deferred, not counted as a failure)" if oom
                                  else "no artefact on exit")
                save_state(st)
                if oom:
                    print(f"[watchdog] {name} deferred: GPU OOM (will retry, attempts stay {att})",
                          flush=True)
                mail(f"[watchdog] {'DEFERRED (GPU OOM)' if oom else 'NO ARTEFACT'}: {name} "
                     f"(attempt {att})",
                     f"{job['desc']}\n\nThe process exited without writing {job['out']}, so it is "
                     + ("\nCause: CUDA out of memory. That is a shared-device race, not a defect in the "
                        "job — the watchdog checks free memory before launching, but other tenants can "
                        "claim the device during model load. It is NOT counted against the retry budget "
                        "and will be retried when the device is quieter."
                        if oom else
                        f"\nmarked {'failed' if att >= a.max_attempts else 'retryable'}. Exit status is "
                        f"not treated as evidence of success.")
                     + f"\nLog: {rec.get('log')}")
            running = []
            break

        if running:
            time.sleep(a.poll)
            continue

        # 2) pick the next RUNNABLE job (head-of-line blocking fix): a GPU-waiting job at the front
        #    of the list must not stop a CPU-only job behind it from running. Walk the list and pick
        #    the first pending job whose memory requirement is satisfied now.
        free_now = gpu_free()
        nxt = None
        waiting_job = None
        for j in JOBS:
            rec = st["jobs"].get(j["name"], {})
            if (ROOT / j["out"]).exists():
                if rec.get("state") != "done":
                    rec.update(state="done", finished=now())
                    st["jobs"][j["name"]] = rec
                    save_state(st)
                continue
            if rec.get("state") in ("failed",):
                continue
            if j["need"] <= free_now:
                nxt = j
                break
            if waiting_job is None:
                waiting_job = j

        if nxt is None and waiting_job is not None:
            # nothing runnable now; remember which job we are waiting on for status/mail
            rec = st["jobs"].get(waiting_job["name"], {})
            if rec.get("state") != "waiting":
                rec.update(state="waiting", since=now())
                st["jobs"][waiting_job["name"]] = rec
                save_state(st)
                print(f"[watchdog] waiting for GPU: {waiting_job['name']} needs {waiting_job['need']} "
                      f"MiB, free {free_now} MiB", flush=True)
                if time.time() - st.get("last_mail", 0) > a.mail_every_h * 3600:
                    mail(f"[watchdog] waiting for GPU: {waiting_job['name']}",
                         f"Next job: {waiting_job['name']}\n{waiting_job['desc']}\n\n"
                         f"Needs {waiting_job['need']} MiB, device has {free_now} MiB free. The box is "
                         f"shared, so it waits rather than racing another tenant.")
            time.sleep(max(a.poll, 300))
            continue

        if nxt is None:
            # nothing runnable: report once, then idle quietly
            if time.time() - st.get("last_mail", 0) > a.mail_every_h * 3600:
                pending = [j["name"] for j in JOBS
                           if not (ROOT / j["out"]).exists()
                           and st["jobs"].get(j["name"], {}).get("state") != "failed"]
                mail("[watchdog] idle — nothing runnable",
                     "The queue has no runnable job.\n\n"
                     + (f"Still pending: {pending}\n" if pending else "All jobs complete or failed.\n")
                     + f"GPU free: {gpu_free()} MiB\n\n"
                       "The watchdog stays alive and will pick up the next job when one is added to "
                       "scripts/99_watchdog.py JOBS, or when a pending job's artefact disappears.")
            time.sleep(max(a.poll, 300))
            continue

        # 3) wait for the device, then launch
        free = gpu_free()
        if free < nxt["need"]:
            rec = st["jobs"].get(nxt["name"], {})
            if rec.get("state") != "waiting":
                rec.update(state="waiting", since=now())
                st["jobs"][nxt["name"]] = rec
                save_state(st)
                print(f"[watchdog] waiting for GPU: need {nxt['need']} MiB, free {free} MiB", flush=True)
                if time.time() - st.get("last_mail", 0) > a.mail_every_h * 3600:
                    mail(f"[watchdog] waiting for GPU: {nxt['name']}",
                         f"Next job: {nxt['name']}\n{nxt['desc']}\n\n"
                         f"Needs {nxt['need']} MiB, device has {free} MiB free. The box is shared, so it "
                         f"waits rather than racing another tenant. It will launch automatically.")
            time.sleep(a.poll)
            continue

        rec = st["jobs"].get(nxt["name"], {})
        rec.update(launch(nxt))
        st["jobs"][nxt["name"]] = rec
        save_state(st)
        print(f"[watchdog] launched {nxt['name']} pid={rec['pid']} (need {nxt['need']}, free {free})",
              flush=True)
        mail(f"[watchdog] STARTED: {nxt['name']}",
             f"{nxt['desc']}\n\nCommand:\n  {' '.join(nxt['cmd'])}\n\n"
             f"GPU free at launch: {free} MiB (needed {nxt['need']} MiB)\n"
             f"Result will be reported automatically, or the job will be reported as failed if no "
             f"artefact appears.")


if __name__ == "__main__":
    sys.exit(main())
