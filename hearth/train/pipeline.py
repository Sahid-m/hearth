"""End-to-end specialist pipeline: data -> lora -> exam -> register -> (promote).

    python -m hearth.train.pipeline --kind commit_msg [--promote] [--skip-data] [--adapter-id ad_xxx] [--new]

Every stage is skipped if its output already exists, so rerunning after a crash or a yield continues where it
stopped. Without --adapter-id the latest unfinished run for the kind is resumed (use --new to force a fresh one).
LoRA training runs as a subprocess on TRAIN_GPU; SIGTERM is forwarded to it and the pipeline exits 75 if it yielded.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from hearth.common import config, db
from hearth.common.schema import AdapterInfo, AdapterStatus, Kind

EXIT_YIELDED = 75
DEFAULT_N = {Kind.commit_msg: 600, Kind.summarize: 400, Kind.component: 700}


def log(msg: str) -> None:
    print(f"[pipeline] {msg}", file=sys.stderr, flush=True)


def dataset_dir(kind: Kind) -> Path:
    return config.DATA_DIR / "datasets" / str(kind)


def dataset_ready(d: Path) -> bool:
    return (d / "train.jsonl").exists() and (d / "test.jsonl").exists() and (d / "train.jsonl").stat().st_size > 0


def find_resumable(kind: Kind, adapter_root: Path) -> str | None:
    best = None
    for p in adapter_root.glob("ad_*/pipeline.json"):
        try:
            st = json.loads(p.read_text())
        except Exception:
            continue
        if st.get("kind") == str(kind) and not st.get("registered"):
            if best is None or st.get("created", 0) > best[0]:
                best = (st.get("created", 0), p.parent.name)
    return best[1] if best else None


class State:
    def __init__(self, run_dir: Path, kind: Kind):
        self.path = run_dir / "pipeline.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "kind": str(kind), "created": time.time(), "stages": {}}

    def mark(self, stage: str, **info) -> None:
        self.data["stages"][stage] = {"done": time.time(), **info}
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))


def run_lora(kind: Kind, data: Path, run_dir: Path, extra: list[str]) -> int:
    cmd = [sys.executable, "-m", "hearth.train.lora", "--kind", str(kind), "--data", str(data), "--out", str(run_dir)]
    if any(run_dir.glob("checkpoint-*")):
        cmd.append("--resume")
    cmd += extra
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", str(config.TRAIN_GPU))  # never spill onto other GPUs
    log(f"train: {' '.join(cmd)} (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']})")
    # Same process group on purpose: the engine's group SIGKILL must reach the trainer too. A group SIGTERM plus our
    # forwarded one arrives twice; lora ignores a repeat within 10 s, so the checkpoint is still written.
    proc = subprocess.Popen(cmd, env=env)

    def forward(signum, frame):  # noqa: ARG001
        log(f"signal {signum}: forwarding to trainer pid {proc.pid}")
        try:
            proc.send_signal(signum)
        except ProcessLookupError:
            pass

    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        return proc.wait()
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def register_candidate(kind: Kind, adapter_id: str, run_dir: Path, final: Path, stats: dict, state: "State",
                       t0: float) -> int:
    from hearth.train.registry import Registry

    meta = json.loads((run_dir / "train_meta.json").read_text()) if (run_dir / "train_meta.json").exists() else {}
    st = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    info = AdapterInfo(id=adapter_id, kind=kind, base=meta.get("base", config.BASE_MODEL), path=str(final),
                       n_train=meta.get("n_train", stats.get("n_train", 0)), n_test=stats.get("n_test", 0),
                       status=AdapterStatus.candidate)
    via = Registry().register(info, None)
    state.data["registered"] = {"status": "candidate", "via": via, "ts": time.time()}
    state.save()
    train_s = (st.get("finished") or time.time()) - (st.get("started") or t0)
    print("\n" + "=" * 64)
    print(f" Hearth specialist  {kind}  ->  {adapter_id}  (trained, not examined)")
    print("=" * 64)
    print(f" adapter   {final}")
    print(f" train     n={info.n_train}  steps={st.get('step')}/{st.get('total_steps')}  loss={st.get('loss')}  "
          f"{train_s / 60:.1f} min")
    print(f" registry  status=candidate via {via}")
    print("=" * 64)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=[str(Kind.commit_msg), str(Kind.summarize), str(Kind.component)])
    ap.add_argument("--n", type=int, default=None, help="dataset size (default 600 commit_msg / 400 summarize)")
    ap.add_argument("--skip-data", action="store_true", help="never build data; require an existing dataset")
    ap.add_argument("--rebuild-data", action="store_true", help="rebuild the dataset even if it exists")
    ap.add_argument("--adapter-id", default=None)
    ap.add_argument("--new", action="store_true", help="start a fresh adapter run instead of resuming")
    ap.add_argument("--exam-n", type=int, default=120)
    ap.add_argument("--threshold", type=float, default=None,
                    help="absolute exam bar; default gates at --rel-threshold x teacher pass rate")
    ap.add_argument("--rel-threshold", type=float, default=None,
                    help="candidate must reach this fraction of the teacher pass rate (default 0.90)")
    ap.add_argument("--promote", action="store_true", help="make the adapter live if it passes the exam")
    ap.add_argument("--reexam", action="store_true", help="rerun the exam even if exam.json exists")
    ap.add_argument("--no-exam", action="store_true",
                    help="train only, then register the adapter as a candidate (an external harness examines it)")
    ap.add_argument("--lora-args", default="", help="extra args for hearth.train.lora, e.g. '--batch 4'")
    a = ap.parse_args(argv)
    kind = Kind(a.kind)
    t0 = time.time()
    data = dataset_dir(kind)

    # 1. data
    if a.skip_data:
        if not dataset_ready(data):
            log(f"--skip-data but no dataset at {data}")
            return 2
        log(f"data: skipped (using {data})")
    elif dataset_ready(data) and not a.rebuild_data:
        log(f"data: exists at {data}")
    else:
        log("data: building")
        if kind == Kind.component:
            from hearth.train.component_data import build as build_component

            stats = build_component(a.n or DEFAULT_N[kind])
        else:
            from hearth.train.data import build

            stats = build(kind, a.n or DEFAULT_N[kind])
        log(f"data: {stats['n_train']} train / {stats['n_test']} test, teacher {stats['teacher']}")
    stats = json.loads((data / "stats.json").read_text()) if (data / "stats.json").exists() else {}

    # 2. lora
    adapter_root = config.ADAPTER_DIR
    adapter_id = a.adapter_id or (None if a.new else find_resumable(kind, adapter_root)) or db.new_id("ad")
    run_dir = adapter_root / adapter_id
    state = State(run_dir, kind)
    state.data["dataset"] = str(data)
    state.save()
    log(f"adapter: {adapter_id} ({run_dir})")
    final = run_dir / "final"
    if (final / "adapter_config.json").exists():
        log("train: final adapter exists, skipping")
    else:
        code = run_lora(kind, data, run_dir, a.lora_args.split())
        if code == EXIT_YIELDED:
            log("train: yielded the GPU; rerun the same command to resume")
            return EXIT_YIELDED
        if code != 0 or not (final / "adapter_config.json").exists():
            log(f"train: failed (exit {code}); see {run_dir / 'status.json'}")
            return code or 1
        state.mark("lora", final=str(final))

    if a.no_exam:
        return register_candidate(kind, adapter_id, run_dir, final, stats, state, t0)

    # 3. exam
    from hearth.train import exam as exam_mod

    exam_path = run_dir / "exam.json"
    if exam_path.exists() and not a.reexam:
        result = json.loads(exam_path.read_text())
        log("exam: exists, reusing exam.json")
    else:
        result = exam_mod.run_exam(kind, final, n=a.exam_n, threshold=a.threshold, data_dir=data,
                                   rel_threshold=a.rel_threshold if a.rel_threshold is not None
                                   else exam_mod.REL_THRESHOLD)
        state.mark("exam", passed=result["passed"])
    if result.get("error"):
        # Infrastructure failure (e.g. vLLM refused the adapter): not a verdict. Don't register; let a rerun retry.
        exam_path.replace(run_dir / "exam.error.json")
        log(f"exam: could not run: {result['error']}")
        return 1

    # 4. register
    from hearth.train.registry import Registry

    meta = {}
    if (run_dir / "train_meta.json").exists():
        meta = json.loads((run_dir / "train_meta.json").read_text())
    info = AdapterInfo(
        id=adapter_id, kind=kind, base=meta.get("base", config.BASE_MODEL), path=str(final),
        n_train=meta.get("n_train", stats.get("n_train", 0)), n_test=result.get("n", 0),
        exam_pass_rate=result.get("pass_rate"), teacher_pass_rate=result.get("teacher_pass_rate"),
        base_pass_rate=result.get("base_pass_rate"), threshold=result.get("threshold_abs", result.get("threshold")),
        status=AdapterStatus.passed if result.get("passed") else AdapterStatus.failed,
    )
    reg = Registry()
    via = reg.register(info, result)
    state.data["registered"] = {"status": info.status.value, "via": via, "ts": time.time()}
    state.save()

    # 5. promote
    promoted = None
    if a.promote and result.get("passed"):
        try:
            promoted = reg.promote(adapter_id)
            state.data["promoted"] = {"via": promoted, "ts": time.time()}
            state.save()
        except Exception as e:  # noqa: BLE001
            log(f"promote failed: {e}")
            promoted = f"FAILED: {e}"[:200]

    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    lat = result.get("latency_p50_ms") or {}
    print("\n" + "=" * 64)
    print(f" Hearth specialist  {kind}  ->  {adapter_id}")
    print("=" * 64)
    print(f" data      {stats.get('n_train', '?')} train / {stats.get('n_test', '?')} test   ({data})")
    print(f" adapter   {final}")
    print(f" exam      n={result.get('n')}  candidate {pct(result.get('pass_rate'))} = "
          f"{pct(result.get('ratio_to_teacher'))} of teacher {pct(result.get('teacher_pass_rate'))}   "
          f"base {pct(result.get('base_pass_rate'))}")
    print(f" gate      bar {pct(result.get('threshold_abs', result.get('threshold')))} "
          f"({result.get('gate_mode', 'absolute')}) and > base")
    print(f" latency   p50 candidate {lat.get('candidate')} ms   base {lat.get('base')} ms")
    print(f" verdict   {'PASSED' if result.get('passed') else 'FAILED'}  ({result.get('reason')})")
    print(f" registry  status={info.status.value} via {via}"
          + (f"   promoted={promoted}" if a.promote else "   (not promoted; pass --promote)"))
    print(f" elapsed   {time.time() - t0:.0f}s")
    print("=" * 64)
    # Completed = 0 whatever the verdict: a failed exam is a result, not a crashed job (the engine marks non-zero as
    # failed). Real errors (incl. a failed --promote) are non-zero; 75 = yielded.
    return 1 if isinstance(promoted, str) and promoted.startswith("FAILED") else 0


if __name__ == "__main__":
    sys.exit(main())
