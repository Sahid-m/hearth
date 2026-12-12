"""LoRA-train a specialist for one kind on the train GPU.

    CUDA_VISIBLE_DEVICES=1 python -m hearth.train.lora --kind commit_msg \
        --data ~/hearth-rt/data/datasets/commit_msg --out ~/hearth-rt/adapters/<adapter_id> [--resume]

- peft LoRA r=16 / alpha=32 / dropout 0.05 on q,k,v,o,gate,up,down; bf16; TRL SFTTrainer with completion-only loss
  (prompt-completion dataset, so only the assistant turn is trained); 2 epochs, lr 2e-4 cosine, 3% warmup,
  effective batch 16, gradient checkpointing, checkpoint every 50 steps.
- <out>/status.json is rewritten on every logging step: {state, step, total_steps, loss, eta_s, ...}.
- SIGTERM/SIGINT: checkpoint at the end of the current optimizer step, then exit 75 ("yielded"). The engine restarts
  the same command with --resume.
- Final adapter (adapter_config.json + adapter_model.safetensors, vLLM-loadable) at <out>/final.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from hearth.common import config
from hearth.common.schema import Kind

EXIT_YIELDED = 75
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ----------------------------------------------------------------------------------------------- status file

class StatusWriter:
    """Atomically rewrites <out>/status.json, merging new fields into the last state."""

    def __init__(self, out_dir: Path):
        self.path = Path(out_dir) / "status.json"
        self.data: dict = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except Exception:
                self.data = {}

    def write(self, **fields) -> dict:
        self.data.update(fields)
        self.data["updated"] = time.time()
        self.data["pid"] = os.getpid()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)
        return self.data


# ------------------------------------------------------------------------------------------------ yielding

class YieldController:
    """SIGTERM/SIGINT handler. Before training starts it exits 75 right away (nothing to save). During training it
    only sets a flag; the callback then asks the Trainer to checkpoint and stop at the end of the current step.
    A second signal while a checkpoint is pending exits 75 immediately (the previous checkpoint stays valid), unless
    it arrives within DEDUP_S of the first (duplicate delivery, e.g. a process-group kill plus a forwarded one)."""

    DEDUP_S = 10.0

    def __init__(self, status: StatusWriter | None = None):
        self.requested_at = 0.0
        self.requested = False
        self.training = False
        self.signum: int | None = None
        self.status = status

    def install(self) -> "YieldController":
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)
        return self

    def _handle(self, signum, frame):  # noqa: ARG002
        self.signum = signum
        if self.requested and time.time() - self.requested_at < self.DEDUP_S:
            print(f"[lora] duplicate signal {signum} ignored; checkpoint pending", file=sys.stderr, flush=True)
            return
        if self.requested or not self.training:
            if self.status:
                self.status.write(state="yielded", message=f"signal {signum} before checkpoint")
            print(f"[lora] signal {signum}: exiting {EXIT_YIELDED}", file=sys.stderr, flush=True)
            os._exit(EXIT_YIELDED) if self.requested else sys.exit(EXIT_YIELDED)
        self.requested = True
        self.requested_at = time.time()
        if self.status:
            self.status.write(state="yielding", message=f"signal {signum}: checkpointing")
        print(f"[lora] signal {signum}: will checkpoint and yield", file=sys.stderr, flush=True)


class ProgressLogic:
    """Trainer-callback logic, framework free so it is unit-testable. `build_callback` mixes it into a
    transformers.TrainerCallback at runtime."""

    def __init__(self, status: StatusWriter, controller: YieldController):
        self.status = status
        self.controller = controller
        self.t0: float | None = None
        self.step0 = 0
        self.last_loss: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):  # noqa: ARG002
        self.t0 = time.time()
        self.step0 = int(state.global_step or 0)
        self.controller.training = True
        self.status.write(state="training", step=int(state.global_step or 0), total_steps=int(state.max_steps or 0),
                          started=self.t0, resumed_from_step=self.step0)
        return control

    def eta(self, step: int, total: int) -> float | None:
        if self.t0 is None or step <= self.step0 or not total:
            return None
        rate = (time.time() - self.t0) / (step - self.step0)
        return round(rate * max(0, total - step), 1)

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ARG002
        logs = logs or {}
        if "loss" in logs:
            self.last_loss = float(logs["loss"])
        step, total = int(state.global_step or 0), int(state.max_steps or 0)
        fields = {"step": step, "total_steps": total, "loss": self.last_loss, "eta_s": self.eta(step, total),
                  "epoch": round(float(state.epoch or 0), 3)}
        if "learning_rate" in logs:
            fields["lr"] = logs["learning_rate"]
        if not self.controller.requested:
            fields["state"] = "training"
        self.status.write(**fields)
        return control

    def on_step_end(self, args, state, control, **kwargs):  # noqa: ARG002
        if self.controller.requested:
            control.should_save = True
            control.should_training_stop = True
        return control


def build_callback(logic: ProgressLogic):
    from transformers import TrainerCallback

    class HearthCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            return logic.on_train_begin(args, state, control, **kw)

        def on_log(self, args, state, control, logs=None, **kw):
            return logic.on_log(args, state, control, logs=logs, **kw)

        def on_step_end(self, args, state, control, **kw):
            return logic.on_step_end(args, state, control, **kw)

    return HearthCallback()


def last_checkpoint(out_dir: Path) -> str | None:
    ckpts = []
    for p in Path(out_dir).glob("checkpoint-*"):
        try:
            if p.is_dir() and (p / "trainer_state.json").exists():
                ckpts.append((int(p.name.split("-")[1]), p))
        except ValueError:
            continue
    return str(max(ckpts)[1]) if ckpts else None


def execute(trainer, controller: YieldController, status: StatusWriter, out_dir: Path,
            resume_from: str | None) -> int:
    """Run training; return 75 if yielded (checkpoint written), else save <out>/final and return 0."""
    trainer.train(resume_from_checkpoint=resume_from)
    if controller.requested:
        status.write(state="yielded", checkpoint=last_checkpoint(out_dir), message="checkpointed; resume with --resume")
        return EXIT_YIELDED
    final = Path(out_dir) / "final"
    status.write(state="saving")
    trainer.model.save_pretrained(str(final))
    status.write(state="done", final=str(final), finished=time.time())
    return 0


# ------------------------------------------------------------------------------------------------ data

def load_examples(data_dir: Path, tokenizer, max_len: int, split: str = "train") -> tuple[list[dict], int]:
    """Chat records -> TRL prompt/completion examples; drops records longer than max_len tokens."""
    from hearth.train.data import read_jsonl

    rows = read_jsonl(Path(data_dir) / f"{split}.jsonl")
    keep, dropped = [], 0
    for r in rows:
        msgs = r["messages"]
        if len(msgs) < 3 or msgs[-1]["role"] != "assistant":
            dropped += 1
            continue
        if tokenizer is not None and len(tokenizer.apply_chat_template(msgs, tokenize=True)) > max_len:
            dropped += 1
            continue
        keep.append({"prompt": msgs[:-1], "completion": msgs[-1:]})
    return keep, dropped


# ------------------------------------------------------------------------------------------------ main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=[k.value for k in Kind])
    ap.add_argument("--data", type=Path, default=None, help="dataset dir with train.jsonl (default DATA_DIR/datasets/<kind>)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--base", default=config.BASE_MODEL)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2, help="per-device micro batch; grad accumulation makes it 16")
    ap.add_argument("--effective-batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=-1, help="debug/smoke only")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable gradient checkpointing (~1/3 less compute, much more activation memory)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch touches CUDA
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = (a.data or (config.DATA_DIR / "datasets" / a.kind)).expanduser().resolve()
    status = StatusWriter(out)
    controller = YieldController(status).install()
    status.write(state="loading", kind=a.kind, base=a.base, data=str(data_dir), step=status.data.get("step", 0),
                 total_steps=status.data.get("total_steps"), loss=status.data.get("loss"), eta_s=None, message=None)
    if (out / "final" / "adapter_config.json").exists():
        status.write(state="done", final=str(out / "final"))
        print(f"[lora] {out / 'final'} already exists; nothing to do")
        return 0

    try:
        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
        from datasets import Dataset

        cuda = torch.cuda.is_available()
        tok = AutoTokenizer.from_pretrained(a.base)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        examples, dropped = load_examples(data_dir, tok, a.max_len)
        if not examples:
            raise SystemExit(f"no training examples in {data_dir}")
        print(f"[lora] {len(examples)} examples ({dropped} dropped > {a.max_len} tokens)", file=sys.stderr)
        (out / "train_meta.json").write_text(json.dumps({
            "kind": a.kind, "base": a.base, "data": str(data_dir), "n_train": len(examples), "n_dropped": dropped,
            "rank": a.rank, "epochs": a.epochs, "lr": a.lr, "effective_batch": a.effective_batch, "batch": a.batch,
            "grad_ckpt": not a.no_grad_ckpt, "max_steps": a.max_steps, "max_len": a.max_len,
            "n_tokens": sum(len(tok.apply_chat_template(e["prompt"] + e["completion"], tokenize=True))
                            for e in examples)}, indent=2))

        model = AutoModelForCausalLM.from_pretrained(
            a.base, torch_dtype=torch.bfloat16 if cuda else torch.float32, attn_implementation="sdpa")
        model.config.use_cache = False

        accum = max(1, a.effective_batch // a.batch)
        cfg = SFTConfig(
            output_dir=str(out),
            num_train_epochs=a.epochs,
            max_steps=a.max_steps,
            per_device_train_batch_size=a.batch,
            gradient_accumulation_steps=accum,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            bf16=cuda,
            gradient_checkpointing=not a.no_grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False} if not a.no_grad_ckpt else None,
            logging_steps=1,
            save_strategy="steps",
            save_steps=a.save_steps,
            save_total_limit=2,
            report_to="none",
            max_length=a.max_len,
            packing=False,
            completion_only_loss=True,
            seed=42,
            data_seed=42,
            dataloader_num_workers=0,
            disable_tqdm=True,
        )
        peft_cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                              target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        logic = ProgressLogic(status, controller)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(examples),
                             processing_class=tok, peft_config=peft_cfg, callbacks=[build_callback(logic)])
        resume_from = last_checkpoint(out) if a.resume else None
        if resume_from:
            print(f"[lora] resuming from {resume_from}", file=sys.stderr)
        code = execute(trainer, controller, status, out, resume_from)
        print(f"[lora] exit {code}: {json.dumps(status.data)}", file=sys.stderr, flush=True)
        return code
    except SystemExit as e:
        if e.code == EXIT_YIELDED:
            return EXIT_YIELDED
        status.write(state="failed", message=str(e.code))
        raise
    except BaseException as e:  # noqa: BLE001
        if controller.requested:
            status.write(state="yielded", message=f"interrupted: {type(e).__name__}")
            return EXIT_YIELDED
        status.write(state="failed", message=f"{type(e).__name__}: {e}"[:500])
        raise


if __name__ == "__main__":
    sys.exit(main())
