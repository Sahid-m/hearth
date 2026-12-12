import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

from hearth.train import lora as L


def test_status_writer_merges_and_is_atomic(tmp_path):
    s = L.StatusWriter(tmp_path)
    s.write(state="loading", step=0)
    s.write(step=3, loss=1.5)
    d = json.loads((tmp_path / "status.json").read_text())
    assert d["state"] == "loading" and d["step"] == 3 and d["loss"] == 1.5 and "updated" in d
    assert not list(tmp_path.glob("*.tmp"))
    assert L.StatusWriter(tmp_path).data["step"] == 3  # reloads previous state


def _state(step, total, epoch=0.5):
    return SimpleNamespace(global_step=step, max_steps=total, epoch=epoch)


def test_progress_logic_writes_status(tmp_path):
    s = L.StatusWriter(tmp_path)
    ctl = L.YieldController(s)
    logic = L.ProgressLogic(s, ctl)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    logic.on_train_begin(None, _state(0, 60), control)
    assert ctl.training is True
    logic.t0 -= 10  # pretend 10s elapsed
    logic.on_log(None, _state(5, 60), control, logs={"loss": 2.25, "learning_rate": 1e-4})
    d = json.loads((tmp_path / "status.json").read_text())
    assert d["state"] == "training" and d["step"] == 5 and d["total_steps"] == 60 and d["loss"] == 2.25
    assert 100 <= d["eta_s"] <= 115  # ~2s/step * 55 steps
    logic.on_step_end(None, _state(5, 60), control)
    assert control.should_save is False and control.should_training_stop is False


def test_yield_request_makes_trainer_checkpoint_and_stop(tmp_path):
    s = L.StatusWriter(tmp_path)
    ctl = L.YieldController(s)
    logic = L.ProgressLogic(s, ctl)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    logic.on_train_begin(None, _state(10, 60), control)
    ctl._handle(signal.SIGTERM, None)  # direct call: flag only, no exit while training
    assert ctl.requested and json.loads((tmp_path / "status.json").read_text())["state"] == "yielding"
    logic.on_step_end(None, _state(11, 60), control)
    assert control.should_save is True and control.should_training_stop is True


def test_last_checkpoint(tmp_path):
    assert L.last_checkpoint(tmp_path) is None
    for n in (50, 100, 7):
        (tmp_path / f"checkpoint-{n}").mkdir()
        (tmp_path / f"checkpoint-{n}" / "trainer_state.json").write_text("{}")
    (tmp_path / "checkpoint-200").mkdir()  # incomplete: no trainer_state.json
    assert L.last_checkpoint(tmp_path).endswith("checkpoint-100")


FAKE_TRAINER = textwrap.dedent('''
    import sys, time
    from pathlib import Path
    from types import SimpleNamespace
    from hearth.train import lora as L

    out = Path(sys.argv[1]); total = int(sys.argv[2])

    class FakeTrainer:
        def __init__(self, logic):
            self.logic = logic
            self.model = SimpleNamespace(save_pretrained=lambda p: (Path(p).mkdir(parents=True, exist_ok=True),
                                         (Path(p) / "adapter_config.json").write_text("{}")))
        def train(self, resume_from_checkpoint=None):
            start = int(resume_from_checkpoint.rsplit("-", 1)[1]) if resume_from_checkpoint else 0
            st = SimpleNamespace(global_step=start, max_steps=total, epoch=0.0)
            control = SimpleNamespace(should_save=False, should_training_stop=False)
            self.logic.on_train_begin(None, st, control)
            print("ready", flush=True)
            while st.global_step < total:
                time.sleep(0.05)
                st.global_step += 1
                control = self.logic.on_step_end(None, st, control)
                self.logic.on_log(None, st, control, logs={"loss": 1.0 / st.global_step})
                if control.should_save:
                    ck = out / f"checkpoint-{st.global_step}"; ck.mkdir(parents=True)
                    (ck / "trainer_state.json").write_text("{}")
                if control.should_training_stop:
                    break

    status = L.StatusWriter(out)
    ctl = L.YieldController(status).install()
    logic = L.ProgressLogic(status, ctl)
    resume = L.last_checkpoint(out) if "--resume" in sys.argv else None
    sys.exit(L.execute(FakeTrainer(logic), ctl, status, out, resume))
''')


def _spawn(tmp_path, *extra):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE_TRAINER)
    return subprocess.Popen([sys.executable, str(script), str(tmp_path / "out"), "100000", *extra],
                            stdout=subprocess.PIPE, text=True, env=dict(os.environ))


def test_sigterm_checkpoints_and_exits_75_then_resumes(tmp_path):
    out = tmp_path / "out"
    p = _spawn(tmp_path)
    assert p.stdout.readline().strip() == "ready"
    time.sleep(0.3)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=20) == L.EXIT_YIELDED
    st = json.loads((out / "status.json").read_text())
    assert st["state"] == "yielded" and st["checkpoint"]
    ckpt = L.last_checkpoint(out)
    assert ckpt and int(ckpt.rsplit("-", 1)[1]) >= 1
    assert not (out / "final").exists()

    # resume picks up from the checkpoint; a tiny total lets it finish
    script = tmp_path / "fake_train.py"
    step = int(ckpt.rsplit("-", 1)[1])
    r = subprocess.run([sys.executable, str(script), str(out), str(step + 3), "--resume"], capture_output=True,
                       text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    st = json.loads((out / "status.json").read_text())
    assert st["state"] == "done" and st["resumed_from_step"] == step and st["step"] == step + 3
    assert (out / "final" / "adapter_config.json").exists()


def test_sigterm_before_training_exits_75(tmp_path):
    code = ("import os, signal, sys, time\n"
            "from hearth.train import lora as L\n"
            f"s = L.StatusWriter({str(tmp_path)!r}); L.YieldController(s).install()\n"
            "print('ready', flush=True)\n"
            "time.sleep(30)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == L.EXIT_YIELDED
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "yielded"


def test_load_examples_prompt_completion(tmp_path):
    rows = [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                          {"role": "assistant", "content": "feat: x"}], "meta": {}},
            {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "meta": {}}]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ex, dropped = L.load_examples(tmp_path, None, 4096)
    assert dropped == 1 and ex == [{"prompt": rows[0]["messages"][:2], "completion": rows[0]["messages"][2:]}]


def test_module_imports_without_torch():
    r = subprocess.run([sys.executable, "-c", "import sys; import hearth.train.lora, hearth.train.exam, "
                        "hearth.train.data, hearth.train.pipeline, hearth.train.registry; "
                        "print(any(m in sys.modules for m in ('torch','trl','peft','transformers')))"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


def test_duplicate_signal_is_ignored_while_checkpoint_pending(tmp_path):
    ctl = L.YieldController(L.StatusWriter(tmp_path))
    ctl.training = True
    ctl._handle(signal.SIGTERM, None)
    ctl._handle(signal.SIGTERM, None)  # within DEDUP_S: must not os._exit the test process
    assert ctl.requested
