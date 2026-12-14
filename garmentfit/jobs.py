"""Job runner: every operation runs in its own process (spawn), so the window stays responsive, Cancel can stop it, and a crash
in a native library can't close the app. The child streams ("log", text), ("progress", (fraction, text)) and ("done", result)."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import uuid


def _child(op_id, params, q):
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    from garmentfit.ops import run_op
    from garmentfit.ops.base import Ctx

    def log(m):
        q.put(("log", m))

    def prog(f, m):
        q.put(("progress", (f, m)))
    try:
        r = run_op(op_id, params, Ctx(log, prog))
    except BaseException as e:  # noqa: BLE001
        r = dict(ok=False, error="%s: %s" % (type(e).__name__, e), outputs=[], gates=[], renders={}, view=[])
    q.put(("done", r))
    q.put(("exit", None))


class Job:
    """One queued operation. State: queued | running | done | failed | cancelled."""

    def __init__(self, op_id, params, title=""):
        self.id = uuid.uuid4().hex[:10]
        self.op_id = op_id; self.params = dict(params); self.title = title or op_id
        self.state = "queued"; self.progress = 0.0; self.message = ""; self.log = []
        self.result = None; self.t0 = None; self.t1 = None
        self.proc = None; self.q = None

    def start(self):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue()
        self.proc = ctx.Process(target=_child, args=(self.op_id, self.params, self.q), daemon=False)  # not daemonic: it starts its own readers
        self.proc.start(); self.state = "running"; self.t0 = time.time()

    def cancel(self):
        if self.proc is not None and self.proc.is_alive():
            self.proc.kill()
        if self.state in ("queued", "running"):
            self.state = "cancelled"; self.t1 = time.time()
            self.result = dict(ok=False, error="Cancelled.", outputs=[], gates=[], renders={}, view=[])

    def elapsed(self):
        if not self.t0:
            return 0.0
        return (self.t1 or time.time()) - self.t0

    def poll(self):
        """Read what the child sent. Returns a list of (kind, value) events handled."""
        import queue as _queue
        ev = []
        if self.q is None or self.state != "running":
            return ev

        def handle(kind, val):
            if kind == "log":
                self.log.append(val)
            elif kind == "progress":
                self.progress, self.message = val
            elif kind == "done":
                self.result = val; self.t1 = time.time()
                self.state = "done" if (val.get("ok") or not val.get("error")) else "failed"
                if val.get("error"):
                    self.state = "failed"
                self.progress = 1.0 if self.state == "done" else self.progress
            ev.append((kind, val))
        try:
            while True:
                handle(*self.q.get_nowait())
                if self.result is not None:
                    break
        except _queue.Empty:
            pass
        if self.result is None and self.proc is not None and not self.proc.is_alive():
            try:                                      # the process has ended: its last messages may still be in the pipe
                while self.result is None:
                    handle(*self.q.get(timeout=2))
            except _queue.Empty:
                pass
            if self.result is None:
                self.result = dict(ok=False, error="The job's process stopped unexpectedly (exit code %s). See the log." % self.proc.exitcode,
                                   outputs=[], gates=[], renders={}, view=[])
                self.state = "failed"; self.t1 = time.time(); ev.append(("done", self.result))
        return ev

    def to_dict(self):
        return dict(id=self.id, op=self.op_id, title=self.title, params=self.params, state=self.state, result=self.result,
                    started=self.t0, finished=self.t1, message=self.message)

    @classmethod
    def from_dict(cls, d):
        j = cls(d["op"], d["params"], d.get("title", "")); j.id = d["id"]; j.state = d["state"]
        if j.state in ("running", "queued"):
            j.state = "cancelled"
        j.result = d.get("result"); j.t0 = d.get("started"); j.t1 = d.get("finished"); j.message = d.get("message", "")
        j.progress = 1.0 if j.state == "done" else 0.0
        return j


def history_path():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "GarmentFitStudio"); os.makedirs(d, exist_ok=True)
    return os.path.join(d, "history.json")


def _read_raw():
    try:
        return json.load(open(history_path(), encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _write_raw(data, limit=300):
    try:
        tmp = history_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data[-limit:], f, indent=0, default=str)
        os.replace(tmp, history_path())
    except OSError:
        pass


def save_history(jobs, removed=(), limit=300):
    """Write the app's finished jobs; jobs another process added (Claude Code through gfit mcp) are kept unless the user removed them."""
    mine = [j.to_dict() for j in jobs if j.state not in ("queued", "running")]
    ids = {d["id"] for d in mine} | set(removed)
    other = [d for d in _read_raw() if d.get("id") not in ids]
    data = sorted(other + mine, key=lambda d: d.get("finished") or d.get("started") or 0)
    _write_raw(data, limit)


def add_to_history(job):
    """Append one finished job (used by gfit mcp, outside the app)."""
    _write_raw(_read_raw() + [job.to_dict()])


def load_history():
    try:
        return [Job.from_dict(d) for d in json.load(open(history_path(), encoding="utf-8"))]
    except (OSError, ValueError, KeyError):
        return []
