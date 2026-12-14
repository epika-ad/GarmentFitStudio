"""Common pieces of every GarmentFit Studio operation (fit, transfer, mask, hat, shoes).

An operation is declared once, as a list of parameters plus a run function. The app builds its forms from the parameters, the
command line builds its sub-commands from them, and the job runner calls `run` in a separate process.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field


@dataclass
class Param:
    key: str
    kind: str                      # file | files | dir | bool | float | int | choice | text | materials | order
    label: str
    default: object = None
    help: str = ""
    filt: str = ""                 # file dialog filter
    choices: tuple = ()
    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    suffix: str = ""
    advanced: bool = False         # shown under "Advanced"
    role: str = ""                 # body | face | hair | ue: filled from the chosen character
    required: bool = False
    source: str = ""               # materials / order: the file parameter whose material slots are listed
    group: str = ""                # sub-heading in the form


@dataclass
class Op:
    id: str
    title: str
    subtitle: str
    icon: str
    params: list
    run: object                    # run(p: dict, ctx: Ctx) -> dict
    help: str = ""
    presets: dict = field(default_factory=dict)   # name -> {key: value}

    def defaults(self) -> dict:
        return {p.key: p.default for p in self.params}

    def param(self, key) -> Param:
        return next(p for p in self.params if p.key == key)

    def validate(self, p: dict) -> list:
        """Readable problems with the inputs (empty list = ready to run)."""
        out = []
        for q in self.params:
            v = p.get(q.key)
            if q.kind == "file" and v:
                if not os.path.isfile(str(v)):
                    out.append("%s: file not found (%s)." % (q.label, v))
            elif q.kind == "files" and v:
                for f in v:
                    if not os.path.isfile(f):
                        out.append("%s: file not found (%s)." % (q.label, f))
            if q.required and (v is None or v == "" or v == []):
                out.append("%s is required." % q.label)
        return out


class Cancelled(Exception):
    pass


class Ctx:
    """What an operation can report while it runs."""

    def __init__(self, log=print, progress=None, cancelled=None):
        self._log = log; self._progress = progress; self._cancelled = cancelled
        self.t0 = time.time()

    def log(self, *a):
        self._log(" ".join(str(x) for x in a))

    def progress(self, frac, msg=""):
        if self._progress:
            self._progress(float(frac), msg)
        if self._cancelled and self._cancelled():
            raise Cancelled()


def out_name(p: dict, fallback_path: str, suffix="") -> str:
    """The job's name: the user's, or the input file's name (spaces become underscores)."""
    n = (p.get("name") or "").strip()
    if not n:
        n = os.path.splitext(os.path.basename(fallback_path or "result"))[0][:60]
    return n.replace(" ", "_") + suffix


def result(ok=True, summary="", outputs=None, gates=None, renders=None, stats=None, view=None, error="", out_dir=""):
    return dict(ok=bool(ok), summary=summary, outputs=outputs or [], gates=gates or [], renders=renders or {}, stats=stats or {},
                view=view or [], error=error, out_dir=out_dir)


def output(path, label, kind=None):
    return dict(path=path, label=label, kind=kind or os.path.splitext(path)[1].lstrip(".").lower())


def write_manifest(out_dir, op_id, params, res, seconds):
    """job.json in the output folder: what was run, with which settings, and what came out (the app's history reads it)."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        from garmentfit import __version__
        d = dict(app="GarmentFit Studio", version=__version__, op=op_id, params=params, result=res, seconds=round(seconds, 1),
                 finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(os.path.join(out_dir, "job.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, default=str)
    except OSError:
        pass
