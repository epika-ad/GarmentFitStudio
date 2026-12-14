"""Run file readers in a separate process.

The FBX reader's native library can crash on some files (and the Python binding crashes when its objects are garbage
collected). A crash in a child process can't take the app down: the parent gets a clear error instead. The child
writes its result with pickle and leaves with os._exit, skipping the cleanup that would crash.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import tempfile
import traceback


def _child(fn_name: str, args: tuple, out_path: str) -> None:
    try:
        from garmentfit.io import fbx_read
        res = ("ok", getattr(fbx_read, fn_name)(*args))
    except fbx_read.InputError as e:  # noqa: F821  (imported above)
        res = ("input", str(e))
    except Exception:
        res = ("error", traceback.format_exc())
    with open(out_path, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os._exit(0)


def call(fn_name: str, *args, timeout: float = 600.0, isolate: bool = True):
    """Call garmentfit.io.fbx_read.<fn_name>(*args) in a child process and return its result."""
    from garmentfit.io.fbx_read import InputError
    if not isolate:
        from garmentfit.io import fbx_read
        return getattr(fbx_read, fn_name)(*args)
    fd, out = tempfile.mkstemp(suffix=".pkl", prefix="gf_read_")
    os.close(fd)
    try:
        ctx = mp.get_context("spawn")
        p = ctx.Process(target=_child, args=(fn_name, args, out), daemon=True)
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.kill()
            raise InputError("Reading %s took longer than %d s and was stopped." % (os.path.basename(str(args[0])), timeout))
        if os.path.getsize(out) == 0:
            raise InputError("The reader crashed on %s (exit code %s). The file may be damaged; re-export it as binary FBX."
                             % (os.path.basename(str(args[0])), p.exitcode))
        with open(out, "rb") as f:
            kind, val = pickle.load(f)
    finally:
        try:
            os.remove(out)
        except OSError:
            pass
    if kind == "ok":
        return val
    if kind == "input":
        raise InputError(val)
    raise RuntimeError("Reader failed:\n" + val)
