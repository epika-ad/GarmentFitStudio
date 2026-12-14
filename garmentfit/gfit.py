"""gfit: GarmentFit Studio from the command line. Every tool of the app, with the same options.

  gfit fit --character "Dom Kacorri" --garment cassock.fbx --recipe "Cassock / long robe (Dom recipe)" --out results
  gfit transfer --character "Luigj Gurakuqi" --recipe "Tailored suit (Luigj recipe)" --out results
  gfit hat --character "Isa Boletini" --hat isa.fbx --hat-mats tripo_mat_d5f47c0f --mode transfer --source-head isa.fbx --source-head-mats Std_Skin_Head --out results
  gfit shoes --character "Dom Kacorri" --run results/cassock --out results
  gfit mask --character "Dom Kacorri" --outfits a.fbx b.fbx --out results
  gfit characters                 list the shared character library
  gfit recipes <tool>             list a tool's recipes
  gfit describe <file>            materials, size and skeleton of a file
  gfit <tool> --help              every option of a tool

Exit code: 0 when every check passes, 1 when some fail, 2 on an error.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys


def _arg(p):
    return "--" + p.key.replace("_", "-")


def build_parser():
    from garmentfit import __version__
    from garmentfit.ops import OPS
    ap = argparse.ArgumentParser(prog="gfit", description="GarmentFit Studio %s command line." % __version__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd")
    for op in OPS.values():
        sp = sub.add_parser(op.id, help=op.subtitle, description="%s: %s" % (op.title, op.subtitle))
        sp.add_argument("--character", help="fill body / face / hair / CC files from the character library")
        sp.add_argument("--recipe", help="start from a recipe: " + "; ".join(op.presets))
        sp.add_argument("--json", action="store_true", help="print the result as JSON")
        sp.add_argument("--quiet", action="store_true", help="only the summary")
        for p in op.params:
            kw = dict(help=p.help or p.label, dest=p.key, default=None)
            if p.kind == "bool":
                sp.add_argument(_arg(p), action=argparse.BooleanOptionalAction, **kw)
            elif p.kind in ("files",):
                sp.add_argument(_arg(p), nargs="+", **kw)
            elif p.kind in ("materials", "order"):
                sp.add_argument(_arg(p), type=lambda s: [x.strip() for x in s.split(",") if x.strip()], metavar="A,B,...", **kw)
            elif p.kind == "float":
                sp.add_argument(_arg(p), type=float, **kw)
            elif p.kind == "int":
                sp.add_argument(_arg(p), type=int, **kw)
            elif p.kind == "choice":
                sp.add_argument(_arg(p), choices=p.choices, **kw)
            else:
                sp.add_argument(_arg(p), **kw)
    sub.add_parser("characters", help="list the character library")
    r = sub.add_parser("recipes", help="list a tool's recipes"); r.add_argument("tool", choices=list(OPS))
    d = sub.add_parser("describe", help="what a 3D file holds"); d.add_argument("file")
    sub.add_parser("gui", help="open the app")
    sub.add_parser("mcp", help="run the GarmentFit MCP server for Claude Code (stdio)")
    return ap


def main(argv=None):
    mp.freeze_support()
    ap = build_parser(); a = ap.parse_args(argv)
    from garmentfit.library import Library
    from garmentfit.ops import OPS
    if a.cmd is None:
        ap.print_help(); return 0
    if a.cmd == "mcp":
        from garmentfit.mcp_server import main as mcp_main
        return mcp_main()
    if a.cmd == "gui":
        from garmentfit.app.main import main as gui
        return gui([sys.argv[0]])
    lib = Library()
    if a.cmd == "characters":
        for n in lib.names():
            c = lib.get(n); miss = lib.check(n)
            print("%-22s %s" % (n, "OK" if not miss else "missing: " + ", ".join(r for r, _ in miss)))
            for k, v in lib.files(n).items():
                if v:
                    print("    %-5s %s" % (k, v))
        return 0
    if a.cmd == "recipes":
        from garmentfit.presets import all_presets
        for n, v in all_presets(lib, a.tool).items():
            print("%s\n    %s" % (n, json.dumps(v)))
        return 0
    if a.cmd == "describe":
        from garmentfit.io import worker
        print(json.dumps(worker.call("describe", a.file), indent=1, default=str)); return 0
    op = OPS[a.cmd]
    p = op.defaults()
    if a.recipe:
        from garmentfit.presets import all_presets
        pr = all_presets(lib, op.id)
        if a.recipe not in pr:
            print("No recipe %r. Recipes: %s" % (a.recipe, ", ".join(pr)), file=sys.stderr); return 2
        p.update(pr[a.recipe])
    if a.character:
        if not lib.get(a.character):
            print("No character %r in %s. Characters: %s" % (a.character, lib.path, ", ".join(lib.names())), file=sys.stderr); return 2
        files = lib.files(a.character)
        for q in op.params:
            if q.role and files.get(q.role):
                p[q.key] = files[q.role]
        p["_character"] = a.character
    for q in op.params:
        v = getattr(a, q.key)
        if v is not None:
            p[q.key] = os.path.abspath(v) if q.kind in ("file", "dir") and v else ([os.path.abspath(x) for x in v] if q.kind == "files" else v)
    if not p.get("out"):
        p["out"] = os.path.abspath("gfit_output")
    probs = op.validate(p)
    if probs:
        print("\n".join(probs), file=sys.stderr); return 2
    from garmentfit.ops import run_op
    from garmentfit.ops.base import Ctx
    quiet = a.quiet or a.json
    last = {"t": ""}

    def prog(f, m):
        if not quiet and m != last["t"]:
            last["t"] = m; print("[%3.0f%%] %s" % (100 * f, m), flush=True)
    r = run_op(op.id, p, Ctx((lambda m: None) if quiet else (lambda m: print("       " + m, flush=True)), prog))
    if a.json:
        print(json.dumps(r, indent=1, default=str))
    else:
        if r.get("error"):
            print("ERROR: " + r["error"], file=sys.stderr)
        else:
            print("\n%s: %s (%.0f s)" % (op.title, r.get("summary", ""), r.get("seconds", 0)))
            for g in r.get("gates", []):
                print("  %s %-4s %-46s %s %s" % ("ok  " if g["ok"] else "FAIL", g.get("id", ""), g["name"], g["value"], g.get("unit", "")))
            for o in r.get("outputs", []):
                print("  -> %-34s %s" % (o["label"], o["path"]))
    return 2 if r.get("error") else (0 if r.get("ok") else 1)


if __name__ == "__main__":
    sys.exit(main())
