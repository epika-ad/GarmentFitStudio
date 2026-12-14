"""GarmentFit Studio command line.

  garmentfit --garment suit.fbx --body body.fbx [--face face.fbx] --out results/ [options]
  garmentfit --batch garments_folder --body body.fbx --out results/      (every FBX/GLB/OBJ in the folder)

Exit code 0 when every quality gate passes, 1 when some fail, 2 on an input error.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys

from garmentfit import __version__
from garmentfit.pipeline import LANDMARKS, Options, run


def build_parser():
    ap = argparse.ArgumentParser(prog="garmentfit", description="Fit AI-generated clothing onto a rigged character (GarmentFit Studio %s)." % __version__)
    ap.add_argument("--garment"); ap.add_argument("--batch", help="folder of garments (searched recursively)")
    ap.add_argument("--body", required=True); ap.add_argument("--face"); ap.add_argument("--out", required=True)
    ap.add_argument("--type", default="auto", choices=["auto", "suit", "top", "dress", "trousers", "coat", "full_character"])
    ap.add_argument("--cover", default="auto", help="top:bottom from " + "|".join(LANDMARKS))
    ap.add_argument("--triangles", type=int, default=80000); ap.add_argument("--margin-mm", type=float, default=9.0)
    ap.add_argument("--slim", type=float, default=0.0); ap.add_argument("--drop-shoes", action="store_true")
    ap.add_argument("--keep-body", action="store_true", help="don't remove the body skin the garment covers")
    ap.add_argument("--collar", default="auto", choices=["auto", "keep", "push"]); ap.add_argument("--neck-follow", type=float, default=0.85)
    ap.add_argument("--texture-max", type=int, default=4096); ap.add_argument("--no-retry", action="store_true"); ap.add_argument("--no-renders", action="store_true")
    ap.add_argument("--quiet", action="store_true"); ap.add_argument("--version", action="version", version=__version__)
    return ap


def main(argv=None):
    mp.freeze_support()
    a = build_parser().parse_args(argv)
    from garmentfit import license as lic
    licensed, msg, left = lic.status()
    if not licensed and not left:
        print("Trial ended: no exports left. Run the app and enter a licence key.", file=sys.stderr); return 2
    opt = Options(garment_type=a.type, cover=a.cover, triangles=a.triangles, margin_mm=a.margin_mm, slim=a.slim,
                  keep_garment_shoes=not a.drop_shoes, hide_body=not a.keep_body, collar=a.collar, neck_follow=a.neck_follow, texture_max=a.texture_max,
                  auto_retry=not a.no_retry, renders=not a.no_renders, watermark=not licensed)
    if a.batch:
        allf = sorted(f for f in glob.glob(os.path.join(a.batch, "**", "*"), recursive=True)
                      if f.lower().endswith((".fbx", ".glb", ".gltf", ".obj")))
        files = []
        for d in sorted({os.path.dirname(f) for f in allf}):      # per folder: skip Meshy animation clips unless that's all there is
            here = [f for f in allf if os.path.dirname(f) == d]
            plain = [f for f in here if "animation" not in os.path.basename(f).lower()]
            files += plain or here[:1]
    elif a.garment:
        files = [a.garment]
    else:
        print("Give --garment or --batch.", file=sys.stderr); return 2
    summary, code = [], 0
    for f in files:
        if not licensed:
            licensed, msg, left = lic.status()
            if not licensed and not left:
                print("Trial ended: no exports left; %s and the rest were not fitted." % os.path.basename(f), file=sys.stderr)
                code = max(code, 2); break
        name = os.path.splitext(os.path.basename(f))[0][:60].replace(" ", "_")
        r = run(f, a.body, os.path.join(a.out, name), opt, face_path=a.face, name=name, log=(lambda m: None) if a.quiet else print)
        if not licensed and r.fbx:
            lic.count_export()
        line = "%s: %s" % (name, r.error if r.error else "%d of %d gates pass (%.0f s)" % (r.passed, r.total, r.seconds))
        print(line); summary.append(dict(name=name, ok=r.ok, passed=r.passed, total=r.total, error=r.error, seconds=r.seconds, fbx=r.fbx))
        code = max(code, 2 if r.error else (0 if r.ok else 1))
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    return code


if __name__ == "__main__":
    sys.exit(main())
