"""GarmentFit hat fitter, command line.

  python -m garmentfit.hatcli --hat hat.fbx --face mh_face.fbx --body mh_body.fbx --out hat_fit.fbx
         [--hat-materials name,...]          take only these material slots of the hat file (a hat inside a full character file)
         [--source-head src.fbx --source-head-materials Std_Skin_Head]   the head the hat was made on: keep how it sat there
         [--hair hair.fbx|obj]               hair surface (e.g. a MetaHuman hair cards mesh) the hat must clear
         [--margin-mm 3] [--hair-margin-mm 2] [--mode auto|transfer|seat] [--hat-front x,y,z]

Writes the hat skinned 100 % to the head bone of the body's skeleton, plus <out>.json with the scale (always uniform), the lift,
the remaining pokes and the rim gap. Exit 0 when the hat is clear of the head and seated (rim gap under 1.5 cm), 1 otherwise, 2 on an
input error."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys


def main(argv=None):
    mp.freeze_support()
    ap = argparse.ArgumentParser(prog="garmentfit-hat", description="Fit a hat onto a MetaHuman head: uniform scale, seated on the hat line, 100% head weights.")
    ap.add_argument("--hat", required=True); ap.add_argument("--hat-materials"); ap.add_argument("--face", required=True); ap.add_argument("--body", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--source-head"); ap.add_argument("--source-head-materials")
    ap.add_argument("--hair"); ap.add_argument("--margin-mm", type=float, default=3.0); ap.add_argument("--hair-margin-mm", type=float, default=2.0)
    ap.add_argument("--mode", default="auto", choices=["auto", "transfer", "seat"]); ap.add_argument("--hat-front", default="0,-1,0")
    a = ap.parse_args(argv)
    from garmentfit.io.fbx_read import InputError
    from garmentfit.ops.hat import fit_hat
    try:
        r = fit_hat(a.hat, a.face, a.body, a.out, hat_mats=a.hat_materials.split(",") if a.hat_materials else None, source_head=a.source_head,
                    source_head_mats=a.source_head_materials.split(",") if a.source_head_materials else None, hair=a.hair, margin_mm=a.margin_mm,
                    hair_margin_mm=a.hair_margin_mm, mode=a.mode, hat_front=[float(x) for x in a.hat_front.split(",")], log=print)
    except (InputError, ValueError) as e:
        print("input error: %s" % e, file=sys.stderr); return 2
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
