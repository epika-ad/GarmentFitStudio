"""PC check render: CC original (body + clothes) next to a MetaHuman body (+ hidden-body mask) wearing a transferred outfit.
usage: pc_render_outfit.py <cc.fbx> <mh_body_hidden.fbx> <outfit.fbx>[,<more.fbx>] <out.png> [label] [zoom: head|full]"""
import sys, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.pipeline import get_renderer
from garmentfit.render.render import sheet
if __name__ == "__main__":
    ccf, bodyf, outs, outp = sys.argv[1:5]; label = sys.argv[5] if len(sys.argv) > 5 else ""; zoom = sys.argv[6] if len(sys.argv) > 6 else "full"
    R = get_renderer(); shots = []
    skins = bodyf.split(","); sets = [("cc", [ccf]), ("mh", skins + outs.split(","))]
    for tag, files in sets:
        R.clear_items(); allv = []
        for f in files:
            g = worker.call("load_body", f)
            keep = np.array([("Invisible" not in g.material_names[k] and "Eye" not in g.material_names[k] and "Cornea" not in g.material_names[k] and "Eyelash" not in g.material_names[k]) for k in g.mat])
            skin = any("Skin" in n or "BodyMesh" in n or n.startswith("MI_Body") for n in g.material_names) or f in skins
            R.add(g.verts, g.faces[keep], color=(0.74, 0.56, 0.45) if f in skins else (0.35, 0.37, 0.42) if tag == "mh" else (0.5, 0.5, 0.55)); allv.append(g.verts)
        V = np.vstack(allv)
        for v in ("front", "side", "back"):
            if zoom == "head": shots.append(R.shot(v, center=np.array([0, 0, V[:, 2].max() - 0.32]), half_h=0.36))
            elif zoom == "feet": shots.append(R.shot(v, center=np.array([0, 0, 0.12]), half_h=0.16))
            elif zoom == "collar": shots.append(R.shot(v, center=np.array([0, 0, V[:, 2].max() - 0.33]), half_h=0.17))
            else: shots.append(R.shot(v))
    cv2.imwrite(outp, cv2.cvtColor(sheet(shots, cols=3, label=label), cv2.COLOR_RGB2BGR)); print("wrote", outp)
