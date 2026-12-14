import sys, numpy as np, cv2, time
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core import decimate as D
from garmentfit.render.render import Renderer, sheet
if __name__ == "__main__":
    d = np.load("scratch/dapper_dec.npz")
    tex = cv2.resize(cv2.cvtColor(cv2.imread("testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.png"), cv2.COLOR_BGR2RGB), (2048, 2048), interpolation=cv2.INTER_AREA)
    bl = worker.call("load_garment", "../GarmentFit/work/Dapper_garment.fbx")
    sets = [("blender 80k", bl.verts, bl.faces, bl.uv)]
    for budget in (80000, 120000):
        t = time.time(); V, F, uv, m = D.decimate(d["V0"], d["F0"], d["uv0"], np.zeros(len(d["F0"]), int), budget, log=lambda *a: None); sets.append(("fs %dk %.0fs" % (budget // 1000, time.time() - t), V, F, uv))
    ims = []
    for tag, V, F, uv in sets:
        R = Renderer((420, 520)); R.add(V, F, uv=uv, image=tex)
        c = np.array([0, 0, V[:, 2].max() - 0.45]); im = R.shot("front", center=c, half_h=0.3)
        cv2.putText(im, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); ims.append(im)
    cv2.imwrite("scratch/dec_cmp.png", cv2.cvtColor(sheet(ims), cv2.COLOR_RGB2BGR)); print("ok", [s[0] for s in sets])
