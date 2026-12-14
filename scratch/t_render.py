import sys, pickle, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.render.render import Renderer, sheet
if __name__ == "__main__":
    b = pickle.load(open("scratch/body.pkl", "rb")); d = np.load("scratch/dapper_dec.npz"); r = np.load("scratch/dapper_fit.npz")
    tex = cv2.cvtColor(cv2.imread("testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.png"), cv2.COLOR_BGR2RGB)
    tex = cv2.resize(tex, (2048, 2048), interpolation=cv2.INTER_AREA)
    R = Renderer((600, 900))
    keep = r["tri_keep"].astype(bool)
    R.add(b.verts, b.faces); R.add(r["garm_rest"], d["F"][keep], uv=d["uv"][keep], image=tex)
    ims = [R.shot(v) for v in ("front", "side", "back", "threequarter")]
    cv2.imwrite("scratch/render_dapper.png", cv2.cvtColor(sheet(ims), cv2.COLOR_RGB2BGR)); print("ok")
