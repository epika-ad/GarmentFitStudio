import sys, pickle, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.render.render import Renderer, sheet
if __name__ == "__main__":
    body = pickle.load(open("scratch/body.pkl", "rb")); d = np.load("scratch/run_G03/debug_fit.npz")
    tex = cv2.cvtColor(cv2.resize(cv2.imread("scratch/run_G03/textures/G03_dapper_don_D.png"), (2048, 2048)), cv2.COLOR_BGR2RGB)
    R = Renderer((600, 450)); R.add(body.verts, body.faces); R.add(d["GR"], d["F"][d["keep"]], uv=d["uv"][d["keep"]], image=tex)
    ims = [R.shot(v, center=(0.0, 0.0, -0.06), half_h=0.16) for v in ("front", "side", "threequarter")]
    ims += [R.shot("back", center=(0.0, 0.0, 0.75), half_h=0.2)]
    R2 = Renderer((600, 450)); R2.add(d["GR"], d["F"][d["keep"]], uv=d["uv"][d["keep"]], image=tex)
    ims += [R2.shot("side", center=(0.0, 0.0, -0.06), half_h=0.16)]
    cv2.imwrite("scratch/zoom.png", cv2.cvtColor(sheet(ims), cv2.COLOR_RGB2BGR))
