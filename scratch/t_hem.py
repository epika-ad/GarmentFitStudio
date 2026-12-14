import sys, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.render.render import Renderer, sheet
if __name__ == "__main__":
    d = np.load("scratch/dapper_dec.npz")
    tex = cv2.resize(cv2.cvtColor(cv2.imread("testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.png"), cv2.COLOR_BGR2RGB), (2048, 2048))
    R = Renderer((500, 400)); R.add(d["V0"], d["F0"], uv=d["uv0"], image=tex)
    z = d["V0"][:, 2]; c = (0, 0, z.min() + 0.55 * np.ptp(z))
    a = R.shot("back", center=c, half_h=0.2)
    cv2.imwrite("scratch/hem_orig.png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
