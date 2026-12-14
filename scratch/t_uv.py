import sys, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.render.render import Renderer, sheet
if __name__ == "__main__":
    d = np.load("scratch/dapper_dec.npz")
    tex = cv2.cvtColor(cv2.imread("testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.png"), cv2.COLOR_BGR2RGB)
    tex = cv2.resize(tex, (2048, 2048), interpolation=cv2.INTER_AREA)
    ims = []
    for V, F, uv in ((d["V0"], d["F0"], d["uv0"]), (d["V"], d["F"], d["uv"])):
        R = Renderer((500, 800)); R.add(V, F, uv=uv, image=tex); ims.append(R.shot("front"))
    cv2.imwrite("scratch/uvtest.png", cv2.cvtColor(sheet(ims), cv2.COLOR_RGB2BGR))
    # how many decimated corners have UVs far from their triangle's other corners (chart mixing)
    sp = np.linalg.norm(d["uv"][:, 0] - d["uv"][:, 1], axis=1).max() if False else np.max([np.linalg.norm(d["uv"][:, a] - d["uv"][:, b], axis=1) for a, b in ((0, 1), (1, 2), (0, 2))], 0)
    sp0 = np.max([np.linalg.norm(d["uv0"][:, a] - d["uv0"][:, b], axis=1) for a, b in ((0, 1), (1, 2), (0, 2))], 0)
    print("uv span per triangle: original p99 %.4f max %.3f | decimated p99 %.4f max %.3f, >0.05: %.2f%%" % (np.percentile(sp0, 99), sp0.max(), np.percentile(sp, 99), sp.max(), 100 * (sp > 0.05).mean()))
