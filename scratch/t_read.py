import time, numpy as np, sys
sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_garment
t = time.time(); b = load_body("../GarmentFit/work/target_body.fbx"); print("body %.1fs" % (time.time() - t), b.verts.shape, len(b.bones), len(b.nodes), b.file_axes, b.unit_meters, flush=True)
d = np.load("../GarmentFit/work/Dapper_in.npz")
print("max vert diff vs prototype (m):", np.abs(b.verts - d["body_v"]).max(), "faces equal:", np.array_equal(np.sort(b.faces, 1), np.sort(d["body_f"], 1)))
pb = [str(x) for x in d["bones"]]; bi = {n: i for i, n in enumerate(b.bones)}
miss = [n for n in pb if n not in bi]; print("prototype bones missing here:", miss[:5], "extra here:", [n for n in b.bones if n not in pb][:5])
dp = max(np.abs(b.rest[bi[n]][:3, 3] - d["rest"][k][:3, 3]).max() for k, n in enumerate(pb))
print("max joint position diff (m):", dp)
# weights: compare dominant bone
dom_me = np.array([b.bones[i] for i in b.w_idx[:, 0]]); dom_pr = np.array([pb[i] for i in d["w_idx"][:, 0]])
print("dominant bone agreement:", (dom_me == dom_pr).mean())
t = time.time(); g = load_garment("testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.fbx"); print("garment %.1fs" % (time.time() - t), g.verts.shape, g.faces.shape, g.verts.min(0).round(3), g.verts.max(0).round(3), g.textures.keys(), g.material_names)
