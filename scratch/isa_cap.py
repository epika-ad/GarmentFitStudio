import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
if __name__ == "__main__":
    W = "C:/Users/user/Documents/CharacterFix/work/mh_isa/"
    cc = worker.call("load_body", W + "isa.fbx"); mh = worker.call("load_body", W + "mh_body.fbx"); face = worker.call("load_body", W + "mh_face.fbx")
    k = cc.material_names.index("tripo_mat_d5f47c0f"); sel = cc.mat == k
    F = cc.faces[sel]; used = np.unique(F); rm = -np.ones(len(cc.verts), int); rm[used] = np.arange(len(used)); V = cc.verts[used]; F2 = rm[F]
    cbix = {n: i for i, n in enumerate(cc.bones)}; mbix = {n: i for i, n in enumerate(mh.bones)}
    # head skin top of each: align the cap on the skull top and centre (the MetaHuman skull comes from the conform to his head)
    cs = cc.verts[np.unique(cc.faces[cc.mat == cc.material_names.index("Std_Skin_Head")])]
    ms = face.verts[np.unique(face.faces[face.mat == 0])]
    def top(P):
        z1 = P[:, 2].max(); m = P[:, 2] > z1 - 0.06; return np.array([np.median(P[m, 0]), np.median(P[m, 1]), z1])
    t = top(ms) - top(cs)
    s = np.ptp(ms[ms[:, 2] > ms[:, 2].max() - 0.06][:, 0]) / np.ptp(cs[cs[:, 2] > cs[:, 2].max() - 0.06][:, 0])
    c0 = top(cs); V2 = (V - c0) * s + c0 + t
    print("cap move %.1f cm, scale %.3f" % (100 * np.linalg.norm(t), s))
    WI = np.full((len(V2), 6), -1, np.int32); WV = np.zeros((len(V2), 6), np.float32); WI[:, 0] = mbix["head"]; WV[:, 0] = 1
    write_skinned_garment(W + "isa_cap.fbx", mh, V2, F2, cc.uv[sel], np.zeros(len(F2), int), ["tripo_mat_d5f47c0f"], WI, WV, mesh_name="SK_IsaBoletini_Qeleshe")
    print("cap written", len(V2), "verts")
