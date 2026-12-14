import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.io.fbx_write import write_skinned_garment
    body = worker.call("load_body", Library().files("Officials (O06)")["body"]); z = np.load("output/o01_hat/cap_isa_tr0.npz")
    G, F, UV = z["G"], z["F"], z["uv"]; h = body.bones.index("head")
    wi = np.full((len(G), 4), -1, np.int32); wv = np.zeros((len(G), 4), np.float32); wi[:, 0] = h; wv[:, 0] = 1
    write_skinned_garment("output/o01_hat/O01_Qeleshe.fbx", body, G, F, UV, np.zeros(len(F), np.int32), ["M_Qeleshe_Felt"], wi, wv, mesh_name="SK_O01_Qeleshe")
    print("written")
