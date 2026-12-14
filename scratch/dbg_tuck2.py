import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"]); fv, ff = worker.call("load_face", f["face"], body)
    fb = worker.call("load_body", f["face"]); print("O06 face verts", len(fv), len(fb.verts), "bones", len(fb.bones))
    L0 = np.array(json.load(open("output/pilot/o10_face.json"))["lods"][0]); print("O10 LOD0", len(L0))
