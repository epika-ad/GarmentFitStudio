import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    f = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/night/fez18/fez_in_ue2.fbx")
    used = {}
    for i in range(len(f.verts)):
        for b, w in zip(f.w_idx[i], f.w_val[i]):
            if w > 0: used[f.bones[b]] = used.get(f.bones[b], 0) + 1
    print("bones in file", len(f.bones), "weights on", used)
    hi = f.bones.index("head"); p = hi; chain = []
    while p >= 0: chain.append(f.bones[p]); p = f.parents[p]
    print("head chain", chain)
