import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    f = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/night/fez18/new_fez.fbx")
    print([k for k in vars(f)])
    for k in vars(f):
        v = getattr(f, k)
        if isinstance(v, np.ndarray): print(k, v.shape, v.dtype)
