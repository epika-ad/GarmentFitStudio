import sys, time, pickle, numpy as np
sys.path.insert(0, ".")
from garmentfit.core.fit import fit
if __name__ == "__main__":
    b = pickle.load(open("scratch/body.pkl", "rb"))
    d = np.load("scratch/dapper_dec.npz")
    t = time.time()
    r = fit(b, d["V"], d["F"], cover="jaw:floor", posefit="none", sleeve_align=True, slim=0.92, margin=0.009)
    print("fit %.1fs verdict %s qa %s" % (time.time() - t, r["verdict"], r["qa"]))
    np.savez("scratch/dapper_fit.npz", **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
