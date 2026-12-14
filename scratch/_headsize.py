import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    for C in sys.argv[1:]:
        b = worker.call("load_body", "input/newpeople/%s_body.fbx" % C); fv, _ = worker.call("load_face", "input/newpeople/%s_face.fbx" % C, b)
        m = np.abs(fv[:, 0] - fv[:, 0].mean()) < 0.02; nose = fv[m][np.argmin(fv[m, 1])]; crown = fv[:, 2].max()
        print("%s crown-nose %.3f m, head width %.3f m" % (C, crown - nose[2], np.ptp(fv[fv[:, 2] > nose[2] + 0.05, 0])))
