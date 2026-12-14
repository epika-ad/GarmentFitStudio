import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    body = worker.call("load_body", Library().files("Officials (O06)")["body"]); hj = body.rest[body.bones.index("head")][:3, 3]
    for o in sys.argv[1:]:
        fv, _ = worker.call("load_face", "output/faces/%s_face.fbx" % o, body)
        m = (np.abs(fv[:, 0] - fv[:, 0].mean()) < 0.02) & (fv[:, 2] > hj[2] - 0.15); nose = fv[m][np.argmin(fv[m, 1])]
        print("%s: nose tip z - head joint z = %.1f cm, crown - head joint = %.1f cm" % (o, 100 * (nose[2] - hj[2]), 100 * (fv[:, 2].max() - hj[2])))
