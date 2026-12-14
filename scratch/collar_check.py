import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.core.fitgates import neck_outside_collar
    from garmentfit.core.weightrules import remap_to_body, _sparse
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"]); fv, ff = worker.call("load_face", f["face"], body)
    FWI, FWV = _sparse(remap_to_body(worker.call("load_body", f["face"]), body), 8)
    poses = {"rest": np.tile(np.eye(4), (len(body.bones), 1, 1))}
    poses.update({k: qa.fk(body, v) for k, v in qa.HEAD_POSES.items()})
    if len(sys.argv) > 2: poses["unreal idle"] = uepose.load(sys.argv[2], body)[0]
    for run in sys.argv[1].split(","):
        z = np.load(os.path.join(run, "debug_fit.npz"))
        print(run, neck_outside_collar(body, z["GR"], z["F"][z["keep"]], z["TI"], z["TW"], fv, FWI, FWV, poses))
