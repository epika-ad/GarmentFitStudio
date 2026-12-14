"""mk_wrap_run.py <wrap.npz> <body.fbx> <out dir>: a 'fit run' folder for a head covering (all head weights), so tuck_face.py can
tuck the neck / flap / ears under it."""
import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    body = worker.call("load_body", sys.argv[2]); z = np.load(sys.argv[1]); G, F = z["G"], z["F"]; h = body.bones.index("head")
    TI = np.full((len(G), 6), -1, np.int32); TW = np.zeros((len(G), 6), np.float32); TI[:, 0] = h; TW[:, 0] = 1
    os.makedirs(sys.argv[3], exist_ok=True); np.savez(os.path.join(sys.argv[3], "debug_fit.npz"), GR=G, F=F, keep=np.ones(len(F), bool), TI=TI, TW=TW); print("ok")
