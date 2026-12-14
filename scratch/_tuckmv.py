import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    J = json.load(open(sys.argv[1])); L0 = np.array(J["lods"][0]); print(list(J.keys()))
    src = np.array(json.load(open(sys.argv[2]))["lods"][0])          # input/newpeople/<C>.json: untucked UE positions (cm)
    d = L0 if L0.shape == src.shape else None
    mv = np.linalg.norm(L0, axis=1); big = mv > 1.5
    print("moved >1.5 cm:", big.sum(), "of", len(mv), "| max %.1f cm" % mv.max())
    P = src[big]; M = L0[big]
    print("their z (cm): %.1f..%.1f | radius from x=0,y=mean: %.1f..%.1f" % (P[:, 2].min(), P[:, 2].max(), np.abs(P[:, 0]).min(), np.abs(P[:, 0]).max()))
    print("mean move dir (x,y,z) cm:", M.mean(0).round(2), "| z-part share:", (np.abs(M[:, 2]) / (mv[big] + 1e-9)).mean().round(2))
    zs = np.percentile(src[:, 2], [0, 5, 50]); print("face z pct 0/5/50:", zs.round(1))
