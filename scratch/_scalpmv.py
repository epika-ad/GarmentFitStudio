import sys, json, numpy as np
for C in sys.argv[1:]:
    J = json.load(open("output/newpeople/%s_Tripo_tuck.json" % C)); src = np.array(json.load(open("input/newpeople/%s.json" % C))["lods"][0]); mv = np.array(J["lods"][0])
    top = src[:, 2].max(); scalp = src[:, 2] > top - 12; m = np.linalg.norm(mv, axis=1)
    print("%s: scalp pts %d, moved >1mm %d, max %.1f cm | whole face moved >1mm %d" % (C, scalp.sum(), (m[scalp] > 0.1).sum(), m[scalp].max(), (m > 0.1).sum()))
