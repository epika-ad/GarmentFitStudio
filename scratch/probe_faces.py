import ufbx, numpy as np, time, sys
s = ufbx.load_file(sys.argv[1]); keep = []
nodes = s.nodes
for i in range(len(nodes)):
    n = nodes[i]; keep.append(n)
    m = n.mesh
    if m is None: continue
    keep.append(m)
    fl = m.faces; keep.append(fl)
    t = time.time()
    try:
        a = np.asarray(fl); print("faces asarray", a.shape, a.dtype, a[:3], "%.3fs" % (time.time() - t))
    except Exception as e: print("asarray fail", e)
    t = time.time(); f0 = [fl[k] for k in range(min(len(fl), 200000))]; print("loop 200k %.2fs" % (time.time() - t), type(f0[0]).__name__)
    print("num_tri", m.num_triangles, "max_face_tri", m.max_face_triangles, flush=True)
