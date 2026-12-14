p = "garmentfit/io/fbx_read.py"
s = open(p, encoding="utf-8").read()
R = []
R.append(('''class InputError(Exception):''', '''_KEEP: list = []   # every ufbx object we touch stays referenced (see the module note)


def _k(obj):
    _KEEP.append(obj)
    return obj


def release():
    """Drop the kept ufbx objects. Only call this in a reader process that is about to exit."""
    _KEEP.clear()


class InputError(Exception):'''))
R.append(('''        return ufbx.load_file(path)''', '''        return _k(ufbx.load_file(path))'''))
R.append(('''    st = scene.settings
    ax = st.axes''', '''    st = _k(scene.settings)
    ax = _k(st.axes)'''))
R.append(('''    nodes = scene.nodes
    out = []
    for i in range(len(nodes)):
        n = nodes[i]
        m = n.mesh
        if m is not None:
            out.append((n, m))
    return out''', '''    nodes = _k(scene.nodes)
    out = []
    for i in range(len(nodes)):
        n = _k(nodes[i])
        m = n.mesh
        if m is not None:
            out.append((n, _k(m)))
    return out'''))
R.append(('''    vi = np.asarray(mesh.vertex_indices, dtype=np.int64)
    faces = mesh.faces
    fb = np.empty(len(faces), np.int64)
    fc = np.empty(len(faces), np.int64)
    for k in range(len(faces)):
        f = faces[k]
        fb[k] = f.index_begin
        fc[k] = f.num_indices
    corners, src = _triangulate(fb, fc)''', '''    vi = np.asarray(_k(mesh.vertex_indices), dtype=np.int64)
    FA = np.asarray(_k(mesh.faces), dtype=np.int64).reshape(-1, 2)
    corners, src = _triangulate(FA[:, 0], FA[:, 1])'''))
R.append(('''    uv = mesh.vertex_uv
    if uv.exists:
        UV = np.asarray(uv.values, dtype=np.float64).reshape(-1, 2)
        UI = np.asarray(uv.indices, dtype=np.int64)''', '''    uv = _k(mesh.vertex_uv)
    if uv.exists:
        UV = np.asarray(_k(uv.values), dtype=np.float64).reshape(-1, 2)
        UI = np.asarray(_k(uv.indices), dtype=np.int64)'''))
R.append(('''    fm = np.asarray(mesh.face_material, dtype=np.int64) if len(mesh.face_material) else np.zeros(len(fb), np.int64)
    mats = mesh.materials
    names = [mats[k].name for k in range(len(mats))] or ["Material"]''', '''    fmat = _k(mesh.face_material)
    fm = np.asarray(fmat, dtype=np.int64) if len(fmat) else np.zeros(len(FA), np.int64)
    mats = _k(mesh.materials)
    names = [_k(mats[k]).name for k in range(len(mats))] or ["Material"]'''))
R.append(('''    V = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    G = C @ _mat(node.geometry_to_world)''', '''    V = np.asarray(_k(mesh.vertices), dtype=np.float64).reshape(-1, 3)
    G = C @ _mat(_k(node.geometry_to_world))'''))
R.append(('''        sds = mesh.skin_deformers
        if len(sds) and''', '''        sds = _k(mesh.skin_deformers)
        if len(sds) and'''))
R.append(('''    V = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    mesh_world_file = _mat(node.geometry_to_world)
    Vw = _xf(C @ mesh_world_file, V)
    vi = np.asarray(mesh.vertex_indices, dtype=np.int64)
    faces = mesh.faces
    fb = np.empty(len(faces), np.int64); fc = np.empty(len(faces), np.int64)
    for k in range(len(faces)):
        f = faces[k]; fb[k] = f.index_begin; fc[k] = f.num_indices
    corners, _ = _triangulate(fb, fc)''', '''    V = np.asarray(_k(mesh.vertices), dtype=np.float64).reshape(-1, 3)
    mesh_world_file = _mat(_k(node.geometry_to_world))
    Vw = _xf(C @ mesh_world_file, V)
    vi = np.asarray(_k(mesh.vertex_indices), dtype=np.int64)
    FA = np.asarray(_k(mesh.faces), dtype=np.int64).reshape(-1, 2)
    corners, _ = _triangulate(FA[:, 0], FA[:, 1])'''))
R.append(('''    nodes = scene.nodes
    idx_of = {}
    hier = []
    order = []
    for i in range(len(nodes)):
        n = nodes[i]
        if n.is_root:
            continue
        order.append(i)
    # sort by depth so parents come first
    def depth(n):
        d = 0; p = n.parent
        while p is not None and not p.is_root:
            d += 1; p = p.parent
        return d
    order.sort(key=lambda i: depth(nodes[i]))
    for i in order:
        n = nodes[i]
        if n.mesh is not None:
            continue
        p = n.parent
        pi = idx_of.get(p.element_id, -1) if (p is not None and not p.is_root) else -1
        kind = "LimbNode" if n.bone is not None else "Null"
        hier.append(SkeletonNode(n.name, pi, kind, _mat(n.node_to_parent), _mat(n.node_to_world)))
        idx_of[n.element_id] = len(hier) - 1''', '''    nodes = _k(scene.nodes)
    info = {}
    for i in range(len(nodes)):
        n = _k(nodes[i])
        p = _k(n.parent)
        info[n.element_id] = dict(n=n, name=n.name, root=bool(n.is_root), parent=(p.element_id if p is not None else None),
                                  mesh=n.mesh is not None, bone=n.bone is not None, depth=int(n.node_depth))
    idx_of = {}
    hier = []
    for eid, d in sorted(info.items(), key=lambda kv: kv[1]["depth"]):
        if d["root"] or d["mesh"]:
            continue
        pd = info.get(d["parent"])
        pi = idx_of.get(d["parent"], -1) if (pd is not None and not pd["root"]) else -1
        n = d["n"]
        hier.append(SkeletonNode(d["name"], pi, "LimbNode" if d["bone"] else "Null", _mat(_k(n.node_to_parent)), _mat(_k(n.node_to_world))))
        idx_of[eid] = len(hier) - 1'''))
R.append(('''    sk = mesh.skin_deformers[0]
    clusters = sk.clusters''', '''    sds = _k(mesh.skin_deformers)
    sk = _k(sds[0])
    clusters = _k(sk.clusters)'''))
R.append(('''        cl = clusters[ci]
        bn = cl.bone_node''', '''        cl = _k(clusters[ci])
        bn = _k(cl.bone_node)'''))
R.append(('''        bind[name] = _mat(cl.bind_to_world)
        vs = np.asarray(cl.vertices, dtype=np.int64)
        ws = np.asarray(cl.weights, dtype=np.float64)''', '''        bind[name] = _mat(_k(cl.bind_to_world))
        vs = np.asarray(_k(cl.vertices), dtype=np.int64)
        ws = np.asarray(_k(cl.weights), dtype=np.float64)'''))
R.append(('''    nodes = scene.nodes; J = {}
    for i in range(len(nodes)):
        n = nodes[i]
        if n.name in ("neck_01", "head"):
            J[n.name] = _xf(C, _mat(n.node_to_world)[:3, 3][None])[0]''', '''    nodes = _k(scene.nodes); J = {}
    for i in range(len(nodes)):
        n = _k(nodes[i])
        if n.name in ("neck_01", "head"):
            J[n.name] = _xf(C, _mat(_k(n.node_to_world))[:3, 3][None])[0]'''))
R.append(('''            if len(mesh.skin_deformers):''', '''            if len(_k(mesh.skin_deformers)):'''))
for a, b in R:
    assert a in s, a[:60]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s)
print("patched", len(R))
