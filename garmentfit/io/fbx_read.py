"""Reading bodies and garments (FBX through ufbx, GLB/GLTF/OBJ through trimesh).

Fit space (used by every core module): metres, right-handed, Z up, the character faces -Y, X is the character's left.
That is the axis system of Unreal's FBX exports and of Blender, so MetaHuman bodies need only a unit change.

Note on the ufbx Python binding (0.0.5): objects reached through a chain of temporary lists can be freed while still in
use and crash the interpreter. Always keep the scene, the list and the element in local variables, walk meshes through
`scene.nodes`, and never call dir() on ufbx objects.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

AXIS_VEC = {0: (1, 0, 0), 1: (-1, 0, 0), 2: (0, 1, 0), 3: (0, -1, 0), 4: (0, 0, 1), 5: (0, 0, -1)}


_KEEP: list = []   # every ufbx object we touch stays referenced (see the module note)


def _k(obj):
    _KEEP.append(obj)
    return obj


def release():
    """Drop the kept ufbx objects. Only call this in a reader process that is about to exit."""
    _KEEP.clear()


class InputError(Exception):
    """A problem with the user's file, with a message that says how to fix it."""


def _mat(m) -> np.ndarray:
    """ufbx Matrix (3 columns + translation) -> 4x4 numpy."""
    M = np.eye(4)
    M[:3, 0] = (m.c0.x, m.c0.y, m.c0.z)
    M[:3, 1] = (m.c1.x, m.c1.y, m.c1.z)
    M[:3, 2] = (m.c2.x, m.c2.y, m.c2.z)
    M[:3, 3] = (m.c3.x, m.c3.y, m.c3.z)
    return M


def axis_conversion(right: int, up: int, front: int, unit_meters: float) -> np.ndarray:
    """4x4 matrix from a file's space (its axes and unit) to fit space."""
    F = np.array([AXIS_VEC[right], AXIS_VEC[up], AXIS_VEC[front]], float).T   # file basis vectors as columns
    T = np.array([(1, 0, 0), (0, 0, 1), (0, -1, 0)], float).T                 # the same three directions in fit space
    C = np.eye(4)
    C[:3, :3] = T @ np.linalg.inv(F) * unit_meters
    return C


def _xf(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ M[:3, :3].T + M[:3, 3]


def _triangulate(face_begin: np.ndarray, face_count: np.ndarray):
    """corner index triples for fan triangulation, plus the polygon each triangle came from."""
    tri, src = [], []
    for fi, (b, n) in enumerate(zip(face_begin, face_count)):
        for k in range(1, n - 1):
            tri.append((b, b + k, b + k + 1)); src.append(fi)
    return np.array(tri, np.int64).reshape(-1, 3), np.array(src, np.int64)


@dataclass
class SkeletonNode:
    """One node of the body's hierarchy, kept in the body file's own space so it can be written back unchanged."""
    name: str
    parent: int                  # index into Body.nodes, -1 for a top node
    kind: str                    # "LimbNode", "Root" or "Null"
    local: np.ndarray            # 4x4 node-to-parent, file space
    world: np.ndarray            # 4x4 node-to-world at bind time, file space


@dataclass
class Body:
    path: str
    verts: np.ndarray            # (n,3) fit space, bind pose
    faces: np.ndarray            # (m,3)
    bones: list                  # names of the skinning bones, in the order of w_idx
    parents: np.ndarray          # parent index into `bones` (-1 for none)
    rest: np.ndarray             # (b,4,4) bone bind matrices, fit space, orthonormal rotation
    w_idx: np.ndarray            # (n,8) bone index or -1
    w_val: np.ndarray            # (n,8)
    # needed to write a garment back onto this skeleton
    file_axes: tuple = (0, 4, 3)
    unit_meters: float = 0.01
    to_fit: np.ndarray = field(default_factory=lambda: np.eye(4))
    nodes: list = field(default_factory=list)        # SkeletonNode, file space, parents before children
    bind_world: dict = field(default_factory=dict)   # bone name -> 4x4 bind matrix, file space
    mesh_world: np.ndarray = field(default_factory=lambda: np.eye(4))
    mesh_name: str = "Body"
    uv: np.ndarray = None            # (m,3,2) per triangle corner
    mat: np.ndarray = None           # (m,) material slot per triangle
    material_names: list = field(default_factory=list)


@dataclass
class Garment:
    path: str
    verts: np.ndarray            # (n,3) fit space, the garment's own pose
    faces: np.ndarray            # (m,3)
    uv: np.ndarray               # (m,3,2) per triangle corner, or zeros
    mat: np.ndarray              # (m,) material slot per triangle
    material_names: list
    textures: dict               # role -> path (diffuse, normal, roughness, metallic) when found next to the file
    was_skinned: bool = False    # True for full rigged characters (Meshy "biped" downloads)


# --------------------------------------------------------------------------------------------------------------- FBX

def _load_fbx(path: str):
    try:
        import ufbx
    except ImportError as e:  # pragma: no cover
        raise InputError("The FBX reader (ufbx) is missing from this installation.") from e
    if not os.path.exists(path):
        raise InputError("File not found: %s" % path)
    try:
        return _k(ufbx.load_file(path))
    except Exception as e:
        raise InputError("Can't read %s as FBX (%s). Re-export it as binary FBX 2014 or newer." % (os.path.basename(path), e)) from e


def _scene_conversion(scene) -> tuple:
    st = _k(scene.settings)
    ax = _k(st.axes)
    axes = (int(ax.right), int(ax.up), int(ax.front))
    um = float(st.unit_meters) or 0.01
    return axes, um, axis_conversion(*axes, um)


def _mesh_nodes(scene):
    nodes = _k(scene.nodes)
    out = []
    for i in range(len(nodes)):
        n = _k(nodes[i])
        m = n.mesh
        if m is not None:
            out.append((n, _k(m)))
    return out


def _mesh_arrays(node, mesh, C):
    V = np.asarray(_k(mesh.vertices), dtype=np.float64).reshape(-1, 3)
    G = C @ _mat(_k(node.geometry_to_world))
    Vw = _xf(G, V)
    vi = np.asarray(_k(mesh.vertex_indices), dtype=np.int64)
    FA = np.asarray(_k(mesh.faces), dtype=np.int64).reshape(-1, 2)
    corners, src = _triangulate(FA[:, 0], FA[:, 1])
    tri = vi[corners]
    uvs = np.zeros((len(tri), 3, 2), np.float32)
    uv = _k(mesh.vertex_uv)
    if uv.exists:
        UV = np.asarray(_k(uv.values), dtype=np.float64).reshape(-1, 2)
        UI = np.asarray(_k(uv.indices), dtype=np.int64)
        uvs = UV[UI[corners]].astype(np.float32)
    fmat = _k(mesh.face_material)
    fm = np.asarray(fmat, dtype=np.int64) if len(fmat) else np.zeros(len(FA), np.int64)
    mats = _k(mesh.materials)
    names = [_k(mats[k]).name for k in range(len(mats))] or ["Material"]
    return Vw, tri, uvs, fm[src], names


def load_body(path: str) -> Body:
    """Read a rigged body: the largest skinned mesh, its skin weights and the whole node hierarchy."""
    scene = _load_fbx(path)
    axes, um, C = _scene_conversion(scene)
    best = None
    for node, mesh in _mesh_nodes(scene):
        sds = _k(mesh.skin_deformers)
        if len(sds) and (best is None or mesh.num_vertices > best[1].num_vertices):
            best = (node, mesh)
    if best is None:
        raise InputError("%s has no skinned mesh. Export the body as a skeletal mesh with its skeleton (in Unreal: right-click the body mesh, "
                         "Asset Actions > Export, FBX)." % os.path.basename(path))
    node, mesh = best
    V = np.asarray(_k(mesh.vertices), dtype=np.float64).reshape(-1, 3)
    mesh_world_file = _mat(_k(node.geometry_to_world))
    Vw = _xf(C @ mesh_world_file, V)
    vi = np.asarray(_k(mesh.vertex_indices), dtype=np.int64)
    FA = np.asarray(_k(mesh.faces), dtype=np.int64).reshape(-1, 2)
    corners, src_poly = _triangulate(FA[:, 0], FA[:, 1])
    tri = vi[corners]
    buv = np.zeros((len(tri), 3, 2), np.float32)
    uvl = _k(mesh.vertex_uv)
    if uvl.exists:
        UVv = np.asarray(_k(uvl.values), dtype=np.float64).reshape(-1, 2); UIi = np.asarray(_k(uvl.indices), dtype=np.int64)
        buv = UVv[UIi[corners]].astype(np.float32)
    fmat = _k(mesh.face_material)
    bmat = (np.asarray(fmat, dtype=np.int64) if len(fmat) else np.zeros(len(FA), np.int64))[src_poly]
    mats = _k(mesh.materials)
    bmat_names = [_k(mats[k]).name for k in range(len(mats))] or ["Body"]

    # node hierarchy (file space), parents before children
    nodes = _k(scene.nodes)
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
        idx_of[eid] = len(hier) - 1

    # skin
    sds = _k(mesh.skin_deformers)
    sk = _k(sds[0])
    clusters = _k(sk.clusters)
    bone_names, bind = [], {}
    K = 8
    acc = [[] for _ in range(len(V))]
    for ci in range(len(clusters)):
        cl = _k(clusters[ci])
        bn = _k(cl.bone_node)
        if bn is None:
            continue
        name = bn.name
        b = len(bone_names); bone_names.append(name)
        bind[name] = _mat(_k(cl.bind_to_world))
        vs = np.asarray(_k(cl.vertices), dtype=np.int64)
        ws = np.asarray(_k(cl.weights), dtype=np.float64)
        for v_, w_ in zip(vs, ws):
            if w_ > 1e-4:
                acc[v_].append((w_, b))
    w_idx = np.full((len(V), K), -1, np.int32)
    w_val = np.zeros((len(V), K), np.float32)
    for v_, lst in enumerate(acc):
        lst.sort(reverse=True)
        lst = lst[:K]
        tot = sum(w for w, _ in lst) or 1.0
        for k, (w_, b) in enumerate(lst):
            w_idx[v_, k] = b; w_val[v_, k] = w_ / tot
    if (w_idx[:, 0] < 0).mean() > 0.5:
        raise InputError("Most of the body has no skin weights. Re-export the body with its skeleton.")

    # bone rest matrices in fit space (orthonormal rotation, metres) and parents among the skinning bones
    rest = np.zeros((len(bone_names), 4, 4))
    for b, name in enumerate(bone_names):
        M = C @ bind[name]
        R = M[:3, :3]; M[:3, :3] = R / np.linalg.norm(R, axis=0, keepdims=True)
        rest[b] = M
    hier_idx = {h.name: i for i, h in enumerate(hier)}
    bix = {n: i for i, n in enumerate(bone_names)}
    parents = np.full(len(bone_names), -1, np.int32)
    for b, name in enumerate(bone_names):
        h = hier_idx.get(name)
        while h is not None and h >= 0:
            h = hier[h].parent
            if h >= 0 and hier[h].name in bix:
                parents[b] = bix[hier[h].name]; break
    # parents must come before children for forward kinematics: reorder if needed
    order_b = _topo_order(parents)
    if not np.array_equal(order_b, np.arange(len(order_b))):
        remap = np.empty(len(order_b), np.int64); remap[order_b] = np.arange(len(order_b))
        bone_names = [bone_names[i] for i in order_b]
        rest = rest[order_b]
        parents = np.array([remap[parents[i]] if parents[i] >= 0 else -1 for i in order_b], np.int32)
        w_idx = np.where(w_idx >= 0, remap[np.maximum(w_idx, 0)], -1).astype(np.int32)
    return Body(path, Vw, tri, bone_names, parents, rest, w_idx, w_val, axes, um, C, hier, bind, mesh_world_file, node.name,
                buv, bmat, bmat_names)


def _topo_order(parents: np.ndarray) -> np.ndarray:
    n = len(parents); done = np.zeros(n, bool); out = []
    def visit(i):
        if done[i]:
            return
        if parents[i] >= 0:
            visit(parents[i])
        done[i] = True; out.append(i)
    for i in range(n):
        visit(i)
    return np.array(out, np.int64)


def load_face(path: str, body: Body) -> np.ndarray:
    """A MetaHuman face mesh (its neck skin) moved onto the body's skeleton by its neck_01 and head joints.
    Returns (verts, faces) in fit space."""
    scene = _load_fbx(path)
    axes, um, C = _scene_conversion(scene)
    mn = _mesh_nodes(scene)
    if not mn:
        raise InputError("%s contains no mesh." % os.path.basename(path))
    node, mesh = max(mn, key=lambda nm: nm[1].num_vertices)
    V, tri, _, _, _ = _mesh_arrays(node, mesh, C)
    # joints of the face skeleton
    nodes = _k(scene.nodes); J = {}
    for i in range(len(nodes)):
        n = _k(nodes[i])
        if n.name in ("neck_01", "head"):
            J[n.name] = _xf(C, _mat(_k(n.node_to_world))[:3, 3][None])[0]
    bix = {n: i for i, n in enumerate(body.bones)}
    if len(J) < 2 or "neck_01" not in bix or "head" not in bix:
        return V, tri
    fn1, fh = J["neck_01"], J["head"]
    bn1, bh = body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3]
    a = (fh - fn1) / np.linalg.norm(fh - fn1); b = (bh - bn1) / np.linalg.norm(bh - bn1)
    v = np.cross(a, b); c = float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c) if c > -0.999 else -np.eye(3)
    return (V - fn1) @ R.T + bn1, tri


def load_garment(path: str) -> Garment:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".fbx":
        scene = _load_fbx(path)
        axes, um, C = _scene_conversion(scene)
        parts = []
        skinned = False
        for node, mesh in _mesh_nodes(scene):
            if mesh.num_faces == 0:
                continue
            if len(_k(mesh.skin_deformers)):
                skinned = True
            parts.append(_mesh_arrays(node, mesh, C))
        if not parts:
            raise InputError("%s contains no mesh." % os.path.basename(path))
    elif ext in (".glb", ".gltf", ".obj"):
        parts = _load_trimesh(path)
        skinned = False
    else:
        raise InputError("Unsupported garment format %s. Use FBX, GLB, GLTF or OBJ." % ext)
    V, F, UV, M, names = [], [], [], [], []
    off = 0
    for Vw, tri, uvs, fm, nm in parts:
        V.append(Vw); F.append(tri + off); UV.append(uvs); M.append(fm + len(names)); names += nm; off += len(Vw)
    g = Garment(path, np.vstack(V), np.vstack(F), np.vstack(UV), np.concatenate(M), names, find_textures(path), skinned)
    if len(g.faces) == 0:
        raise InputError("%s has no faces." % os.path.basename(path))
    return g


def _load_trimesh(path):
    import trimesh
    sc = trimesh.load(path, force="scene", process=False)
    parts = []
    # glTF is Y up, metres, front +Z
    C = axis_conversion(0, 2, 4, 1.0)
    for name, geom in sc.geometry.items():
        if not hasattr(geom, "faces") or len(geom.faces) == 0:
            continue
        T = np.eye(4)
        try:
            T = sc.graph.get(sc.graph.geometry_nodes[name][0])[0]
        except Exception:
            pass
        V = _xf(C @ T, np.asarray(geom.vertices, float))
        Fc = np.asarray(geom.faces, np.int64)
        uv = getattr(getattr(geom, "visual", None), "uv", None)
        uvs = np.asarray(uv, np.float32)[Fc] if uv is not None and len(uv) == len(geom.vertices) else np.zeros((len(Fc), 3, 2), np.float32)
        parts.append((V, Fc, uvs, np.zeros(len(Fc), np.int64), [name]))
    return parts


TEX_ROLES = {"normal": ("_normal", "_n."), "roughness": ("_roughness", "_r."), "metallic": ("_metallic",), "diffuse": ("",)}


def find_textures(path: str) -> dict:
    """Textures next to the garment file (Meshy names them <name>.png, <name>_normal.png, <name>_roughness.png ...)."""
    d = os.path.dirname(os.path.abspath(path))
    ext = (".png", ".jpg", ".jpeg", ".tga")
    pngs = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(ext)]
    # FBX embedded-media folder (<name>.fbm: Tripo Color.jpg / tripo_normal_*.jpg, Meshy *_basecolor.jpg)
    fbm = os.path.splitext(os.path.abspath(path))[0] + ".fbm"
    if os.path.isdir(fbm):
        pngs = [os.path.join(fbm, f) for f in os.listdir(fbm) if f.lower().endswith(ext)] + pngs
    out = {}
    for f in sorted(pngs, key=lambda x: (os.path.dirname(x) != fbm, len(os.path.basename(x)))):
        f = os.path.basename(f) if os.path.dirname(f) == d else f
        low = f.lower()
        if "metallic_roughness" in low:
            continue
        role = "diffuse"
        if "normal" in low:
            role = "normal"
        elif "roughness" in low:
            role = "roughness"
        elif "metallic" in low:
            role = "metallic"
        out.setdefault(role, f if os.path.isabs(f) else os.path.join(d, f))
    return out


def describe(path: str) -> dict:
    """What a file holds, for the app's forms: material slots (of the skinned mesh and of all meshes), sizes, skeleton."""
    import numpy as _np
    info = dict(path=path, skinned=False, materials=[], all_materials=[], bones=0, verts=0, tris=0, height_cm=0.0, ue_skeleton=False, cc_skeleton=False)
    try:
        b = load_body(path)
        info.update(skinned=True, materials=list(b.material_names), bones=len(b.bones), verts=int(len(b.verts)), tris=int(len(b.faces)),
                    height_cm=round(100 * float(_np.ptp(b.verts[:, 2])), 1), ue_skeleton="pelvis" in b.bones and "spine_01" in b.bones,
                    cc_skeleton=any(n.startswith("CC_Base_") for n in b.bones))
    except InputError:
        pass
    try:
        g = load_garment(path)
        info["all_materials"] = list(dict.fromkeys(g.material_names))
        if not info["skinned"]:
            info.update(materials=info["all_materials"], verts=int(len(g.verts)), tris=int(len(g.faces)), height_cm=round(100 * float(_np.ptp(g.verts[:, 2])), 1))
        info["textures"] = g.textures
    except InputError:
        if not info["skinned"]:
            raise
    return info
