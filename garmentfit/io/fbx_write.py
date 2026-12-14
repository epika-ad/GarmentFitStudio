"""Binary FBX 7.4 writer for a skinned garment on an existing skeleton. Written from the public description of the FBX
binary format; no third-party code.

The garment is written in the target body file's own axes and unit, and the body's node hierarchy is copied exactly
(same names, same local transforms), so engines bind the garment to the existing skeleton.
"""
from __future__ import annotations

import os
import struct
import zlib

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# --------------------------------------------------------------------------------------------- binary node encoding

class N:
    """One FBX node: a name, a list of typed properties, children."""
    __slots__ = ("name", "props", "kids")

    def __init__(self, name, *props):
        self.name = name; self.props = list(props); self.kids = []

    def add(self, name, *props):
        n = N(name, *props); self.kids.append(n); return n


class I32(int): pass
class I64(int): pass
class F64(float): pass
class Raw(bytes): pass


def _prop(p) -> bytes:
    if isinstance(p, bool):
        return b"C" + struct.pack("<?", p)
    if isinstance(p, I32):
        return b"I" + struct.pack("<i", p)
    if isinstance(p, (I64,)) or (isinstance(p, int) and not isinstance(p, bool)):
        return b"L" + struct.pack("<q", int(p))
    if isinstance(p, float):
        return b"D" + struct.pack("<d", p)
    if isinstance(p, Raw):
        return b"R" + struct.pack("<I", len(p)) + bytes(p)
    if isinstance(p, (str, bytes)):
        b = p.encode("utf-8") if isinstance(p, str) else p
        return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(p, np.ndarray):
        code = {np.dtype("float64"): b"d", np.dtype("float32"): b"f", np.dtype("int32"): b"i", np.dtype("int64"): b"l"}[p.dtype]
        raw = np.ascontiguousarray(p).tobytes()
        if len(raw) > 128:
            z = zlib.compress(raw, 6)
            return code + struct.pack("<III", len(p), 1, len(z)) + z
        return code + struct.pack("<III", len(p), 0, len(raw)) + raw
    raise TypeError("unsupported FBX property %r" % type(p))


def _node(n: N, offset: int) -> bytes:
    props = b"".join(_prop(p) for p in n.props)
    name = n.name.encode("ascii")
    head_len = 13 + len(name)
    body = bytearray()
    pos = offset + head_len + len(props)
    if n.kids:
        for k in n.kids:
            kb = _node(k, pos); body += kb; pos += len(kb)
        body += b"\0" * 13
    end = offset + head_len + len(props) + len(body)
    return struct.pack("<IIIB", end, len(n.props), len(props), len(name)) + name + props + bytes(body)


FOOT_ID = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
FOOT_MAGIC = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")


def write_nodes(path: str, top: list, version: int = 7400) -> None:
    out = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", version))
    for n in top:
        out += _node(n, len(out))
    out += b"\0" * 13
    out += FOOT_ID + b"\0" * 4          # Autodesk layout: footer id, 4 zero bytes, then pad to 16, version, 120 zeros, magic
    pad = (16 - (len(out) % 16)) % 16
    if pad == 0:
        pad = 16
    out += b"\0" * pad
    out += struct.pack("<I", version) + b"\0" * 120 + FOOT_MAGIC
    with open(path, "wb") as f:
        f.write(out)

# ------------------------------------------------------------------------------------------------- scene building

def _p70(parent: N, rows):
    P = parent.add("Properties70")
    for r in rows:
        P.add("P", *r)
    return P


def _lcl_rows(M: np.ndarray):
    """Lcl Translation / Rotation (XYZ euler, degrees) / Scaling from a 4x4 local matrix."""
    t = M[:3, 3]
    sc = np.linalg.norm(M[:3, :3], axis=0)
    R = M[:3, :3] / np.where(sc > 1e-12, sc, 1)
    if np.linalg.det(R) < 0:
        sc[0] = -sc[0]; R[:, 0] = -R[:, 0]
    e = Rot.from_matrix(R).as_euler("xyz", degrees=True)
    return [("Lcl Translation", "Lcl Translation", "", "A", *map(float, t)),
            ("Lcl Rotation", "Lcl Rotation", "", "A", *map(float, e)),
            ("Lcl Scaling", "Lcl Scaling", "", "A", *map(float, sc))]


def _m16(M: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(M.T.reshape(-1), dtype=np.float64)   # FBX stores matrices column by column


AXIS_FBX = {0: (0, 1), 1: (0, -1), 2: (1, 1), 3: (1, -1), 4: (2, 1), 5: (2, -1)}   # ufbx axis -> (index, sign)


def write_skinned_garment(path: str, body, verts_fit: np.ndarray, faces: np.ndarray, uv: np.ndarray, mat: np.ndarray,
                          material_names: list, w_idx: np.ndarray, w_val: np.ndarray, textures: dict | None = None,
                          mesh_name: str = "SK_Garment", normals_fit: np.ndarray | None = None, colors: np.ndarray | None = None,
                          uv2: np.ndarray | None = None) -> None:
    """Write the garment (fit space, rest pose) skinned to `body`'s skeleton.

    verts_fit (n,3); faces (m,3); uv (m,3,2) per corner; mat (m,) slot; w_idx/w_val (n,k) indices into body.bones.
    Unused vertices are dropped. Textures (role -> file) are referenced by relative path when they sit next to `path`.
    """
    textures = textures or {}
    used = np.unique(faces)
    remap = np.full(len(verts_fit), -1, np.int64); remap[used] = np.arange(len(used))
    V = verts_fit[used]; Fc = remap[faces]; WI = w_idx[used]; WV = w_val[used]
    # fit space -> body file space
    Cinv = np.linalg.inv(body.to_fit)
    Vf = V @ Cinv[:3, :3].T + Cinv[:3, 3]
    ids = iter(range(1000000000, 2000000000))
    nid = lambda: I64(next(ids))

    top = []
    hx = N("FBXHeaderExtension"); top.append(hx)
    hx.add("FBXHeaderVersion", I32(1003)); hx.add("FBXVersion", I32(7400)); hx.add("EncryptionType", I32(0))
    ts = hx.add("CreationTimeStamp"); ts.add("Version", I32(1000))
    for k, v in (("Year", 2026), ("Month", 1), ("Day", 1), ("Hour", 0), ("Minute", 0), ("Second", 0), ("Millisecond", 0)):
        ts.add(k, I32(v))
    hx.add("Creator", "GarmentFit Studio")
    top.append(N("FileId", Raw(bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1"))))   # pairs with FOOT_ID and this CreationTime; the Autodesk SDK checks the pair
    top.append(N("CreationTime", "1970-01-01 10:00:00:000"))
    top.append(N("Creator", "GarmentFit Studio"))

    gs = N("GlobalSettings"); top.append(gs); gs.add("Version", I32(1000))
    r, u, f = body.file_axes
    ui, us = AXIS_FBX[u]; fi, fs_ = AXIS_FBX[f]; ri, rs = AXIS_FBX[r]
    _p70(gs, [("UpAxis", "int", "Integer", "", I32(ui)), ("UpAxisSign", "int", "Integer", "", I32(us)),
              ("FrontAxis", "int", "Integer", "", I32(fi)), ("FrontAxisSign", "int", "Integer", "", I32(fs_)),
              ("CoordAxis", "int", "Integer", "", I32(ri)), ("CoordAxisSign", "int", "Integer", "", I32(rs)),
              ("OriginalUpAxis", "int", "Integer", "", I32(ui)), ("OriginalUpAxisSign", "int", "Integer", "", I32(us)),
              ("UnitScaleFactor", "double", "Number", "", float(body.unit_meters * 100.0)),
              ("OriginalUnitScaleFactor", "double", "Number", "", float(body.unit_meters * 100.0)),
              ("TimeMode", "enum", "", "", I32(6)), ("TimeSpanStart", "KTime", "Time", "", I64(0)), ("TimeSpanStop", "KTime", "Time", "", I64(46186158000))])

    docs = N("Documents"); top.append(docs); docs.add("Count", I32(1))
    doc = docs.add("Document", nid(), "", "Scene"); _p70(doc, [("SourceObject", "object", "", ""), ("ActiveAnimStackName", "KString", "", "", "")])
    doc.add("RootNode", I64(0))
    top.append(N("References"))

    objs = N("Objects"); conns = N("Connections")
    counts = {}

    def obj(kind, oid, name, cls, sub):
        counts[kind] = counts.get(kind, 0) + 1
        return objs.add(kind, oid, "%s\x00\x01%s" % (name, cls), sub)

    def C(child, parent, prop=None):
        if prop:
            conns.add("C", "OP", child, parent, prop)
        else:
            conns.add("C", "OO", child, parent)

    # ---- skeleton: the body's hierarchy, copied
    node_ids = []
    bone_world = {}
    for k, h in enumerate(body.nodes):
        oid = nid(); node_ids.append(oid)
        m = obj("Model", oid, h.name, "Model", "LimbNode" if h.kind == "LimbNode" else "Null")
        m.add("Version", I32(232))
        _p70(m, [("RotationActive", "bool", "", "", I32(1)), ("InheritType", "enum", "", "", I32(1)),
                 ("DefaultAttributeIndex", "int", "Integer", "", I32(0))] + _lcl_rows(h.local))
        m.add("Shading", True); m.add("Culling", "CullingOff")
        at = nid()
        a = obj("NodeAttribute", at, h.name, "NodeAttribute", "LimbNode" if h.kind == "LimbNode" else "Null")
        if h.kind == "LimbNode":
            _p70(a, [("Size", "double", "Number", "", 100.0)]); a.add("TypeFlags", "Skeleton")
        else:
            a.add("TypeFlags", "Null")
        C(at, oid)
        C(oid, node_ids[h.parent] if h.parent >= 0 else I64(0))
        bone_world[h.name] = (oid, h.world)

    # ---- mesh
    geo = nid()
    g = obj("Geometry", geo, mesh_name, "Geometry", "Mesh")
    g.add("Vertices", np.ascontiguousarray(Vf.reshape(-1), np.float64))
    pvi = Fc.astype(np.int32).copy(); pvi[:, 2] = -pvi[:, 2] - 1
    g.add("PolygonVertexIndex", pvi.reshape(-1))
    g.add("GeometryVersion", I32(124))
    if normals_fit is None:
        normals_fit = vertex_normals(V, Fc)
    Nf = normals_fit[used] if len(normals_fit) == len(verts_fit) else normals_fit
    Nf = Nf @ Cinv[:3, :3].T; Nf /= np.linalg.norm(Nf, axis=1, keepdims=True) + 1e-12
    ln = g.add("LayerElementNormal", I32(0)); ln.add("Version", I32(102)); ln.add("Name", "")
    ln.add("MappingInformationType", "ByPolygonVertex"); ln.add("ReferenceInformationType", "Direct")
    ln.add("Normals", np.ascontiguousarray(Nf[Fc].reshape(-1), np.float64))
    lu = g.add("LayerElementUV", I32(0)); lu.add("Version", I32(101)); lu.add("Name", "UVMap")
    lu.add("MappingInformationType", "ByPolygonVertex"); lu.add("ReferenceInformationType", "IndexToDirect")
    UVf = uv.reshape(-1, 2).astype(np.float64)
    q = np.round(UVf * 1e6).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    lu.add("UV", np.ascontiguousarray(UVf[first].reshape(-1), np.float64)); lu.add("UVIndex", inv.ravel().astype(np.int32))
    nm = max(1, len(material_names))
    lm = g.add("LayerElementMaterial", I32(0)); lm.add("Version", I32(101)); lm.add("Name", "")
    lm.add("MappingInformationType", "ByPolygon" if nm > 1 else "AllSame"); lm.add("ReferenceInformationType", "IndexToDirect")
    lm.add("Materials", np.clip(mat, 0, nm - 1).astype(np.int32) if nm > 1 else np.zeros(1, np.int32))
    if colors is not None:                                     # optional per-vertex RGBA (0..1), e.g. cloth weights for Unreal
        lc = g.add("LayerElementColor", I32(0)); lc.add("Version", I32(101)); lc.add("Name", "Col")
        lc.add("MappingInformationType", "ByPolygonVertex"); lc.add("ReferenceInformationType", "Direct")
        lc.add("Colors", np.ascontiguousarray(np.asarray(colors, np.float64)[used][Fc].reshape(-1), np.float64))
    if uv2 is not None:                                        # optional second UV set (UV channel 1 in Unreal)
        lu2 = g.add("LayerElementUV", I32(1)); lu2.add("Version", I32(101)); lu2.add("Name", "UVMap2")
        lu2.add("MappingInformationType", "ByPolygonVertex"); lu2.add("ReferenceInformationType", "IndexToDirect")
        U2 = np.asarray(uv2).reshape(-1, 2).astype(np.float64); q2 = np.round(U2 * 1e6).astype(np.int64)
        _, first2, inv2 = np.unique(q2, axis=0, return_index=True, return_inverse=True)
        lu2.add("UV", np.ascontiguousarray(U2[first2].reshape(-1), np.float64)); lu2.add("UVIndex", inv2.ravel().astype(np.int32))
    L = g.add("Layer", I32(0)); L.add("Version", I32(100))
    for t in ("LayerElementNormal", "LayerElementUV", "LayerElementMaterial") + (("LayerElementColor",) if colors is not None else ()):
        e = L.add("LayerElement"); e.add("Type", t); e.add("TypedIndex", I32(0))
    if uv2 is not None:
        L1 = g.add("Layer", I32(1)); L1.add("Version", I32(100))
        e = L1.add("LayerElement"); e.add("Type", "LayerElementUV"); e.add("TypedIndex", I32(1))

    mesh_model = nid()
    mm = obj("Model", mesh_model, mesh_name, "Model", "Mesh"); mm.add("Version", I32(232))
    _p70(mm, [("DefaultAttributeIndex", "int", "Integer", "", I32(0))] + _lcl_rows(np.eye(4)))
    mm.add("Shading", True); mm.add("Culling", "CullingOff")
    C(geo, mesh_model); C(mesh_model, I64(0))

    # ---- materials and textures
    rel = lambda p: os.path.relpath(p, os.path.dirname(os.path.abspath(path))).replace("\\", "/")
    for name in (material_names or ["Material"]):
        mid = nid()
        m = obj("Material", mid, name, "Material", "")
        m.add("Version", I32(102)); m.add("ShadingModel", "phong"); m.add("MultiLayer", I32(0))
        _p70(m, [("DiffuseColor", "Color", "", "A", 0.8, 0.8, 0.8), ("Opacity", "double", "Number", "", 1.0)])
        C(mid, mesh_model)
        for role, slot in (("diffuse", "DiffuseColor"), ("normal", "NormalMap")):
            tp = textures.get(role)
            if not tp:
                continue
            tid, vid = nid(), nid()
            t = obj("Texture", tid, "%s_%s" % (name, role), "Texture", "")
            t.add("Type", "TextureVideoClip"); t.add("Version", I32(202)); t.add("TextureName", "%s_%s\x00\x01Texture" % (name, role))
            t.add("Media", "%s_%s\x00\x01Video" % (name, role)); t.add("FileName", os.path.abspath(tp)); t.add("RelativeFilename", rel(tp))
            v = obj("Video", vid, "%s_%s" % (name, role), "Video", "Clip")
            v.add("Type", "Clip"); v.add("FileName", os.path.abspath(tp)); v.add("RelativeFilename", rel(tp))
            C(vid, tid); C(tid, mid, slot)

    # ---- skin
    skin = nid()
    s = obj("Deformer", skin, "Skin", "Deformer", "Skin"); s.add("Version", I32(101)); s.add("Link_DeformAcuracy", 50.0)
    C(skin, geo)
    mesh_world = np.eye(4)
    for bi in np.unique(WI[WV > 0]):
        name = body.bones[bi]
        if name not in bone_world:
            continue
        rows, cols = np.nonzero((WI == bi) & (WV > 0))
        if len(rows) == 0:
            continue
        cid = nid()
        c = obj("Deformer", cid, name, "SubDeformer", "Cluster")
        c.add("Version", I32(100)); c.add("UserData", "", "")
        c.add("Indexes", rows.astype(np.int32)); c.add("Weights", WV[rows, cols].astype(np.float64))
        link = body.bind_world.get(name, bone_world[name][1])
        c.add("Transform", _m16(np.linalg.inv(link) @ mesh_world))
        c.add("TransformLink", _m16(link))
        C(cid, skin); C(bone_world[name][0], cid)

    # ---- bind pose
    pid = nid()
    pose = obj("Pose", pid, "BindPose", "Pose", "BindPose"); pose.add("Type", "BindPose"); pose.add("Version", I32(100))
    entries = [(mesh_model, mesh_world)] + [(bone_world[h.name][0], body.bind_world.get(h.name, h.world)) for h in body.nodes]
    pose.add("NbPoseNodes", I32(len(entries)))
    for oid, M in entries:
        pn = pose.add("PoseNode"); pn.add("Node", oid); pn.add("Matrix", _m16(M))

    # ---- definitions
    defs = N("Definitions"); defs.add("Version", I32(100)); defs.add("Count", I32(sum(counts.values()) + 1))
    d = defs.add("ObjectType", "GlobalSettings"); d.add("Count", I32(1))
    for kind, n in counts.items():
        d = defs.add("ObjectType", kind); d.add("Count", I32(n))
    top += [defs, objs, conns]
    write_nodes(path, top)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
