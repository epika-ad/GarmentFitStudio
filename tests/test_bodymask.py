"""Hidden body: skin under a closed garment is hidden, skin outside it or near its edge is kept, the mask PNG matches."""
import os, sys
import numpy as np
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from test_core import body  # noqa: E402,F401  (session fixture)
from garmentfit.core import bodymask, qa  # noqa: E402


def _tube_around(body, z0, z1, pad=0.03):
    """A closed tube (garment) around the torso between heights z0..z1, skinned like the nearest body point."""
    import trimesh
    from scipy.spatial import cKDTree
    torso = np.array([body.bones[i].startswith(("spine", "pelvis")) for i in body.w_idx[:, 0]])
    m = (body.verts[:, 2] > z0) & (body.verts[:, 2] < z1) & torso
    c = body.verts[m][:, :2].mean(0); r = np.percentile(np.linalg.norm(body.verts[m][:, :2] - c, axis=1), 99) + pad
    t = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=96)
    G = np.asarray(t.vertices) + [c[0], c[1], (z0 + z1) / 2]; F = np.asarray(t.faces)
    F = F[np.abs(np.asarray(t.face_normals)[:, 2]) < 0.5]          # open tube: no end caps (clothing has none)
    _, j = cKDTree(body.verts).query(G)
    return G, F, body.w_idx[j], body.w_val[j]


def test_hidden_inside_tube_only(body):
    bix = {n: i for i, n in enumerate(body.bones)}
    z0 = body.rest[bix["pelvis"]][2, 3] + 0.05; z1 = body.rest[bix["spine_05"]][2, 3] - 0.02
    G, F, WI, WV = _tube_around(body, z0, z1)
    hid, info = bodymask.hidden_faces(body, G, F, WI, WV, poses={}, log=lambda *a: None)
    c = body.verts[body.faces[hid]].mean(1)
    assert info["hidden_triangles"] > 500
    assert c[:, 2].min() > z0 and c[:, 2].max() < z1            # nothing hidden below the hem or above the top
    dom = np.array([body.bones[i] for i in body.w_idx[body.faces[hid][:, 0], 0]])
    assert not any(d.startswith(bodymask.NEVER_HIDE) for d in dom)


def test_no_garment_hides_nothing(body):
    G = np.array([[9.0, 9, 9], [9.1, 9, 9], [9, 9.1, 9]]); F = np.array([[0, 1, 2]])
    WI = np.zeros((3, 6), np.int32); WV = np.zeros((3, 6), np.float32); WV[:, 0] = 1
    hid, info = bodymask.hidden_faces(body, G, F, WI, WV, poses={}, log=lambda *a: None)
    assert info["hidden_triangles"] == 0


def test_mask_png_matches_faces(body, tmp_path):
    import cv2
    if body.uv is None:
        pytest.skip("body has no UVs")
    bix = {n: i for i, n in enumerate(body.bones)}
    z0 = body.rest[bix["pelvis"]][2, 3] + 0.05; z1 = body.rest[bix["spine_05"]][2, 3] - 0.02
    G, F, WI, WV = _tube_around(body, z0, z1)
    hid, _ = bodymask.hidden_faces(body, G, F, WI, WV, poses={}, log=lambda *a: None)
    p = bodymask.write_mask_png(str(tmp_path / "m.png"), body, hid, size=1024, dilate_px=0)
    m = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    uvc = body.uv.mean(1); u = np.clip((uvc[:, 0] % 1) * 1024, 0, 1023).astype(int); v = np.clip((1 - uvc[:, 1] % 1) * 1024, 0, 1023).astype(int)
    white = m[v, u] > 127
    assert (white[~hid]).mean() > 0.97 and (~white[hid]).mean() > 0.97       # same convention as the MetaHuman mask we were sent


def test_poke_ignores_hidden_skin(body):
    """A garment point inside hidden skin isn't a poke; the same point is one when the skin is visible."""
    bix = {n: i for i, n in enumerate(body.bones)}
    k = int(np.argmin(np.abs(body.verts[:, 2] - body.rest[bix["spine_03"]][2, 3])))
    BN = qa.mesh_normals(body.verts, body.faces)
    G = (body.verts[k] - BN[k] * 0.01)[None]; WI = body.w_idx[k:k + 1]; WV = body.w_val[k:k + 1]
    vis = np.ones(len(body.verts), bool)
    assert qa.poke(body, G, WI, WV, {}, vis) == 1
    vis[:] = False
    assert qa.poke(body, G, WI, WV, {}, vis) == 0
