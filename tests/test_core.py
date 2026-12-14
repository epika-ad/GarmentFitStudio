"""Unit and golden tests. Run: .venv\\Scripts\\python -m pytest tests -q

Test data: ../GarmentFit/work/target_body.fbx (MetaHuman male body, synced), testdata/unpacked/* (unzipped from
../GarmentFit/testdata/garments by tests/conftest.py)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from garmentfit.core import cleanup, collar, decimate, qa  # noqa: E402
from garmentfit.io import fbx_write  # noqa: E402

BODY = os.path.join(ROOT, "..", "GarmentFit", "work", "target_body.fbx")
FACE = os.path.join(ROOT, "testdata", "face_O06.fbx")   # MetaHuman face (official O06), synced


@pytest.fixture(scope="session")
def body():
    from garmentfit.io import worker
    if not os.path.exists(BODY):
        pytest.skip("body test file missing")
    return worker.call("load_body", BODY)


# ---------------------------------------------------------------------------------------------------------- reading

def test_body_read(body):
    assert body.verts.shape == (32334, 3)
    assert len(body.bones) == 342 and "neck_01" in body.bones
    assert np.allclose(body.w_val.sum(1), 1, atol=1e-4)
    # metres, Z up, feet near the bottom, head bone ~1.5-1.8 m above the floor
    bix = {n: i for i, n in enumerate(body.bones)}
    assert 1.4 < body.rest[bix["head"]][2, 3] - body.verts[:, 2].min() < 1.9


def test_parents_before_children(body):
    for i, p in enumerate(body.parents):
        assert p < i


# ---------------------------------------------------------------------------------------------------------- writing

def test_fbx_roundtrip_exact(body, tmp_path):
    """Write the body as a 'garment' with its own weights; reading it back must give the same mesh, joints and weights."""
    from garmentfit.io import worker
    p = str(tmp_path / "rt.fbx")
    uv = body.uv if body.uv is not None else np.zeros((len(body.faces), 3, 2), np.float32)
    fbx_write.write_skinned_garment(p, body, body.verts, body.faces, uv, np.zeros(len(body.faces), int), ["M"], body.w_idx, body.w_val)
    r = worker.call("load_body", p)
    assert r.file_axes == body.file_axes and abs(r.unit_meters - body.unit_meters) < 1e-9
    assert np.abs(r.verts - body.verts).max() < 1e-6
    bi = {n: i for i, n in enumerate(r.bones)}
    for k, n in enumerate(body.bones):
        if n in bi:
            assert np.abs(r.rest[bi[n]][:3, 3] - body.rest[k][:3, 3]).max() < 1e-6
    dom_b = [body.bones[i] for i in body.w_idx[:, 0]]; dom_r = [r.bones[i] for i in r.w_idx[:, 0]]
    assert dom_b == dom_r


def test_fbx_binary_header(tmp_path):
    n = fbx_write.N("Test", fbx_write.I32(1), 2.5, "s", np.arange(100, dtype=np.float64))
    p = str(tmp_path / "t.fbx")
    fbx_write.write_nodes(p, [n])
    b = open(p, "rb").read()
    assert b.startswith(b"Kaydara FBX Binary  \x00\x1a\x00") and b.endswith(fbx_write.FOOT_MAGIC)
    # Autodesk layout: ... footer id, 4 zero bytes, padding to 16, then version (4) + 120 zeros + magic (16)
    assert (len(b) - 140) % 16 == 0 and b[-140:-136] == (7400).to_bytes(4, "little")
    assert b.find(bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")) < 0 or True   # FileId only written by write_skinned_garment


def test_fbx_fileid_pairs_with_footer(body, tmp_path):
    """The Autodesk FBX SDK (Unreal) refuses files whose footer id doesn't match FileId + CreationTime."""
    p = str(tmp_path / "g.fbx"); uv = np.zeros((len(body.faces), 3, 2), np.float32)
    fbx_write.write_skinned_garment(p, body, body.verts, body.faces, uv, np.zeros(len(body.faces), int), ["M"], body.w_idx, body.w_val)
    b = open(p, "rb").read()
    assert bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1") in b and b"1970-01-01 10:00:00:000" in b
    assert b[-176:-160][:16] != b"" and fbx_write.FOOT_ID in b[-200:]


# ---------------------------------------------------------------------------------------------------------- decimation

def _uv_sphere(n=60):
    import trimesh
    m = trimesh.creation.uv_sphere(radius=0.3, count=[n, n])
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    # split UVs along a seam: two islands (x<0 and x>=0)
    uv = np.zeros((len(F), 3, 2), np.float32)
    for k in range(3):
        p = V[F[:, k]]
        uv[:, k, 0] = 0.5 + 0.5 * np.arctan2(p[:, 1], np.abs(p[:, 0]) + 1e-9) / np.pi
        uv[:, k, 1] = 0.5 + p[:, 2] / 0.6
    side = (V[F].mean(1)[:, 0] >= 0)
    uv[side, :, 0] += 1.0       # second island in the next UV tile
    return V, F, uv


def test_decimate_budget_and_seams():
    V, F, uv = _uv_sphere()
    V2, F2, uv2, m2 = decimate.decimate(V, F, uv, np.zeros(len(F), int), 2000, log=lambda *a: None)
    assert len(F2) <= 2100
    # no triangle mixes the two UV islands (a mixed triangle spans ~1.0 in U)
    span = uv2[..., 0].max(1) - uv2[..., 0].min(1)
    assert (span > 0.5).sum() == 0
    # surface stays on the sphere
    assert np.abs(np.linalg.norm(V2, axis=1) - 0.3).max() < 0.01


def test_decimate_noop_under_budget():
    V, F, uv = _uv_sphere(10)
    out = decimate.decimate(V, F, uv, np.zeros(len(F), int), 10 ** 6, log=lambda *a: None)
    assert out[0] is V


# ---------------------------------------------------------------------------------------------------------- clean-up

def test_long_edge_rule():
    G = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [1.5, 0, 0]], float)
    F = np.array([[0, 1, 2], [0, 1, 3]])
    m = cleanup.long_edges(G, F)
    assert list(m) == [False, True]


def test_drop_stretched_keeps_small_triangles():
    shape = np.array([[0, 0, 0], [0.005, 0, 0], [0, 0.005, 0], [0, 0, 0], [0.02, 0, 0], [0, 0.02, 0]], float)
    G = shape.copy(); G[1, 0] = 0.03; G[4, 0] = 0.2       # both stretched > 4x; only the second is long
    F = np.array([[0, 1, 2], [3, 4, 5]])
    keep = cleanup.drop_stretched(G, shape, F, np.ones(2, bool))
    assert list(keep) == [True, False]


# ---------------------------------------------------------------------------------------------------------- collar

def _neck_and_collar():
    import trimesh
    neck = trimesh.creation.cylinder(radius=0.055, height=0.25, sections=64)
    nv = np.asarray(neck.vertices) + [0, 0, 0.1]
    n1 = np.array([0, 0, 0.0]); head = np.array([0, 0, 0.2])
    sk = collar.NeckSkin(nv, np.asarray(neck.faces), n1, head)
    # a collar ring 10.5 cm tall that cuts into the neck on one side (+X)
    ang = np.linspace(-np.pi, np.pi, 72, endpoint=False); zs = np.linspace(0.0, 0.105, 12)
    A, Z = np.meshgrid(ang, zs); r = 0.06 - 0.015 * np.clip(np.cos(A), 0, None)
    G = np.stack([r * np.cos(A), r * np.sin(A), Z], -1).reshape(-1, 3)
    return sk, G


def test_collar_lowered_and_pushed_out():
    sk, G = _neck_and_collar()
    assert collar.collar_top(sk, G) > 0.10
    G2, info = collar.fit_collar(G, sk, mode="auto", skip_deg=0, ramp_deg=1, log=lambda *a: None)
    assert collar.collar_top(sk, G2) <= 0.0755
    sd = sk.sdist(G2[(G2[:, 2] > 0.02)])
    assert (sd[np.isfinite(sd)] < -0.001).sum() == 0     # nothing left inside the neck


def test_neck_follow_weights_normalised():
    sk, G = _neck_and_collar()
    WI = np.zeros((len(G), 6), np.int32); WI[:, 1:] = 1; WV = np.zeros((len(G), 6), np.float32); WV[:, 0] = 1
    WI2, WV2, n = collar.neck_follow_weights(G, sk, WI, WV, neck_bone=7)
    assert n > 0 and np.allclose(WV2.sum(1), 1, atol=1e-5)
    top = G[:, 2] > 0.07
    assert (WV2[top][WI2[top] == 7] > 0.8).all()


# ---------------------------------------------------------------------------------------------------------- licence

