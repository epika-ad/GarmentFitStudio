"""Hat fitter tests on synthetic heads and hats (no files needed). Run: .venv\\Scripts\\python -m pytest tests/test_hatfit.py -q"""
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from garmentfit.core import hatfit  # noqa: E402


def make_head(scale=1.0, top=1.80):
    """Ellipsoid skull (15.5 x 19 x 23 cm at scale 1) with a nose on the -Y (front) side, crown at `top`."""
    s = trimesh.creation.icosphere(subdivisions=5)
    V = s.vertices * np.array([0.0775, 0.095, 0.115]) * scale
    V[:, 2] += top - V[:, 2].max()
    c = V.mean(0)
    nose = np.exp(-((V[:, 0] - c[0]) ** 2 + (V[:, 2] - (top - 0.14 * scale)) ** 2) / (0.012 * scale) ** 2) * (V[:, 1] < c[1])
    V[:, 1] -= 0.025 * scale * nose
    return V, s.faces


def make_fez(r=0.09, h=0.11, t=0.004):
    """Hollow felt cap: a truncated cone shell with a top, open at the bottom, rim at z=0, front -Y."""
    outer = trimesh.creation.cylinder(radius=r, height=h, sections=64)
    V = outer.vertices.copy(); V[:, 2] += h / 2
    k = 1 - 0.18 * V[:, 2] / h; V[:, 0] *= k; V[:, 1] *= k * 1.12
    m = trimesh.Trimesh(V, outer.faces, process=False)
    m.update_faces(m.face_normals[:, 2] > -0.9)     # open the bottom
    m.remove_unreferenced_vertices()
    return m.vertices, m.faces


def test_head_frame_finds_front_and_hat_line():
    V, F = make_head()
    fr = hatfit.head_frame(V, F=F)
    assert fr["front"][1] < -0.9                         # the nose side
    assert 0.06 < fr["a"] < 0.09 and 0.07 < fr["b"] < 0.11
    assert 1.80 - 0.13 < fr["center"][2] < 1.80 - 0.07   # hat line below the crown, above the eyes


def test_seat_uniform_no_squash_and_clear():
    V, F = make_head()
    HV, HF = make_fez(r=0.06)                            # too small on purpose: must grow, not stretch
    out, info = hatfit.seat(HV, V, dst_F=F)
    d_in = np.linalg.norm(HV[1] - HV[0]); d_out = np.linalg.norm(out[1] - out[0])
    d_in2 = np.linalg.norm(HV[5] - HV[3]); d_out2 = np.linalg.norm(out[5] - out[3])
    assert abs(d_out / d_in - d_out2 / d_in2) < 1e-6      # same ratio everywhere: uniform scale
    assert info["scale"] > 1.0
    P = hatfit.surface_points(V, F, zmin=V[:, 2].max() - 0.3)
    out2, lift, bad = hatfit.settle(out, HF, P, info["dst"])
    assert bad <= max(2, 0.002 * len(P))
    g50, _ = hatfit.rim_gap(out2, HF, P, info["dst"])
    assert g50 < 0.02                                      # seated on the head, not floating
    assert out2[:, 2].min() > 1.80 - 0.16                  # never down on the neck


def test_transfer_keeps_relative_place_on_bigger_head():
    V1, F1 = make_head(1.0); V2, F2 = make_head(1.12, top=1.75)
    HV, HF = make_fez()
    src_fr = hatfit.head_frame(V1, F=F1)
    placed, inf0 = hatfit.seat(HV, V1, dst_F=F1)
    out, info = hatfit.transfer(placed, V1, V2, src_F=F1, dst_F=F2)
    assert 1.08 < info["scale"] < 1.16
    # the rim keeps its height relative to the crown, scaled with the head
    rel1 = (1.80 - placed[:, 2].min()) / 1.0; rel2 = (1.75 - out[:, 2].min()) / 1.12
    assert abs(rel1 - rel2) < 0.01


def test_head_weights_all_on_head():
    wi, wv = hatfit.head_weights(10, ["root", "pelvis", "head"])
    assert (wi[:, 0] == 2).all() and np.allclose(wv[:, 0], 1) and np.allclose(wv[:, 1:], 0)
