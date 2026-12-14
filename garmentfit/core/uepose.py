"""Real Unreal poses for the checks (12 Nov 2026): bone transforms recorded in Play (CharacterFix/work grab_pose.py) turned into
per-bone deformation matrices in GarmentFit's fit space, so cloth and skin can be posed exactly as in the game's idle."""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def _m(t):
    M = np.eye(4); M[:3, :3] = Rot.from_quat(t[3:7]).as_matrix(); M[:3, 3] = t[:3]; return M


def _umeyama(A, B):
    """similarity s, R, t with B ~ s R A + t; R may be a reflection (Unreal is left-handed, fit space is right-handed)"""
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3)
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean(); return s, R, mb - s * R @ ma


def load(path, body):
    """Dm (len(body.bones), 4, 4) for qa.skin: the Play pose relative to the rest pose, in fit space."""
    J = json.load(open(path)); ref_l = J["ref_local"]; play = J["play"]
    ref = {}

    def comp(n):
        if n in ref:
            return ref[n]
        M = _m(ref_l[n]["t"]); p = ref_l[n]["parent"]
        ref[n] = (comp(p) @ M) if p in ref_l and p != n else M
        return ref[n]
    for n in ref_l:
        comp(n)
    names = [n for n in body.bones if n in ref]
    A = np.array([ref[n][:3, 3] for n in names]); B = np.array([body.rest[body.bones.index(n)][:3, 3] for n in names])
    s, R, t = _umeyama(A, B)
    err = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1)
    M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = t; Mi = np.linalg.inv(M)
    Dm = np.tile(np.eye(4), (len(body.bones), 1, 1))
    for i, n in enumerate(body.bones):
        if n in play and n in ref:
            Dm[i] = M @ _m(play[n]) @ np.linalg.inv(ref[n]) @ Mi
    return Dm, dict(joint_fit_error_mm_median=round(1000 * float(np.median(err)), 2), joint_fit_error_mm_max=round(1000 * float(err.max()), 2), scale=float(s))
