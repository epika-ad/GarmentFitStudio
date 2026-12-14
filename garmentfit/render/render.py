"""Offscreen check renders with moderngl (OpenGL 3.3): the textured garment on the skin-coloured body.

Views are orthographic and framed on the given meshes. Fit space: Z up, the character faces -Y.
"""
from __future__ import annotations

import numpy as np

VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec3 v_nrm; out vec2 v_uv; out vec3 v_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); v_nrm = in_nrm; v_uv = in_uv; v_pos = in_pos; }
"""
FS = """
#version 330
uniform sampler2D tex; uniform int use_tex; uniform vec3 base; uniform vec3 eye_dir; uniform vec3 tint;
in vec3 v_nrm; in vec2 v_uv; in vec3 v_pos;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_nrm);
    if (dot(n, eye_dir) > 0.0) n = -n;               // two-sided: light the side facing the camera
    vec3 l1 = normalize(vec3(-0.4, -0.8, 0.6)); vec3 l2 = normalize(vec3(0.7, 0.4, 0.3));
    float d = 0.30 + 0.62 * max(dot(n, l1), 0.0) + 0.25 * max(dot(n, l2), 0.0);
    vec3 c = base;
    if (use_tex == 1) c = texture(tex, v_uv).rgb;
    f_color = vec4(c * d * tint, 1.0);
}
"""

VIEWS = {  # camera direction (from target toward camera) in fit space
    "front": (0.0, -1.0, 0.0), "back": (0.0, 1.0, 0.0), "side": (1.0, 0.0, 0.0), "threequarter": (0.7071, -0.7071, 0.0),
    "front_left": (-0.5, -0.866, 0.15), "front_right": (0.5, -0.866, 0.15),
}


def _look(eye_dir, center, half_w, half_h, depth):
    f = -np.asarray(eye_dir, float); f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0])
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    V = np.eye(4); V[0, :3] = r; V[1, :3] = u; V[2, :3] = -f
    V[:3, 3] = -V[:3, :3] @ center
    P = np.eye(4); P[0, 0] = 1 / half_w; P[1, 1] = 1 / half_h; P[2, 2] = -1 / depth
    return P @ V


class Renderer:
    def __init__(self, size=(700, 1000)):
        import moderngl
        self.ctx = moderngl.create_standalone_context()
        self.size = size
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.fbo = self.ctx.simple_framebuffer(size, components=4, samples=0)
        self.items = []

    def clear_items(self):
        for it in self.items:
            it["vao"].release(); it["vbo"].release()
            if it.get("tex"):
                it["tex"].release()
        self.items = []

    def add(self, V, F, uv=None, normals=None, image=None, color=(0.74, 0.56, 0.45), tint=(1, 1, 1)):
        """V (n,3), F (m,3), uv per corner (m,3,2), image RGB uint8 (h,w,3) or None."""
        V = np.asarray(V, np.float32); F = np.asarray(F, np.int64)
        if normals is None:
            fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            normals = np.zeros_like(V)
            for k in range(3):
                np.add.at(normals, F[:, k], fn)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        P = V[F].reshape(-1, 3); Nn = np.asarray(normals, np.float32)[F].reshape(-1, 3)
        U = (np.asarray(uv, np.float32).reshape(-1, 2) if uv is not None else np.zeros((len(P), 2), np.float32))
        data = np.hstack([P, Nn, U]).astype("f4")
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f", "in_pos", "in_nrm", "in_uv")])
        tex = None
        if image is not None:
            img = np.ascontiguousarray(image[::-1, :, :3])
            tex = self.ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes())
            tex.build_mipmaps()
        self.items.append(dict(vao=vao, vbo=vbo, tex=tex, color=color, tint=tint, bounds=(V.min(0), V.max(0))))

    def shot(self, view: str, center=None, half_h=None, aspect=None):
        import moderngl
        if center is None or half_h is None:
            lo = np.min([it["bounds"][0] for it in self.items], 0); hi = np.max([it["bounds"][1] for it in self.items], 0)
            center = (lo + hi) / 2 if center is None else np.asarray(center)
            half_h = (hi[2] - lo[2]) / 2 * 1.05 if half_h is None else half_h
        w, h = self.size
        eye = np.array(VIEWS[view] if isinstance(view, str) else view, float)
        mvp = _look(eye, np.asarray(center, float), half_h * w / h, half_h, 10.0)
        self.fbo.use(); self.ctx.enable(moderngl.DEPTH_TEST)
        self.fbo.clear(0.16, 0.17, 0.19, 1.0, depth=1.0)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes())
        self.prog["eye_dir"].value = tuple((-eye / np.linalg.norm(eye)).tolist())
        for it in self.items:
            self.prog["use_tex"].value = 1 if it["tex"] is not None else 0
            self.prog["base"].value = tuple(it["color"]); self.prog["tint"].value = tuple(it["tint"])
            if it["tex"] is not None:
                it["tex"].use(0); self.prog["tex"].value = 0
            it["vao"].render()
        raw = self.fbo.read(components=3)
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3)[::-1].copy()


def sheet(images, cols=None, label=None):
    """Tile images (same height) side by side."""
    import cv2
    h = min(im.shape[0] for im in images)
    ims = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in images]
    out = np.hstack(ims)
    if label:
        cv2.putText(out, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
    return out
