"""Interactive 3D viewer (QOpenGLWidget + moderngl): body, face and clothes as layers, test poses with skinning, and a clearance
heat map (cloth through or too close to the skin). Fit space: metres, Z up, the character faces -Y."""
from __future__ import annotations

import math
import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtOpenGLWidgets import QOpenGLWidget

ROLE_COLORS = {"body": (0.80, 0.62, 0.52), "face": (0.80, 0.62, 0.52), "cloth": (0.56, 0.57, 0.60), "hat": (0.55, 0.20, 0.18),
               "shoes": (0.22, 0.20, 0.20), "hair": (0.20, 0.16, 0.12), "other": (0.60, 0.60, 0.62)}
PALETTE = [(0.42, 0.47, 0.58), (0.70, 0.66, 0.58), (0.30, 0.30, 0.34), (0.62, 0.40, 0.33), (0.45, 0.55, 0.43), (0.78, 0.76, 0.72),
           (0.28, 0.32, 0.45), (0.58, 0.50, 0.66), (0.66, 0.56, 0.36), (0.36, 0.52, 0.56)]

VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv; in vec3 in_col; in float in_heat;
out vec3 v_nrm; out vec2 v_uv; out vec3 v_col; out float v_heat; out vec3 v_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); v_nrm = in_nrm; v_uv = in_uv; v_col = in_col; v_heat = in_heat; v_pos = in_pos; }
"""
FS = """
#version 330
uniform sampler2D tex; uniform int mode; uniform vec3 eye; uniform float alpha; uniform vec3 tint; uniform int flat_col;
in vec3 v_nrm; in vec2 v_uv; in vec3 v_col; in float v_heat; in vec3 v_pos;
out vec4 f_color;
vec3 heat(float d) {            // d in mm: inside = red, touching = orange, close = yellow-green, comfortable = green, loose = blue
    if (d < 0.0) return mix(vec3(1.0, 0.25, 0.25), vec3(0.75, 0.0, 0.1), clamp(-d / 10.0, 0.0, 1.0));
    if (d < 3.0) return mix(vec3(1.0, 0.55, 0.1), vec3(1.0, 0.85, 0.2), d / 3.0);
    if (d < 12.0) return mix(vec3(1.0, 0.85, 0.2), vec3(0.3, 0.85, 0.4), (d - 3.0) / 9.0);
    if (d < 40.0) return mix(vec3(0.3, 0.85, 0.4), vec3(0.25, 0.55, 1.0), (d - 12.0) / 28.0);
    return vec3(0.25, 0.55, 1.0);
}
void main() {
    vec3 n = normalize(v_nrm);
    vec3 V = normalize(eye - v_pos);
    if (dot(n, V) < 0.0) n = -n;                       // two-sided
    vec3 L1 = normalize(vec3(-0.45, -0.75, 0.55)); vec3 L2 = normalize(vec3(0.8, 0.35, 0.35)); vec3 L3 = normalize(vec3(0.0, 0.9, 0.5));
    float hemi = 0.5 + 0.5 * n.z;
    float dif = 0.78 * max(dot(n, L1), 0.0) + 0.30 * max(dot(n, L2), 0.0) + 0.22 * max(dot(n, L3), 0.0);
    float spec = pow(max(dot(n, normalize(L1 + V)), 0.0), 40.0) * 0.12;
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.18;
    vec3 c = v_col;
    if (mode == 1) c = texture(tex, v_uv).rgb;
    if (mode == 2) c = heat(v_heat * 1000.0);
    c *= tint;
    vec3 amb = mix(vec3(0.18, 0.17, 0.16), vec3(0.30, 0.32, 0.36), hemi);
    vec3 col = c * (amb + dif) + spec + rim * vec3(0.55, 0.65, 0.85);
    if (flat_col == 1) col = c;
    f_color = vec4(pow(col, vec3(0.95)), alpha);
}
"""
BG_VS = """
#version 330
in vec2 in_pos; out vec2 v;
void main() { v = in_pos; gl_Position = vec4(in_pos, 0.9999, 1.0); }
"""
BG_FS = """
#version 330
in vec2 v; out vec4 f_color; uniform vec3 top; uniform vec3 bottom;
void main() { float t = 0.5 + 0.5 * v.y; f_color = vec4(mix(bottom, top, t) * (1.0 - 0.18 * length(v * vec2(0.7, 0.9))), 1.0); }
"""
LINE_VS = """
#version 330
uniform mat4 mvp; in vec3 in_pos; in vec4 in_col; out vec4 c;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); c = in_col; }
"""
LINE_FS = """
#version 330
in vec4 c; out vec4 f_color;
void main() { f_color = c; }
"""


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(F[:, k], weights=fn[:, a], minlength=len(V))
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy) / 2)
    M = np.zeros((4, 4)); M[0, 0] = f / aspect; M[1, 1] = f; M[2, 2] = (far + near) / (near - far); M[2, 3] = 2 * far * near / (near - far); M[3, 2] = -1
    return M


def look_at(eye, target, up=(0, 0, 1.0)):
    f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r) + 1e-12; u = np.cross(r, f)
    M = np.eye(4); M[0, :3] = r; M[1, :3] = u; M[2, :3] = -f; M[:3, 3] = -M[:3, :3] @ eye
    return M


class Layer:
    """One mesh in the viewer."""

    def __init__(self, name, role, V, F, uv=None, mat=None, material_names=None, image=None, bones=None, w_idx=None, w_val=None, path=""):
        self.name, self.role, self.path = name, role, path
        self.V0 = np.asarray(V, np.float32); self.F = np.asarray(F, np.int64)
        self.uv = uv; self.mat = mat; self.material_names = material_names or []
        self.image = image; self.bones = bones; self.w_idx = w_idx; self.w_val = w_val
        self.visible = True; self.opacity = 1.0; self.color = ROLE_COLORS.get(role, ROLE_COLORS["other"])
        self.V = self.V0; self.heat = None; self.WI = None; self.WV = None
        self.gpu = None; self.dirty = True

    @property
    def is_cloth(self):
        return self.role in ("cloth", "hat", "shoes")

    def stats(self):
        return "%s verts, %s triangles%s" % (format(len(self.V0), ","), format(len(self.F), ","), ", %d bones" % len(self.bones) if self.bones else "")


def guess_role(low):
    low = low.lower().replace("noshoes", "").replace("no_shoes", "")
    if "face" in low and "outfit" not in low:
        return "face"
    if any(k in low for k in ("hat", "qeleshe", "fez", "_cap", "plis")):
        return "hat"
    if "shoe" in low or "boot" in low:
        return "shoes"
    if "hair" in low:
        return "hair"
    if ("body" in low or "skm_" in low) and not any(k in low for k in ("outfit", "cassock", "suit", "dress")):
        return "body"
    return "cloth"


SLOT_COLORS = (("cornea", None), ("eyelash", (0.08, 0.06, 0.05)), ("lash", (0.08, 0.06, 0.05)), ("brow", (0.12, 0.09, 0.07)), ("eye", (0.88, 0.87, 0.84)),
               ("teeth", (0.86, 0.84, 0.78)), ("tongue", (0.62, 0.30, 0.30)), ("invisible", None), ("occlusion", None), ("tearline", None),
               ("scalp", None), ("nail", (0.82, 0.66, 0.60)))


def slot_colors(names, base):
    """Per-slot colours of a MetaHuman face/body (eyes white, lashes dark); None = hide that slot."""
    out = []
    for n in names:
        low = n.lower(); c = base
        for k, v in SLOT_COLORS:
            if k in low:
                c = v; break
        out.append(c)
    return out


def load_layer(path, role=None, texture=None):
    """Read a file into a Layer (runs in a worker thread; the reader itself runs in a child process)."""
    from garmentfit.io import worker
    from garmentfit.io.fbx_read import InputError, find_textures
    from garmentfit.ops.checks import load_texture
    name = os.path.splitext(os.path.basename(path))[0]
    low = name.lower()
    role = role or guess_role(low)
    b = None
    if path.lower().endswith(".fbx"):
        try:
            b = worker.call("load_body", path)
        except InputError:
            b = None
    if b is not None:
        L = Layer(name, role, b.verts, b.faces, b.uv, b.mat, b.material_names, None, list(b.bones), b.w_idx, b.w_val, path)
        L.rest = b.rest; L.parents = b.parents
        if b.nodes:                                   # the whole hierarchy: trimmed meshes (hidden bodies) lack the bones of removed skin
            T = np.asarray(b.to_fit)
            L.skel = ([n.name for n in b.nodes], np.array([n.parent for n in b.nodes]), np.array([(T @ n.world)[:3, 3] for n in b.nodes]))
        tex = texture
        if not tex and role not in ("body", "face"):
            d = os.path.dirname(path); cand = os.path.join(d, "textures", name + "_D.png")
            tex = cand if os.path.isfile(cand) else None
            if not tex:
                import glob
                g = sorted(glob.glob(os.path.join(d, "textures", "*_D.png")))
                tex = g[0] if len(g) == 1 else None
    else:
        g = worker.call("load_garment", path)
        L = Layer(name, role, g.verts, g.faces, g.uv, g.mat, g.material_names, None, None, None, None, path)
        from garmentfit.ops.checks import matching_texture
        tex = texture or matching_texture(path, g.textures)
    if tex and role not in ("body", "face"):
        L.image = load_texture(tex, 2048); L.texture_path = tex
    return L


class Loader(QtCore.QObject, QtCore.QRunnable):
    done = QtCore.Signal(object, object)

    def __init__(self, path, role=None, texture=None, token=None):
        QtCore.QObject.__init__(self); QtCore.QRunnable.__init__(self)
        self.path, self.role, self.texture, self.token = path, role, texture, token
        self.setAutoDelete(False)

    def run(self):
        try:
            L = load_layer(self.path, self.role, self.texture)
            self.done.emit(L, self.token)
        except Exception as e:  # noqa: BLE001
            self.done.emit(e, (self.token, self.path))


class GLView(QOpenGLWidget):
    """The 3D view. Left drag: orbit. Middle or Shift+left: pan. Right drag / wheel: zoom. F: frame. 1/3/7: front/side/top."""
    status = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QtGui.QSurfaceFormat(); fmt.setVersion(3, 3); fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile); fmt.setDepthBufferSize(24); fmt.setSamples(4)
        self.setFormat(fmt)
        self.setFocusPolicy(QtCore.Qt.StrongFocus); self.setMinimumSize(320, 320)
        self.layers = []
        self.ctx = None
        self.yaw, self.pitch, self.dist = 0.0, 8.0, 3.2
        self.target = np.array([0.0, 0.0, 0.95])
        self.shading = "textured"      # textured | clay | materials | heat
        self.wire = False; self.grid = True
        self._last = None; self._spin = QtCore.QTimer(self); self._spin.timeout.connect(self._turn)
        self.bg_top = (0.20, 0.22, 0.26); self.bg_bottom = (0.07, 0.08, 0.09)

    # ------------------------------------------------------------------ GL
    def initializeGL(self):
        import moderngl
        self.ctx = moderngl.create_context(require=330)
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.bg = self.ctx.program(vertex_shader=BG_VS, fragment_shader=BG_FS)
        q = np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4")
        self.bg_vbo = self.ctx.buffer(q.tobytes()); self.bg_vao = self.ctx.vertex_array(self.bg, [(self.bg_vbo, "2f", "in_pos")])
        self.lprog = self.ctx.program(vertex_shader=LINE_VS, fragment_shader=LINE_FS)
        lines = []
        for i in range(-10, 11):
            a = 0.10 if i else 0.25; c = (0.6, 0.65, 0.7, a)
            lines += [(i * 0.2, -2, 0, *c), (i * 0.2, 2, 0, *c), (-2, i * 0.2, 0, *c), (2, i * 0.2, 0, *c)]
        self.grid_n = len(lines)
        self.grid_vbo = self.ctx.buffer(np.array(lines, "f4").tobytes())
        self.grid_vao = self.ctx.vertex_array(self.lprog, [(self.grid_vbo, "3f 4f", "in_pos", "in_col")])
        self.white = self.ctx.texture((1, 1), 3, bytes([255, 255, 255]))

    def _upload(self, L):
        import moderngl  # noqa: F401
        if L.gpu:
            for k in ("vao", "vbo", "vao_w"):
                if L.gpu.get(k):
                    L.gpu[k].release()
        V = L.V.astype(np.float32); F = L.F
        N = vertex_normals(V, F).astype(np.float32)
        P = V[F].reshape(-1, 3); Nn = N[F].reshape(-1, 3)
        U = (np.asarray(L.uv, np.float32).reshape(-1, 2) if L.uv is not None and len(L.uv) == len(F) else np.zeros((len(P), 2), np.float32))
        keep = None
        if self.shading == "materials" or (L.image is None and L.mat is not None and len(L.material_names) > 1 and L.is_cloth):
            m = np.asarray(L.mat if L.mat is not None else np.zeros(len(F), int))
            col = np.array(PALETTE, np.float32)[m % len(PALETTE)]
            C = np.repeat(col, 3, axis=0)
        elif L.role in ("body", "face") and L.mat is not None and len(L.material_names) > 1 and self._names_trusted(L):
            sc = slot_colors(L.material_names, L.color); m = np.asarray(L.mat)
            hide = np.array([c is None for c in sc]); keep = ~hide[m]
            col = np.array([c if c is not None else L.color for c in sc], np.float32)[m]
            C = np.repeat(col, 3, axis=0)
        else:
            C = np.tile(np.array(L.color, np.float32), (len(P), 1))
        H = (L.heat[F].reshape(-1) if L.heat is not None and len(L.heat) == len(V) else np.full(len(P), 1.0)).astype(np.float32)
        data = np.hstack([P, Nn, U, C, H[:, None]]).astype("f4")
        if keep is not None and not keep.all():
            data = data.reshape(len(F), 3, -1)[keep].reshape(-1, data.shape[1])
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f 3f 1f", "in_pos", "in_nrm", "in_uv", "in_col", "in_heat")])
        tex = (L.gpu or {}).get("tex")
        if tex is None and L.image is not None:
            img = np.ascontiguousarray(L.image[::-1, :, :3])
            tex = self.ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes()); tex.build_mipmaps(); tex.anisotropy = 8.0
        L.gpu = dict(vao=vao, vbo=vbo, tex=tex); L.dirty = False

    @staticmethod
    def _names_trusted(L):
        """Unreal exports some face LODs with slot names out of step with their sections (the skin labelled Teeth): use the names only
        when the biggest triangle group is named as skin."""
        cnt = np.bincount(np.asarray(L.mat), minlength=len(L.material_names))
        big = L.material_names[int(cnt.argmax())].lower() if len(L.material_names) > int(cnt.argmax()) else ""
        return any(k in big for k in ("skin", "body", "head", "face_skin")) and not any(k in big for k in ("teeth", "eye", "lash"))

    def release_layer(self, L):
        if L.gpu and self.ctx:
            self.makeCurrent()
            for k in ("vao", "vbo", "tex"):
                if L.gpu.get(k):
                    L.gpu[k].release()
            self.doneCurrent()
        L.gpu = None

    def camera(self):
        w, h = max(1, self.width()), max(1, self.height())
        cy, sy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        cp, sp = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        eye = self.target + self.dist * np.array([sy * cp, -cy * cp, sp])
        P = perspective(30.0, w / h, max(0.01, self.dist * 0.02), self.dist * 20 + 10)
        return P @ look_at(eye, self.target), eye

    def paintGL(self):
        import moderngl
        if self.ctx is None:
            return
        fbo = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        fbo.use()
        r = self.devicePixelRatioF(); self.ctx.viewport = (0, 0, int(self.width() * r), int(self.height() * r))
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self.ctx.wireframe = False
        self.ctx.clear(0, 0, 0, 1, depth=1.0)
        self.bg["top"].value = self.bg_top; self.bg["bottom"].value = self.bg_bottom
        self.bg_vao.render(moderngl.TRIANGLE_STRIP)
        mvp, eye = self.camera()
        self.ctx.enable(moderngl.DEPTH_TEST)
        if self.grid:
            self.ctx.enable(moderngl.BLEND); self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            self.lprog["mvp"].write(mvp.T.astype("f4").tobytes()); self.grid_vao.render(moderngl.LINES)
            self.ctx.disable(moderngl.BLEND)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes()); self.prog["eye"].value = tuple(eye.tolist())
        vis = [L for L in self.layers if L.visible]
        for L in vis:
            if L.dirty or L.gpu is None:
                self._upload(L)
        opaque = [L for L in vis if L.opacity >= 0.999]; trans = [L for L in vis if L.opacity < 0.999]
        for L in opaque + trans:
            if L in trans:
                self.ctx.enable(moderngl.BLEND); self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA; self.ctx.depth_mask = False
            mode = 0
            if self.shading == "heat" and L.heat is not None:
                mode = 2
            elif self.shading == "textured" and L.gpu.get("tex") is not None:
                mode = 1
            elif self.shading == "clay":
                mode = 0
            (L.gpu.get("tex") or self.white).use(0); self.prog["tex"].value = 0
            self.prog["mode"].value = mode; self.prog["alpha"].value = float(L.opacity); self.prog["flat_col"].value = 0
            self.prog["tint"].value = (1.0, 1.0, 1.0) if self.shading != "clay" or L.role in ("body", "face") else (1.25, 1.25, 1.25)
            L.gpu["vao"].render()
            if self.wire:
                self.ctx.wireframe = True; self.prog["flat_col"].value = 1; self.prog["tint"].value = (0.15, 0.15, 0.18); self.prog["alpha"].value = 1.0
                self.ctx.polygon_offset = (-1.0, -1.0); L.gpu["vao"].render(); self.ctx.polygon_offset = (0.0, 0.0); self.ctx.wireframe = False
            if L in trans:
                self.ctx.disable(moderngl.BLEND); self.ctx.depth_mask = True

    # ------------------------------------------------------------------ camera
    def frame(self, layers=None):
        vs = [L.V for L in (layers or self.layers) if L.visible and len(L.V)]
        if not vs:
            return
        lo = np.min([v.min(0) for v in vs], 0); hi = np.max([v.max(0) for v in vs], 0)
        self.target = (lo + hi) / 2; ext = float(np.max(hi - lo))
        self.dist = max(0.3, ext / (2 * math.tan(math.radians(15))) * 1.15); self.update()

    def view(self, name):
        self.yaw, self.pitch = {"front": (0, 5), "back": (180, 5), "left": (90, 5), "right": (-90, 5), "side": (90, 5), "threequarter": (35, 12),
                                "top": (0, 85)}[name]
        self.update()

    def zoom_to(self, z, half):
        self.target = np.array([self.target[0], self.target[1], z]); self.dist = half / math.tan(math.radians(15)); self.update()

    def spin(self, on):
        self._spin.start(16) if on else self._spin.stop()

    def _turn(self):
        self.yaw = (self.yaw + 0.6) % 360; self.update()

    def mousePressEvent(self, e):
        self._last = e.position(); self._btn = e.buttons(); self._mods = e.modifiers()

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d = e.position() - self._last; self._last = e.position()
        b = e.buttons()
        if (b & QtCore.Qt.MiddleButton) or ((b & QtCore.Qt.LeftButton) and (e.modifiers() & QtCore.Qt.ShiftModifier)):
            cy, sy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
            right = np.array([cy, sy, 0.0]); k = self.dist * 0.0018
            self.target = self.target - right * d.x() * k + np.array([0, 0, 1.0]) * d.y() * k
        elif b & QtCore.Qt.LeftButton:
            self.yaw = (self.yaw - d.x() * 0.4) % 360; self.pitch = float(np.clip(self.pitch + d.y() * 0.3, -85, 85))
        elif b & QtCore.Qt.RightButton:
            self.dist = float(np.clip(self.dist * (1 + d.y() * 0.006), 0.05, 50))
        self.update()

    def mouseReleaseEvent(self, e):
        self._last = None

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * (0.88 if e.angleDelta().y() > 0 else 1.14), 0.05, 50)); self.update()

    def keyPressEvent(self, e):
        k = e.key()
        if k == QtCore.Qt.Key_F:
            self.frame()
        elif k == QtCore.Qt.Key_1:
            self.view("front")
        elif k == QtCore.Qt.Key_3:
            self.view("side")
        elif k == QtCore.Qt.Key_7:
            self.view("top")
        elif k == QtCore.Qt.Key_B:
            self.view("back")
        else:
            super().keyPressEvent(e)


class ViewerPanel(QtWidgets.QWidget):
    """The viewer with its side panel: layers, shading, poses, clearance, camera, screenshot."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QtCore.QThreadPool(); self.pool.setMaxThreadCount(3); self._loaders = []
        self.gl = GLView(self)
        side = QtWidgets.QFrame(); side.setObjectName("SidePanel"); side.setFixedWidth(300)
        S = QtWidgets.QVBoxLayout(side); S.setContentsMargins(12, 12, 12, 12); S.setSpacing(8)

        def head(t):
            l = QtWidgets.QLabel(t.upper()); l.setObjectName("SectionLabel"); S.addWidget(l)
        head("Layers")
        self.list = QtWidgets.QListWidget(); self.list.setMinimumHeight(130); self.list.itemChanged.connect(self._toggled)
        self.list.currentRowChanged.connect(self._select); S.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("Add files…"); b_add.clicked.connect(self.add_dialog)
        b_rm = QtWidgets.QPushButton("Remove"); b_rm.clicked.connect(self.remove_selected)
        b_clr = QtWidgets.QPushButton("Clear"); b_clr.clicked.connect(self.clear)
        for b in (b_add, b_rm, b_clr):
            row.addWidget(b)
        S.addLayout(row)
        f = QtWidgets.QFormLayout(); f.setLabelAlignment(QtCore.Qt.AlignLeft)
        self.role = QtWidgets.QComboBox(); self.role.addItems(["body", "face", "cloth", "hat", "shoes", "hair", "other"]); self.role.currentTextChanged.connect(self._set_role)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.opacity.setRange(5, 100); self.opacity.setValue(100); self.opacity.valueChanged.connect(self._set_opacity)
        f.addRow("Role", self.role); f.addRow("Opacity", self.opacity)
        S.addLayout(f)
        self.info = QtWidgets.QLabel(""); self.info.setObjectName("Muted"); self.info.setWordWrap(True); S.addWidget(self.info)

        head("Display")
        self.shade = QtWidgets.QComboBox(); self.shade.addItems(["Textured", "Clay", "Material colours", "Clearance heat map"])
        self.shade.currentIndexChanged.connect(self._shade); S.addWidget(self.shade)
        r2 = QtWidgets.QHBoxLayout()
        self.wire = QtWidgets.QCheckBox("Wireframe"); self.wire.toggled.connect(lambda v: (setattr(self.gl, "wire", v), self.gl.update()))
        self.grid = QtWidgets.QCheckBox("Grid"); self.grid.setChecked(True); self.grid.toggled.connect(lambda v: (setattr(self.gl, "grid", v), self.gl.update()))
        self.turn = QtWidgets.QCheckBox("Turntable"); self.turn.toggled.connect(self.gl.spin)
        for w in (self.wire, self.grid, self.turn):
            r2.addWidget(w)
        S.addLayout(r2)
        self.legend = QtWidgets.QLabel('<span style="color:#ff4a4a">■</span> inside  <span style="color:#ffa21a">■</span> 0-3 mm  '
                                       '<span style="color:#ffd633">■</span> 3-12  <span style="color:#4cd966">■</span> 12-40  <span style="color:#408cff">■</span> loose')
        self.legend.setObjectName("Muted"); self.legend.setVisible(False); S.addWidget(self.legend)
        self.clear_lbl = QtWidgets.QLabel(""); self.clear_lbl.setWordWrap(True); S.addWidget(self.clear_lbl)

        head("Pose")
        self.pose = QtWidgets.QComboBox(); self.pose.currentIndexChanged.connect(self._pose_changed); S.addWidget(self.pose)
        r3 = QtWidgets.QHBoxLayout()
        self.amount = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.amount.setRange(0, 100); self.amount.setValue(100); self.amount.valueChanged.connect(self._pose_changed)
        self.play = QtWidgets.QPushButton("▶"); self.play.setCheckable(True); self.play.setFixedWidth(36); self.play.toggled.connect(self._play)
        r3.addWidget(self.amount, 1); r3.addWidget(self.play); S.addLayout(r3)
        self._anim = QtCore.QTimer(self); self._anim.timeout.connect(self._anim_step); self._phase = 0.0

        head("Camera")
        g = QtWidgets.QGridLayout()
        for i, (t, v) in enumerate((("Front", "front"), ("Side", "side"), ("Back", "back"), ("¾", "threequarter"))):
            b = QtWidgets.QPushButton(t); b.clicked.connect(lambda _=False, v=v: self.gl.view(v)); g.addWidget(b, 0, i)
        for i, (t, fn) in enumerate((("Frame", lambda: self.gl.frame()), ("Head", lambda: self._zoom("head")), ("Collar", lambda: self._zoom("collar")),
                                     ("Feet", lambda: self._zoom("feet")))):
            b = QtWidgets.QPushButton(t); b.clicked.connect(fn); g.addWidget(b, 1, i)
        S.addLayout(g)
        shot = QtWidgets.QPushButton("Save screenshot…"); shot.clicked.connect(self.screenshot); S.addWidget(shot)
        tip = QtWidgets.QLabel("Left drag: orbit · Shift/middle drag: pan · wheel: zoom · F frame · 1 front · 3 side · B back")
        tip.setObjectName("Muted"); tip.setWordWrap(True); S.addWidget(tip)

        lay = QtWidgets.QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        self.empty = QtWidgets.QLabel("Drop FBX / OBJ / GLB files here, or open a job's results in 3D.", self.gl)
        self.empty.setObjectName("Hint"); self.empty.move(24, 60); self.empty.adjustSize()
        lay.addWidget(self.gl, 1); lay.addWidget(side)
        self.setAcceptDrops(True)
        self._fill_poses()
        self.busy = QtWidgets.QLabel("", self.gl); self.busy.setObjectName("Toast"); self.busy.move(16, 16); self.busy.hide()

    # ------------------------------------------------------------------ layers
    def _fill_poses(self):
        from garmentfit.core import qa
        self.poses = {"Rest (bind pose)": {}}
        for k, v in qa.POSES.items():
            self.poses[k.replace("_", " ").capitalize()] = v
        for k, v in qa.HEAD_POSES.items():
            self.poses["Head " + k] = v
        self.poses["Walk (left step)"] = {"thigh_l": (25, 0, 0), "calf_l": (-20, 0, 0), "thigh_r": (-15, 0, 0), "upperarm_l": (12, 0, 0), "upperarm_r": (-12, 0, 0)}
        self.poses["Sit at the table"] = {"thigh_l": (85, 0, 0), "thigh_r": (85, 0, 0), "calf_l": (-90, 0, 0), "calf_r": (-90, 0, 0),
                                          "upperarm_l": (-35, 0, 0), "upperarm_r": (-35, 0, 0), "lowerarm_l": (-55, 0, 0), "lowerarm_r": (-55, 0, 0)}
        self.poses["T-pose"] = {"upperarm_l": (0, 40, 0), "upperarm_r": (0, -40, 0)}
        self.pose.blockSignals(True); self.pose.clear(); self.pose.addItems(list(self.poses)); self.pose.blockSignals(False)

    def add_files(self, items, clear=False, frame=True):
        """items: list of paths or dicts(path, role, texture)."""
        if clear:
            self.clear()
        self._pending = getattr(self, "_pending", 0) + len(items); self._frame_after = frame
        self._show_busy()
        for it in items:
            d = it if isinstance(it, dict) else dict(path=it)
            ld = Loader(d["path"], d.get("role"), d.get("texture"), token=len(self._loaders))
            ld.done.connect(self._loaded, QtCore.Qt.QueuedConnection); self._loaders.append(ld); self.pool.start(ld)

    def _show_busy(self):
        n = getattr(self, "_pending", 0)
        self.busy.setText("Loading %d file%s…" % (n, "" if n == 1 else "s")); self.busy.adjustSize(); self.busy.setVisible(n > 0)

    def _loaded(self, L, token):
        self._pending = max(0, self._pending - 1); self._show_busy()
        if isinstance(L, Exception):
            QtWidgets.QMessageBox.warning(self, "3D viewer", "Couldn't load %s:\n%s" % (os.path.basename(token[1]), L)); return
        order = {"body": 0, "face": 1, "hair": 2, "cloth": 3, "shoes": 4, "hat": 5, "other": 6}
        self.gl.layers.append(L); self.gl.layers.sort(key=lambda x: order.get(x.role, 9))
        self._rebuild_list(); self._apply_pose()
        if self._pending == 0 and self._frame_after:
            self.gl.frame(); self.gl.view("front")
        self.gl.update()

    def _rebuild_list(self):
        self.list.blockSignals(True); self.list.clear()
        for L in self.gl.layers:
            it = QtWidgets.QListWidgetItem("%s   ·  %s" % (L.name, L.role)); it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if L.visible else QtCore.Qt.Unchecked); it.setToolTip(L.path)
            self.list.addItem(it)
        self.list.blockSignals(False)
        self.empty.setVisible(not self.gl.layers)

    def _cur(self):
        i = self.list.currentRow()
        return self.gl.layers[i] if 0 <= i < len(self.gl.layers) else None

    def _select(self, i):
        L = self._cur()
        if not L:
            self.info.setText(""); return
        self.role.blockSignals(True); self.role.setCurrentText(L.role); self.role.blockSignals(False)
        self.opacity.blockSignals(True); self.opacity.setValue(int(L.opacity * 100)); self.opacity.blockSignals(False)
        mats = ", ".join(L.material_names[:6]) + (" …" if len(L.material_names) > 6 else "")
        self.info.setText("%s\nMaterials: %s%s" % (L.stats(), mats, "\nTexture: %s" % os.path.basename(getattr(L, "texture_path", "")) if getattr(L, "texture_path", None) else ""))

    def _toggled(self, it):
        i = self.list.row(it); self.gl.layers[i].visible = it.checkState() == QtCore.Qt.Checked; self.gl.update()

    def _set_role(self, r):
        L = self._cur()
        if L:
            L.role = r; L.color = ROLE_COLORS.get(r, ROLE_COLORS["other"]); L.dirty = True; self._rebuild_list(); self._apply_pose()

    def _set_opacity(self, v):
        L = self._cur()
        if L:
            L.opacity = v / 100.0; self.gl.update()

    def remove_selected(self):
        L = self._cur()
        if L:
            self.gl.release_layer(L); self.gl.layers.remove(L); self._rebuild_list(); self._apply_pose(); self.gl.update()

    def clear(self):
        for L in list(self.gl.layers):
            self.gl.release_layer(L)
        self.gl.layers = []; self._rebuild_list(); self.clear_lbl.setText(""); self.gl.update()

    def add_dialog(self):
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add to the 3D view", "", "3D files (*.fbx *.obj *.glb *.gltf)")
        if fs:
            self.add_files(fs, frame=not self.gl.layers)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        fs = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith((".fbx", ".obj", ".glb", ".gltf"))]
        if fs:
            self.add_files(fs, frame=not self.gl.layers)

    # ------------------------------------------------------------------ shading, poses, clearance
    def _shade(self, i):
        self.gl.shading = ["textured", "clay", "materials", "heat"][i]
        for L in self.gl.layers:
            L.dirty = True
        self.legend.setVisible(i == 3)
        if i == 3:
            self._clearance()
        self.gl.update()

    def _skeleton(self):
        """(names, parents, heads) of the posing skeleton: the body's full hierarchy (else the face's, else any skinned layer's)."""
        for roles in (("body",), ("face",), ("cloth", "hat", "shoes", "hair", "other")):
            for L in self.gl.layers:
                if L.role in roles and getattr(L, "skel", None) is not None and len(L.skel[0]) > 2:
                    return L.skel
        return None

    def _pose_changed(self, *_):
        self._apply_pose()

    def _apply_pose(self):
        from garmentfit.core import qa
        sk = self._skeleton()
        name = self.pose.currentText(); pose = self.poses.get(name, {})
        a = self.amount.value() / 100.0
        pose = {b: tuple(a * x for x in v) for b, v in pose.items()}
        if sk is None or not pose:
            for L in self.gl.layers:
                if L.V is not L.V0:
                    L.V = L.V0; L.dirty = True
        else:
            from types import SimpleNamespace
            names, par, heads = sk
            R = np.tile(np.eye(4), (len(names), 1, 1)); R[:, :3, 3] = heads
            body = SimpleNamespace(bones=names, rest=R, parents=par)
            Dm = qa.fk(body, pose); bix = {n: i for i, n in enumerate(names)}
            for L in self.gl.layers:
                if L.bones is None or L.w_idx is None:
                    L.V = L.V0; L.dirty = True; continue
                if L.WI is None or getattr(L, "_wi_for", None) is not sk:
                    rm = np.array([bix.get(n, -1) for n in L.bones])
                    WI = np.where(L.w_idx >= 0, rm[np.maximum(L.w_idx, 0)], -1)
                    WV = np.where(WI >= 0, L.w_val, 0).astype(np.float32)
                    s = WV.sum(1); none = s < 1e-6
                    if none.any():                       # facial bones etc.: ride on the head (or the root)
                        fb = bix.get("head", 0) if L.role in ("face", "hat", "hair") else 0
                        WI[none, 0] = fb; WV[none, 0] = 1.0; s = WV.sum(1)
                    L.WI = WI; L.WV = WV / s[:, None]; L._wi_for = sk
                L.V = qa.skin(Dm, L.V0.astype(np.float64), L.WI, L.WV).astype(np.float32); L.dirty = True
        if self.gl.shading == "heat":
            self._clearance()
        self.gl.update()

    def _clearance(self):
        from scipy.spatial import cKDTree
        skins = [L for L in self.gl.layers if L.role in ("body", "face") and L.visible]
        cloth = [L for L in self.gl.layers if L.is_cloth and L.visible]
        if not skins or not cloth:
            self.clear_lbl.setText("Clearance needs a body (or face) layer and a cloth layer."); return
        BV = np.vstack([L.V for L in skins]).astype(np.float64)
        BN = np.vstack([vertex_normals(L.V.astype(np.float64), L.F) for L in skins])
        # make the body normals point outward (away from the body's centre line)
        c = BV.mean(0); flip = np.mean(np.sum(BN * (BV - c), 1) > 0) < 0.5
        if flip:
            BN = -BN
        # open edges of the skin (a hidden body's cut, the face's neck seam): the sign there is unreliable
        edge = []
        for L in skins:
            E = np.sort(np.vstack([L.F[:, [0, 1]], L.F[:, [1, 2]], L.F[:, [2, 0]]]), 1)
            ue, cnt = np.unique(E, axis=0, return_counts=True); m = np.zeros(len(L.V), bool); m[ue[cnt == 1].ravel()] = True; edge.append(m)
        edge = np.concatenate(edge)
        tree = cKDTree(BV); lines = []
        for L in cloth:
            d, j = tree.query(L.V.astype(np.float64), k=4)
            sd = np.einsum("ikj,ikj->ik", L.V[:, None, :] - BV[j], BN[j])
            ins = ((sd < -0.002) & ~edge[j]).sum(1) >= 3          # inside by most of the 4 nearest skin points, none of them on a cut
            d0 = d[:, 0]
            L.heat = np.where(d0 < 0.06, np.where(ins, -d0, d0), 0.1).astype(np.float32); L.dirty = True
            near = d0 < 0.06
            inside = int((L.heat < 0).sum()); close = int(((L.heat >= 0) & (L.heat < 0.003)).sum())
            lines.append("<b>%s</b>: %.2f %% inside, %.1f %% under 3 mm%s" % (
                L.name, 100.0 * inside / max(1, len(L.V)), 100.0 * close / max(1, len(L.V)),
                (", median gap %.1f mm (within 6 cm of the skin)" % (1000 * float(np.median(d0[near])))) if near.any() else ""))
        for L in self.gl.layers:
            if not L.is_cloth:
                L.heat = None
        self.clear_lbl.setText("<br>".join(lines))

    def _play(self, on):
        if on:
            if not self.pose.currentText() or self.pose.currentIndex() == 0:
                self.pose.setCurrentIndex(min(2, self.pose.count() - 1))
            self._anim.start(33)
        else:
            self._anim.stop()

    def _anim_step(self):
        self._phase = (self._phase + 0.04) % (2 * math.pi)
        self.amount.setValue(int(50 - 50 * math.cos(self._phase)))

    def _zoom(self, what):
        vs = [L.V for L in self.gl.layers if L.visible]
        if not vs:
            return
        top = max(v[:, 2].max() for v in vs); bot = min(v[:, 2].min() for v in vs)
        if what == "head":
            self.gl.zoom_to(top - 0.13, 0.17)
        elif what == "collar":
            self.gl.zoom_to(top - 0.32, 0.2)
        else:
            self.gl.zoom_to(bot + 0.12, 0.2)

    def screenshot(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save screenshot", "garmentfit_view.png", "PNG (*.png)")
        if path:
            self.gl.grabFramebuffer().save(path)
        return path
