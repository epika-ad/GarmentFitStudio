"""Building blocks of the app: file fields, material pickers, forms generated from an operation's parameters, and the results
view (quality gates, check pictures, output files, actions)."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

from garmentfit.app.theme import C, icon


def settings():
    return QtCore.QSettings("GarmentFitStudio", "GarmentFitStudio2")


# ------------------------------------------------------------------------------------------------ background describe
class _Describe(QtCore.QObject, QtCore.QRunnable):
    done = QtCore.Signal(str, object)

    def __init__(self, path):
        QtCore.QObject.__init__(self); QtCore.QRunnable.__init__(self); self.path = path; self.setAutoDelete(False)

    def run(self):
        from garmentfit.io import worker
        try:
            self.done.emit(self.path, worker.call("describe", self.path, timeout=900))
        except Exception as e:  # noqa: BLE001
            self.done.emit(self.path, e)


class Describer(QtCore.QObject):
    """Reads what a file holds (materials, sizes) once per file, in the background, and caches it."""
    ready = QtCore.Signal(str, object)
    _inst = None

    def __init__(self):
        super().__init__(); self.cache = {}; self.pool = QtCore.QThreadPool(); self.pool.setMaxThreadCount(2); self.running = {}

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = Describer()
        return cls._inst

    def request(self, path):
        key = os.path.normcase(os.path.abspath(path))
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            return
        if key in self.cache and self.cache[key][0] == stamp:
            self.ready.emit(path, self.cache[key][1]); return
        if key in self.running:
            return
        job = _Describe(path); job.done.connect(lambda p, info, k=key, s=stamp: self._done(p, info, k, s), QtCore.Qt.QueuedConnection)
        self.running[key] = job; self.pool.start(job)

    def _done(self, path, info, key, stamp):
        self.running.pop(key, None)
        if not isinstance(info, Exception):
            self.cache[key] = (stamp, info)
        self.ready.emit(path, info)


# ------------------------------------------------------------------------------------------------------ input fields
class FileField(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, filt="", is_dir=False, placeholder=""):
        super().__init__()
        self.filt, self.is_dir = filt, is_dir
        lay = QtWidgets.QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(6)
        self.edit = QtWidgets.QLineEdit(); self.edit.setPlaceholderText(placeholder or ("Choose a folder…" if is_dir else "Drop a file here or browse…"))
        self.edit.textChanged.connect(self._changed)
        self.state = QtWidgets.QLabel(); self.state.setFixedWidth(14)
        b = QtWidgets.QPushButton(); b.setIcon(icon("folder")); b.setToolTip("Browse"); b.setFixedWidth(38); b.clicked.connect(self.browse)
        lay.addWidget(self.edit, 1); lay.addWidget(self.state); lay.addWidget(b)
        self.setAcceptDrops(True); self._changed()
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def _changed(self):
        p = self.path()
        ok = (os.path.isdir(p) if self.is_dir else os.path.isfile(p)) if p else None
        self.state.setText("" if ok is None else ("●" if ok else "●"))
        self.state.setStyleSheet("color:%s" % (C["ok"] if ok else C["bad"]))
        self.state.setToolTip("" if ok is None else ("Found" if ok else "Not found"))
        self.changed.emit()

    def browse(self):
        start = self.path() or settings().value("last_dir", "", str)
        if self.is_dir:
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder", start)
            if d:
                self.set(d)
            return
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a file", os.path.dirname(start) if os.path.isfile(start) else start, self.filt + ";;All files (*)")
        if f:
            self.set(f); settings().setValue("last_dir", os.path.dirname(f))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.set(e.mimeData().urls()[0].toLocalFile())

    def path(self):
        return os.path.normpath(self.edit.text().strip().strip('"')) if self.edit.text().strip() else ""

    def set(self, p):
        self.edit.setText(os.path.normpath(p) if p else "")


class FilesField(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, filt=""):
        super().__init__(); self.filt = filt
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(6)
        self.list = QtWidgets.QListWidget(); self.list.setMinimumHeight(84); self.list.setMaximumHeight(140)
        self.list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        row = QtWidgets.QHBoxLayout()
        a = QtWidgets.QPushButton("Add…"); a.setIcon(icon("plus")); a.clicked.connect(self.add)
        r = QtWidgets.QPushButton("Remove"); r.clicked.connect(self.remove)
        row.addWidget(a); row.addWidget(r); row.addStretch(1)
        lay.addWidget(self.list); lay.addLayout(row)
        self.setAcceptDrops(True)

    def add(self):
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add files", settings().value("last_dir", "", str), self.filt + ";;All files (*)")
        for f in fs:
            self._add(f)
        if fs:
            settings().setValue("last_dir", os.path.dirname(fs[0])); self.changed.emit()

    def _add(self, f):
        f = os.path.normpath(f)
        if f not in self.paths():
            it = QtWidgets.QListWidgetItem(os.path.basename(f)); it.setToolTip(f); it.setData(QtCore.Qt.UserRole, f); self.list.addItem(it)

    def remove(self):
        for it in self.list.selectedItems():
            self.list.takeItem(self.list.row(it))
        self.changed.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            self._add(u.toLocalFile())
        self.changed.emit()

    def paths(self):
        return [self.list.item(i).data(QtCore.Qt.UserRole) for i in range(self.list.count())]

    def set(self, fs):
        self.list.clear()
        for f in fs or []:
            self._add(f)


class MaterialPicker(QtWidgets.QWidget):
    """Checkable list of a file's material slots (read in the background when the source file changes)."""
    changed = QtCore.Signal()

    def __init__(self, ordered=False):
        super().__init__(); self.ordered = ordered; self.src = ""; self._want = None
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
        self.list = QtWidgets.QListWidget(); self.list.setMinimumHeight(118); self.list.setMaximumHeight(180)
        if ordered:
            self.list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.list.itemChanged.connect(lambda *_: self.changed.emit())
        self.note = QtWidgets.QLabel("Choose the file above to list its materials."); self.note.setObjectName("Muted")
        row = QtWidgets.QHBoxLayout()
        for t, fn in (("All", lambda: self._check_all(True)), ("None", lambda: self._check_all(False))):
            b = QtWidgets.QPushButton(t); b.setObjectName("Ghost"); b.clicked.connect(fn); row.addWidget(b)
        if ordered:
            for t, d in (("Up", -1), ("Down", 1)):
                b = QtWidgets.QPushButton(t); b.setObjectName("Ghost"); b.clicked.connect(lambda _=False, d=d: self._move(d)); row.addWidget(b)
        row.addStretch(1)
        lay.addWidget(self.list); lay.addWidget(self.note); lay.addLayout(row)
        Describer.get().ready.connect(self._ready)

    def set_source(self, path):
        if path == self.src:
            return
        self.src = path
        if path and os.path.isfile(path):
            self.note.setText("Reading materials of %s…" % os.path.basename(path)); Describer.get().request(path)
        else:
            self.note.setText("Choose the file above to list its materials.")

    def _ready(self, path, info):
        if os.path.normcase(path) != os.path.normcase(self.src):
            return
        if isinstance(info, Exception):
            self.note.setText("Couldn't read: %s" % info); return
        names = info.get("materials") or []
        if info.get("all_materials") and getattr(self, "use_all", False):
            names = info["all_materials"]
        want = self._want if self._want is not None else self.checked()
        if not want and getattr(self, "guess", None):        # nothing chosen yet: tick the likely slots (CC skin / cloth, source head skin)
            want = self.guess(names)
        self.list.blockSignals(True); self.list.clear()
        for n in names:
            it = QtWidgets.QListWidgetItem(n); it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if n in want else QtCore.Qt.Unchecked); self.list.addItem(it)
        if self.ordered and want:
            self._reorder(want)
        self.list.blockSignals(False)
        self.info = info
        self.note.setText("%d materials · %s triangles%s" % (len(names), format(info.get("tris", 0), ","),
                                                             " · CC skeleton" if info.get("cc_skeleton") else " · UE skeleton" if info.get("ue_skeleton") else ""))
        self._want = None; self.changed.emit()

    def _reorder(self, order):
        items = [self.list.takeItem(0) for _ in range(self.list.count())]
        items.sort(key=lambda it: order.index(it.text()) if it.text() in order else 999)
        for it in items:
            self.list.addItem(it)

    def _check_all(self, on):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)

    def _move(self, d):
        i = self.list.currentRow(); j = i + d
        if 0 <= i < self.list.count() and 0 <= j < self.list.count():
            it = self.list.takeItem(i); self.list.insertItem(j, it); self.list.setCurrentRow(j); self.changed.emit()

    def checked(self):
        return [self.list.item(i).text() for i in range(self.list.count()) if self.list.item(i).checkState() == QtCore.Qt.Checked]

    def set_checked(self, names):
        names = list(names or [])
        if self.list.count() == 0:
            self._want = names; return
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i); it.setCheckState(QtCore.Qt.Checked if it.text() in names else QtCore.Qt.Unchecked)
        if self.ordered:
            self._reorder(names)
        self.list.blockSignals(False); self.changed.emit()

    def names(self):
        return [self.list.item(i).text() for i in range(self.list.count())]


class Collapsible(QtWidgets.QWidget):
    def __init__(self, title, content: QtWidgets.QWidget, open_=False):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(6)
        self.btn = QtWidgets.QToolButton(); self.btn.setText(title); self.btn.setCheckable(True); self.btn.setChecked(open_)
        self.btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon); self.btn.setArrowType(QtCore.Qt.DownArrow if open_ else QtCore.Qt.RightArrow)
        self.btn.setStyleSheet("QToolButton{border:none;color:%s;font-weight:700;padding:4px 0}" % C["muted"])
        self.btn.toggled.connect(self._t); self.content = content; content.setVisible(open_)
        lay.addWidget(self.btn); lay.addWidget(content)

    def _t(self, on):
        self.btn.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow); self.content.setVisible(on)


# ---------------------------------------------------------------------------------------------- form from parameters
class ParamForm(QtWidgets.QWidget):
    """Widgets for an operation's parameters (garmentfit.ops.base.Param)."""
    changed = QtCore.Signal()

    def __init__(self, op):
        super().__init__(); self.op = op; self.w = {}
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(10)
        groups = {}
        main = QtWidgets.QFormLayout(); main.setLabelAlignment(QtCore.Qt.AlignLeft); main.setVerticalSpacing(9); main.setHorizontalSpacing(14)
        adv_w = QtWidgets.QWidget(); adv = QtWidgets.QFormLayout(adv_w); adv.setContentsMargins(0, 0, 0, 0); adv.setVerticalSpacing(9); adv.setHorizontalSpacing(14)
        tail_w = QtWidgets.QWidget(); tail = QtWidgets.QFormLayout(tail_w); tail.setContentsMargins(0, 0, 0, 0); tail.setVerticalSpacing(9); tail.setHorizontalSpacing(14)
        order = []
        for p in op.params:
            wd = self._make(p); self.w[p.key] = wd
            if p.help:
                wd.setToolTip(p.help)
            lab = "" if p.kind == "bool" else p.label
            if p.key in ("out", "name"):
                tail.addRow(lab, wd)
            elif p.advanced:
                adv.addRow(lab, wd)
            elif p.group:
                if p.group not in groups:
                    gb = QtWidgets.QGroupBox(p.group); gl = QtWidgets.QFormLayout(gb); gl.setVerticalSpacing(8); gl.setHorizontalSpacing(14)
                    groups[p.group] = gl; order.append(("group", gb))
                groups[p.group].addRow(lab, wd)
            else:
                main.addRow(lab, wd)
        lay.addLayout(main)
        for _, gb in order:
            lay.addWidget(gb)
        if adv.rowCount():
            lay.addWidget(Collapsible("Advanced", adv_w))
        lay.addWidget(tail_w)
        # materials lists follow their source file
        for p in op.params:
            if p.kind in ("materials", "order") and p.source in self.w:
                src = self.w[p.source]
                src.changed.connect(lambda p=p, src=src: self.w[p.key].set_source(src.path()))

    def _make(self, p):
        k = p.kind
        if k == "file":
            w = FileField(p.filt, placeholder=p.help.split(".")[0] if p.help else ""); w.changed.connect(self.changed)
        elif k == "dir":
            w = FileField(is_dir=True); w.changed.connect(self.changed)
        elif k == "files":
            w = FilesField(p.filt); w.changed.connect(self.changed)
        elif k == "bool":
            w = QtWidgets.QCheckBox(p.label); w.setChecked(bool(p.default)); w.toggled.connect(self.changed)
        elif k == "float":
            w = QtWidgets.QDoubleSpinBox(); w.setRange(p.lo if p.lo is not None else -1e9, p.hi if p.hi is not None else 1e9)
            w.setSingleStep(p.step or 0.1); w.setDecimals(2 if (p.step or 0.1) < 0.1 else 1); w.setValue(float(p.default or 0)); w.setSuffix(p.suffix)
            w.valueChanged.connect(self.changed); w.setMaximumWidth(150)
        elif k == "int":
            w = QtWidgets.QSpinBox(); w.setRange(int(p.lo or 0), int(p.hi or 10 ** 9)); w.setSingleStep(int(p.step or 1)); w.setValue(int(p.default or 0))
            w.setSuffix(p.suffix); w.valueChanged.connect(self.changed); w.setMaximumWidth(150)
        elif k == "choice":
            w = QtWidgets.QComboBox(); w.addItems(list(p.choices)); w.setCurrentText(str(p.default)); w.currentTextChanged.connect(self.changed)
            w.setMaximumWidth(220)
        elif k in ("materials", "order"):
            w = MaterialPicker(ordered=(k == "order")); w.use_all = p.source in ("hat", "source_head"); w.changed.connect(self.changed)
            from garmentfit.ops.transfer import guess_materials
            w.guess = {"skin_mats": lambda n: guess_materials(n)[0], "cloth_mats": lambda n: guess_materials(n)[1],
                       "source_head_mats": lambda n: [x for x in n if "skin_head" in x.lower()][:1]}.get(p.key)
        else:
            w = QtWidgets.QLineEdit(str(p.default or "")); w.textChanged.connect(self.changed)
        return w

    def values(self):
        out = {}
        for p in self.op.params:
            w = self.w[p.key]; k = p.kind
            if k in ("file", "dir"):
                out[p.key] = w.path()
            elif k == "files":
                out[p.key] = w.paths()
            elif k == "bool":
                out[p.key] = w.isChecked()
            elif k in ("float", "int"):
                out[p.key] = w.value()
            elif k == "choice":
                out[p.key] = w.currentText()
            elif k in ("materials", "order"):
                out[p.key] = w.checked()
            else:
                out[p.key] = w.text().strip()
        return out

    def set_values(self, d):
        for k, v in (d or {}).items():
            if k not in self.w:
                continue
            p = self.op.param(k); w = self.w[k]
            if p.kind in ("file", "dir"):
                w.set(v or "")
            elif p.kind == "files":
                w.set(v)
            elif p.kind == "bool":
                w.setChecked(bool(v))
            elif p.kind in ("float", "int"):
                w.setValue(v)
            elif p.kind == "choice":
                w.setCurrentText(str(v))
            elif p.kind in ("materials", "order"):
                w.set_checked(v)
            else:
                w.setText(str(v or ""))

    def roles(self):
        return {p.role: p.key for p in self.op.params if p.role}


# ------------------------------------------------------------------------------------------------------ result view
class ImageView(QtWidgets.QGraphicsView):
    """Check picture with zoom (wheel) and pan (drag)."""

    def __init__(self):
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self)); self.item = None
        self.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag); self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setStyleSheet("background:%s;border:none;border-radius:10px" % C["panel"]); self._fit = True

    def show_image(self, path):
        self.scene().clear(); self.item = None
        pm = QtGui.QPixmap(path)
        if pm.isNull():
            return
        self.item = self.scene().addPixmap(pm); self.item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        self.setSceneRect(self.item.boundingRect()); self._fit = True; self.fit()

    def fit(self):
        if self.item:
            self.fitInView(self.item, QtCore.Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit:
            self.fit()

    def wheelEvent(self, e):
        self._fit = False; f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2; self.scale(f, f)

    def mouseDoubleClickEvent(self, e):
        self._fit = True; self.fit()


class ResultView(QtWidgets.QWidget):
    """A job's result: headline, quality gates, check pictures, outputs and actions."""
    open3d = QtCore.Signal(object)
    unreal = QtCore.Signal(object)
    claude = QtCore.Signal(object)

    def __init__(self):
        super().__init__(); self.job = None
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)     # always exactly the width it is given
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(10)
        top = QtWidgets.QHBoxLayout()
        self.badge = QtWidgets.QLabel(""); self.badge.setObjectName("Pill"); self.badge.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.head = QtWidgets.QLabel("No result yet"); self.head.setObjectName("H2"); self.head.setWordWrap(True)
        self.head.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        top.addWidget(self.head, 1)
        lay.addLayout(top)
        self.sub = QtWidgets.QLabel(""); self.sub.setObjectName("Muted"); self.sub.setWordWrap(True); lay.addWidget(self.sub)
        acts = QtWidgets.QHBoxLayout(); acts.setSpacing(6)
        self.b3d = QtWidgets.QPushButton(" Open in 3D"); self.b3d.setIcon(icon("cube")); self.b3d.clicked.connect(lambda: self.open3d.emit(self.job))
        self.bue = QtWidgets.QPushButton(" Send to Unreal"); self.bue.setIcon(icon("unreal")); self.bue.clicked.connect(lambda: self.unreal.emit(self.job))
        self.bdir = QtWidgets.QPushButton(" Folder"); self.bdir.setIcon(icon("folder")); self.bdir.clicked.connect(self._folder)
        self.brep = QtWidgets.QPushButton(" Report"); self.brep.setIcon(icon("doc")); self.brep.clicked.connect(self._report)
        self.bai = QtWidgets.QPushButton(" Ask Claude Code"); self.bai.setIcon(icon("spark")); self.bai.clicked.connect(lambda: self.claude.emit(self.job))
        self.bai.setToolTip("Opens Claude Code in a terminal with this result, so it can look at the pictures and fix the fit with the GarmentFit tools.")
        acts.addWidget(self.badge, 0, QtCore.Qt.AlignVCenter); acts.addSpacing(6)
        for b in (self.b3d, self.bue, self.bdir, self.brep, self.bai):
            acts.addWidget(b)
        acts.addStretch(1); lay.addLayout(acts)
        self.tabs = QtWidgets.QTabWidget()
        pics = QtWidgets.QWidget(); P = QtWidgets.QVBoxLayout(pics); P.setContentsMargins(8, 8, 8, 8)
        self.views = QtWidgets.QTabBar(); self.views.setExpanding(False); self.views.currentChanged.connect(self._view)
        self.img = ImageView(); P.addWidget(self.views); P.addWidget(self.img, 1)
        self.tabs.addTab(pics, "Check pictures")
        self.table = QtWidgets.QTableWidget(0, 4); self.table.setHorizontalHeaderLabels(["", "Check", "Value", "Limit"])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch); self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers); self.table.setShowGrid(False); self.table.setColumnWidth(0, 34)
        self.tabs.addTab(self.table, "Quality gates")
        self.outs = QtWidgets.QTreeWidget(); self.outs.setHeaderLabels(["Output", "File"]); self.outs.setRootIsDecorated(False)
        self.outs.itemDoubleClicked.connect(lambda it, _c: self._reveal(it.data(1, QtCore.Qt.UserRole)))
        self.outs.header().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.tabs.addTab(self.outs, "Files")
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setFont(QtGui.QFont("Cascadia Mono, Consolas", 9))
        self.tabs.addTab(self.log, "Log")
        lay.addWidget(self.tabs, 1)
        self.show_job(None)

    def show_job(self, job):
        self.job = job
        r = (job.result if job else None) or {}
        for b in (self.b3d, self.bue, self.bdir, self.brep, self.bai):
            b.setEnabled(False)
        self.views.blockSignals(True)
        while self.views.count():
            self.views.removeTab(0)
        self.views.blockSignals(False)
        self.img.scene().clear(); self.table.setRowCount(0); self.outs.clear()
        self.log.setPlainText("\n".join(job.log) if job else "")
        self.badge.setVisible(bool(job))
        if not job:
            self.head.setText("No result yet"); self.sub.setText("Run a job: its quality gates, check pictures and files appear here."); self.badge.setText(""); return
        if job.state in ("queued", "running"):
            self.head.setText(job.title); self.sub.setText(job.message or job.state.capitalize()); self._badge("Running" if job.state == "running" else "Queued", "Pill"); return
        if r.get("error"):
            self.head.setText(job.title); self.sub.setText(r["error"]); self._badge("Failed" if job.state != "cancelled" else "Cancelled", "PillBad")
        else:
            self.head.setText(job.title); self.sub.setText("%s  ·  %.0f s" % (r.get("summary", ""), job.elapsed()))
            self._badge("All checks pass" if r.get("ok") else "Check the red rows", "PillOk" if r.get("ok") else "PillWarn")
        for g in r.get("gates", []):
            row = self.table.rowCount(); self.table.insertRow(row)
            st = QtWidgets.QTableWidgetItem("✔" if g["ok"] else "✖"); st.setForeground(QtGui.QColor(C["ok"] if g["ok"] else C["bad"])); st.setTextAlignment(QtCore.Qt.AlignCenter)
            self.table.setItem(row, 0, st)
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem("%s  %s" % (g.get("id", ""), g["name"])))
            v = g["value"]; vs = ("%.3g" % v) if isinstance(v, float) else str(v)
            self.table.setItem(row, 2, QtWidgets.QTableWidgetItem("%s %s" % (vs, g.get("unit", ""))))
            self.table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(g.get("limit", ""))))
        self.renders = r.get("renders") or {}
        self.views.blockSignals(True)
        for k in self.renders:
            self.views.addTab(k.replace("_", " ").capitalize())
        self.views.blockSignals(False)
        if self.renders:
            keys = list(self.renders); first = keys.index(r["focus"]) if r.get("focus") in keys else 0
            self.views.setCurrentIndex(first); self._view(first)
        for o in r.get("outputs", []):
            it = QtWidgets.QTreeWidgetItem([o["label"], o["path"]]); it.setData(1, QtCore.Qt.UserRole, o["path"]); it.setToolTip(1, o["path"]); self.outs.addTopLevelItem(it)
        self.outs.resizeColumnToContents(0)
        has_view = bool(r.get("view")); self.b3d.setEnabled(has_view); self.bue.setEnabled(has_view and not r.get("error"))
        self.bai.setEnabled(True); self.bdir.setEnabled(bool(r.get("out_dir"))); self.brep.setEnabled(any(o["path"].endswith(".html") for o in r.get("outputs", [])))
        self.tabs.setCurrentIndex(0 if self.renders else (1 if r.get("gates") else 3))

    def append_log(self, text):
        self.log.appendPlainText(text)

    def _badge(self, t, name):
        self.badge.setText(t); self.badge.setObjectName(name); self.badge.style().unpolish(self.badge); self.badge.style().polish(self.badge)
        f = QtGui.QFont(self.badge.font()); f.setPixelSize(11)                 # the pill's style-sheet font; measured here, not from a stale size hint
        self.badge.setFixedSize(QtGui.QFontMetrics(f).horizontalAdvance(t) + 26, 22)

    def _view(self, i):
        keys = list(getattr(self, "renders", {}).keys())
        if 0 <= i < len(keys):
            self.img.show_image(self.renders[keys[i]])

    def _folder(self):
        d = (self.job.result or {}).get("out_dir")
        if d:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def _report(self):
        for o in (self.job.result or {}).get("outputs", []):
            if o["path"].endswith(".html"):
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(o["path"]))

    def _reveal(self, path):
        if path and os.path.exists(path):
            import subprocess
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
