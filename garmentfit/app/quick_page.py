"""Quick fit: drop a garment, click who wears it, press Fit. The tool and recipe are picked by themselves (garmentfit.quick)."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

from garmentfit.app.theme import C, icon
from garmentfit.app.widgets import Describer, ResultView, settings

EXTS = (".fbx", ".glb", ".gltf", ".obj")


class DropZone(QtWidgets.QFrame):
    dropped = QtCore.Signal(str)

    def __init__(self):
        super().__init__(); self.setObjectName("Drop"); self.setAcceptDrops(True); self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumHeight(150)
        lay = QtWidgets.QVBoxLayout(self); lay.setAlignment(QtCore.Qt.AlignCenter); lay.setSpacing(6)
        self.ic = QtWidgets.QLabel(); self.ic.setPixmap(icon("shirt", C["accent"], 40).pixmap(40, 40)); self.ic.setAlignment(QtCore.Qt.AlignCenter)
        self.title = QtWidgets.QLabel("Drop a garment here"); self.title.setObjectName("H2"); self.title.setAlignment(QtCore.Qt.AlignCenter)
        self.sub = QtWidgets.QLabel("FBX, GLB or OBJ: a Meshy or Tripo garment, a Character Creator export, or a hat. Or click to browse.")
        self.sub.setObjectName("Muted"); self.sub.setAlignment(QtCore.Qt.AlignCenter); self.sub.setWordWrap(True)
        for w in (self.ic, self.title, self.sub):
            lay.addWidget(w)
        self._hover(False)

    def _hover(self, on):
        self.setStyleSheet("QFrame#Drop{border:2px dashed %s;border-radius:16px;background:%s}" % (C["accent"] if on else C["line2"], C["card2"] if on else C["card"]))

    def mousePressEvent(self, e):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a garment", settings().value("last_dir", "", str), "3D files (*.fbx *.glb *.gltf *.obj)")
        if f:
            settings().setValue("last_dir", os.path.dirname(f)); self.dropped.emit(os.path.normpath(f))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(EXTS) for u in e.mimeData().urls()):
            e.acceptProposedAction(); self._hover(True)

    def dragLeaveEvent(self, e):
        self._hover(False)

    def dropEvent(self, e):
        self._hover(False)
        for u in e.mimeData().urls():
            if u.toLocalFile().lower().endswith(EXTS):
                self.dropped.emit(os.path.normpath(u.toLocalFile())); break


class QuickPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win; self.path = ""; self.info = None; self.jobs = []
        root = QtWidgets.QHBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(18)
        left = QtWidgets.QVBoxLayout(); left.setSpacing(14)
        t = QtWidgets.QLabel("Quick fit"); t.setObjectName("H1")
        s = QtWidgets.QLabel("Drop a garment, click who wears it, press Fit. The right tool and settings are picked for you."); s.setObjectName("Muted"); s.setWordWrap(True)
        left.addWidget(t); left.addWidget(s)
        self.drop = DropZone(); self.drop.dropped.connect(self.set_file); left.addWidget(self.drop)
        # what was detected
        self.det = QtWidgets.QFrame(); self.det.setObjectName("Card"); D = QtWidgets.QGridLayout(self.det); D.setContentsMargins(14, 12, 14, 12); D.setHorizontalSpacing(10)
        self.det_text = QtWidgets.QLabel(""); self.det_text.setWordWrap(True)
        self.tool = QtWidgets.QComboBox(); self.tool.addItems(["Fit AI garment", "CC outfit", "Hat"]); self.tool.currentIndexChanged.connect(self._tool_changed)
        self.recipe = QtWidgets.QComboBox(); self.recipe.setMinimumWidth(230)
        D.addWidget(self.det_text, 0, 0, 1, 4)
        D.addWidget(QtWidgets.QLabel("Tool"), 1, 0); D.addWidget(self.tool, 1, 1); D.addWidget(QtWidgets.QLabel("Recipe"), 1, 2); D.addWidget(self.recipe, 1, 3)
        self.det.setVisible(False); left.addWidget(self.det)
        h = QtWidgets.QLabel("WHO WEARS IT"); h.setObjectName("SectionLabel"); left.addWidget(h)
        self.chars = QtWidgets.QWidget(); self.cgrid = QtWidgets.QGridLayout(self.chars); self.cgrid.setContentsMargins(0, 0, 0, 0); self.cgrid.setSpacing(10)
        left.addWidget(self.chars)
        self.fit_btn = QtWidgets.QPushButton("  Fit"); self.fit_btn.setObjectName("Primary"); self.fit_btn.setIcon(icon("play", "#0b0d12")); self.fit_btn.setMinimumHeight(48)
        self.fit_btn.setStyleSheet("font-size:16px"); self.fit_btn.clicked.connect(self.go); self.fit_btn.setShortcut("Ctrl+Return")
        left.addWidget(self.fit_btn)
        self.msg = QtWidgets.QLabel(""); self.msg.setObjectName("Muted"); self.msg.setWordWrap(True); left.addWidget(self.msg)
        self.bars = QtWidgets.QVBoxLayout(); self.bars.setSpacing(6); left.addLayout(self.bars)
        adv = QtWidgets.QPushButton("Advanced: all tools and options →"); adv.setObjectName("Ghost"); adv.clicked.connect(lambda: self.win.go(self._op() or "fit"))
        left.addStretch(1); left.addWidget(adv, 0, QtCore.Qt.AlignLeft)
        lw = QtWidgets.QWidget(); lw.setLayout(left); lw.setMinimumWidth(480); lw.setMaximumWidth(560); root.addWidget(lw)
        self.result = ResultView(); self.result.open3d.connect(win.open_in_3d); self.result.unreal.connect(win.send_to_unreal); self.result.claude.connect(win.ask_claude)
        f = QtWidgets.QFrame(); f.setObjectName("Card"); fl = QtWidgets.QVBoxLayout(f); fl.setContentsMargins(16, 16, 16, 16); fl.addWidget(self.result)
        root.addWidget(f, 1)
        Describer.get().ready.connect(self._described)
        self.refresh_chars()
        self._update()

    # ------------------------------------------------------------------ characters
    def refresh_chars(self):
        while self.cgrid.count():
            w = self.cgrid.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.cbtn = {}
        chosen = (settings().value("quick/chars", "", str) or "").split("|")
        for i, n in enumerate(self.win.lib.names()):
            b = QtWidgets.QPushButton("  " + n); b.setCheckable(True); b.setMinimumHeight(46); b.setIcon(icon("people", C["ok"] if not self.win.lib.check(n) else C["bad"]))
            b.setIconSize(QtCore.QSize(20, 20)); b.setStyleSheet("text-align:left;padding-left:12px;font-weight:600")
            b.setChecked(n in chosen); b.toggled.connect(self._chars_changed)
            self.cgrid.addWidget(b, i // 2, i % 2); self.cbtn[n] = b

    def _chars_changed(self, *_):
        settings().setValue("quick/chars", "|".join(self.chosen())); self._update()

    def chosen(self):
        return [n for n, b in self.cbtn.items() if b.isChecked()]

    # ------------------------------------------------------------------ file + detection
    def set_file(self, path):
        self.path = path; self.info = None
        self.drop.title.setText(os.path.basename(path)); self.drop.sub.setText("Reading the file…  (drop another file to change it)")
        self.drop.ic.setPixmap(icon("doc", C["accent"], 40).pixmap(40, 40))
        self.det.setVisible(False); Describer.get().request(path); self._update()

    def _described(self, path, info):
        if os.path.normcase(path) != os.path.normcase(self.path):
            return
        if isinstance(info, Exception):
            self.drop.sub.setText("Couldn't read this file: %s" % info); self._update(); return
        from garmentfit.quick import TOOL_LABEL, detect
        self.info = info; d = detect(info)
        self.drop.sub.setText("%s triangles · %s materials · %.0f cm tall%s" % (format(int(info.get("tris") or 0), ","), len(info.get("all_materials") or info.get("materials") or []),
                                                                                info.get("height_cm") or 0, " · textures found" if (info.get("textures") or {}).get("diffuse") else ""))
        self.det_text.setText(d["why"]); self.det.setVisible(True)
        self.tool.blockSignals(True); self.tool.setCurrentText(TOOL_LABEL[d["tool"]]); self.tool.blockSignals(False)
        self._fill_recipes(d["recipe"]); self._update()

    def _op(self):
        return {"Fit AI garment": "fit", "CC outfit": "transfer", "Hat": "hat"}[self.tool.currentText()]

    def _tool_changed(self, *_):
        self._fill_recipes(None); self._update()

    def _fill_recipes(self, pick):
        names = self.win.presets.names(self._op())
        if "Default" not in names and self._op() == "fit":
            names = ["Default"] + names
        self.recipe.clear(); self.recipe.addItems(names)
        if pick in names:
            self.recipe.setCurrentText(pick)

    def _update(self):
        ready = bool(self.path and self.info and self.chosen())
        self.fit_btn.setEnabled(ready)
        n = len(self.chosen())
        self.fit_btn.setText("  Fit" if n <= 1 else "  Fit on %d characters" % n)
        if not self.path:
            self.msg.setText("1. Drop a garment.  2. Click a character.  3. Fit.")
        elif not self.info:
            self.msg.setText("Reading the file…")
        elif not n:
            self.msg.setText("Click who wears it.")
        else:
            self.msg.setText("")

    # ------------------------------------------------------------------ run
    def go(self):
        from garmentfit.ops import OPS
        from garmentfit.quick import params_for
        from garmentfit.app.main import default_out_root
        tool = self._op(); root = settings().value("out_root", default_out_root(), str)
        while self.bars.count():
            w = self.bars.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.jobs = []
        for ch in self.chosen():
            p = params_for(tool, self.path, ch, self.win.lib, self.win.presets, root, recipe=self.recipe.currentText())
            probs = OPS[tool].validate(p)
            if probs:
                self.msg.setText("%s: %s" % (ch, " ".join(probs))); continue
            title = "%s · %s → %s" % (OPS[tool].title, p["name"], ch)
            j = self.win.jobs.submit(tool, p, title); self.jobs.append(j)
            row = QtWidgets.QWidget(); rl = QtWidgets.QHBoxLayout(row); rl.setContentsMargins(0, 0, 0, 0)
            lab = QtWidgets.QLabel(ch); lab.setMinimumWidth(130); bar = QtWidgets.QProgressBar(); bar.setRange(0, 1000)
            st = QtWidgets.QLabel("queued"); st.setObjectName("Muted"); st.setMinimumWidth(150)
            rl.addWidget(lab); rl.addWidget(bar, 1); rl.addWidget(st); self.bars.addWidget(row); j._quick = (bar, st)
        if self.jobs:
            self.result.show_job(self.jobs[0]); self.win.toast("Fitting %s on %d character%s" % (os.path.basename(self.path), len(self.jobs), "" if len(self.jobs) == 1 else "s"))

    def job_changed(self, j):
        if j is None or j not in self.jobs:
            return
        bar, st = j._quick
        bar.setValue(int(j.progress * 1000))
        if j.state == "running":
            st.setText("%s · %.0f s" % ((j.message or "")[:22], j.elapsed()))
        elif j.state in ("done", "failed", "cancelled"):
            r = j.result or {}
            st.setText(("✔ " if r.get("ok") else "") + ((r.get("summary") or r.get("error") or j.state)[:40]))
            st.setStyleSheet("color:%s" % (C["ok"] if r.get("ok") else C["warn"] if j.state == "done" else C["bad"]))
            first_done = next((x for x in self.jobs if x.state in ("done", "failed")), None)
            if first_done is j or self.result.job is j or (self.result.job and self.result.job.state in ("queued", "running")):
                self.result.show_job(j)
        else:
            st.setText(j.state)

    def job_log(self, j, text):
        if self.result.job is j:
            self.result.append_log(text)
