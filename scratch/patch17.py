p = "garmentfit/app/main.py"; s = open(p, encoding="utf-8").read()
R = [('''    def __init__(self, label, filt, key, hint="", optional=False):
        super().__init__()
        self.filt, self.key = filt, key''', '''    def __init__(self, label, filt, key, hint="", optional=False, is_dir=False):
        super().__init__()
        self.filt, self.key, self.is_dir = filt, key, is_dir'''),
('''        start = os.path.dirname(self.edit.text()) if self.edit.text() else ""
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a file", start, self.filt)''', '''        if self.is_dir:
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder", self.edit.text())
            if d:
                self.edit.setText(d)
            return
        start = os.path.dirname(self.edit.text()) if self.edit.text() else ""
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a file", start, self.filt)'''),
('''        self.outdir = FileRow("Output", "", "out", "Folder for the results")
        self.outdir.browse = self._browse_dir''', '''        self.outdir = FileRow("Output", "", "out", "Folder for the results", is_dir=True)''')]
for a, b in R:
    assert a in s; s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s); print("ok")
