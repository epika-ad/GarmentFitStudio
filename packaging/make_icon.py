"""Write packaging/app.ico from the app's logo."""
import io, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6 import QtCore, QtGui, QtWidgets
from PIL import Image
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["x", "-platform", "offscreen"])
from garmentfit.app.theme import logo_pixmap
pm = logo_pixmap(256); buf = QtCore.QBuffer(); buf.open(QtCore.QIODevice.WriteOnly); pm.save(buf, "PNG")
im = Image.open(io.BytesIO(bytes(buf.data())))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.ico")
im.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]); print(out)
