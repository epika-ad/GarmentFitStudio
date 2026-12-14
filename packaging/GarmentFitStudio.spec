# PyInstaller spec: one folder, two programs sharing it (GarmentFitStudio.exe = app, gfit.exe = command line).
# Build: powershell -ExecutionPolicy Bypass -File build_exe.ps1
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, collect_dynamic_libs

ROOT = os.path.dirname(os.path.abspath(SPECPATH))
hidden = (collect_submodules("garmentfit") + collect_submodules("trimesh") + collect_submodules("glcontext") + collect_submodules("moderngl")
          + ["scipy.spatial.transform._rotation_groups", "scipy.special.cython_special", "embreex", "embreex.rtcore", "embreex.rtcore_scene",
             "embreex.mesh_construction", "rtree", "ufbx", "pyfqmr", "PIL.Image", "networkx", "PySide6.QtSvg", "PySide6.QtOpenGLWidgets", "PySide6.QtOpenGL"])
datas = collect_data_files("trimesh") + collect_data_files("ufbx") + [(os.path.join(ROOT, "README.md"), ".")]
binaries = collect_dynamic_libs("embreex") + collect_dynamic_libs("rtree") + collect_dynamic_libs("ufbx")
excludes = ["tkinter", "matplotlib", "IPython", "pytest", "nuitka", "PyInstaller", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
            "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtQuick3D",
            "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtLocation", "PySide6.QtBluetooth",
            "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtWebSockets", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtSql", "PySide6.QtTest",
            "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech", "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtNfc", "PySide6.QtPositioning"]

def analysis(script):
    return Analysis([os.path.join(SPECPATH, script)], pathex=[ROOT], binaries=binaries, datas=datas, hiddenimports=hidden, excludes=excludes, noarchive=False)

a_gui = analysis("entry_gui.py"); a_cli = analysis("entry_cli.py")
icon = os.path.join(SPECPATH, "app.ico"); ver = os.path.join(SPECPATH, "version_info.txt")
exe_gui = EXE(PYZ(a_gui.pure), a_gui.scripts, [], exclude_binaries=True, name="GarmentFitStudio", console=False, icon=icon, version=ver, upx=False)
exe_cli = EXE(PYZ(a_cli.pure), a_cli.scripts, [], exclude_binaries=True, name="gfit", console=True, icon=icon, version=ver, upx=False)
COLLECT(exe_gui, a_gui.binaries, a_gui.datas, exe_cli, a_cli.binaries, a_cli.datas, name="GarmentFitStudio", upx=False)
