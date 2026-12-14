#!/bin/bash
# wrap_one.sh <Oxx> <outfit key>: head wrap fitted to the official's own head, ears tucked, imported, on FezMesh, hair hidden
OFF=$1; KEY=$2; cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; R=output/officials_final; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
D=$R/${OFF}_Wrap; mkdir -p $D/textures; TEX="input/scarves_1111/beige scarf/beige_scarf_3d_model.fbm/beige_scarf_3d_model_basecolor.jpg"
.venv/Scripts/python.exe -c "import cv2,numpy as np;i=cv2.imdecode(np.fromfile(r'''$TEX''',np.uint8),1);cv2.imencode('.png',i)[1].tofile('$D/textures/${OFF}_Wrap_D.png')"
.venv/Scripts/python.exe scratch/wrap_try.py $D/wrap output/faces/${OFF}_face.fbx | tail -1
.venv/Scripts/python.exe scratch/wrap_skin.py $D/wrap.npz output/faces/${OFF}_face.fbx $D/${OFF}_Wrap.fbx "$D/textures/${OFF}_Wrap_D.png" | tail -1
WRAP=$D/wrap.npz .venv/Scripts/python.exe scratch/tuck_face.py $R/${OFF}_${KEY} output/faces/${OFF}_face.fbx output/faces/${OFF}.json output/pilot/o10_pose.json $R/${OFF}_${KEY}_tuck.json > $R/${OFF}_${KEY}_tuck.log 2>&1; grep "wrap tuck" $R/${OFF}_${KEY}_tuck.log
MSYS_NO_PATHCONV=1 .venv/Scripts/python.exe - <<PY
import sys, json; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
import os
d = os.path.abspath("$D"); res = dict(out_dir=d, view=[dict(path=os.path.join(d, "${OFF}_Wrap.fbx"), role="hat", texture=os.path.join(d, "textures", "${OFF}_Wrap_D.png"))])
ch = dict(Library().get("Officials (O06)")); ch["ue_folder"] = "/Game/Clothes/Tripo/Officials/$OFF"
print(write_import_script(res, ch, "${OFF}_Wrap")[0])
PY
bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$D/ue_import.py\"" | grep -q "^ok" || { echo "$OFF wrap import failed"; exit 1; }
FA=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('output/faces/${OFF}.json'))['path'].split('.')[0])" | tr -d '\r')
bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${OFF}_${KEY}_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Zyrtar/$OFF/Backup/$(basename $FA)_preNeckTuck\"" | grep -q "saved True" || { echo "$OFF tuck failed"; exit 1; }
bash $W/bridge.sh "$S/wear_wrap.py" "ACTOR = \"Zyrtar_${OFF}_MH\"; WRAP = \"/Game/Clothes/Tripo/Officials/$OFF/SK_${OFF}_Wrap_Hat\""
