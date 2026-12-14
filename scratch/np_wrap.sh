#!/bin/bash
# np_wrap.sh <character> <dress run name> <hijab|beige>: head covering fitted to the character's own head (uniform scale + placement),
# skinned to head/neck, ears and skull tucked inside it together with the neck tuck of the dress, imported as the BP's Hat component
C=$1; RUN=$2; KIND=$3; cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; R=output/newpeople; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
if [ "$KIND" = hijab ]; then WF="input/scarves_1111/hijab headscarf/hijab_headscarf_3d_model.fbx"; else WF="input/scarves_1111/beige scarf/beige_scarf_3d_model.fbx"; fi
TEX=$(ls "$(dirname "$WF")"/*.fbm/*basecolor* | head -1)
D=$R/${C}_Scarf; mkdir -p $D/textures
.venv/Scripts/python.exe -c "import cv2,numpy as np;i=cv2.imdecode(np.fromfile(r'''$TEX''',np.uint8),1);cv2.imencode('.png',i)[1].tofile('$D/textures/${C}_Scarf_D.png')"
export BODYF=input/newpeople/${C}_body.fbx
WRAPF="$WF" .venv/Scripts/python.exe scratch/wrap_try.py $D/wrap input/newpeople/${C}_face.fbx | tail -1 | cut -c1-200
.venv/Scripts/python.exe scratch/fill_holes.py $D/wrap.npz | tail -1                       # Tripo hijab has holes over the crown (scalp showed)
.venv/Scripts/python.exe scratch/clean_cloth_tex.py $D/textures/${C}_Scarf_D.png $D/textures/${C}_Scarf_D.png > /dev/null   # baked shadow / hair patches
.venv/Scripts/python.exe scratch/wrap_skin.py $D/wrap.npz input/newpeople/${C}_face.fbx $D/${C}_Scarf.fbx "$D/textures/${C}_Scarf_D.png" | tail -1
WRAP=$D/wrap.npz .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN input/newpeople/${C}_face.fbx input/newpeople/${C}.json output/pilot/o10_pose.json $R/${RUN}_tuck.json > $R/${RUN}_tuck.log 2>&1; grep -E "wrap tuck|engine LOD0" $R/${RUN}_tuck.log | tr '\n' ' '; echo
.venv/Scripts/python.exe - <<PY
import sys, os; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath("$D"); res = dict(out_dir=d, view=[dict(path=os.path.join(d, "${C}_Scarf.fbx"), role="hat", texture=os.path.join(d, "textures", "${C}_Scarf_D.png"))])
write_import_script(res, dict(Library().get("$C")), "${C}_Scarf", attach=True)
PY
bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$D/ue_import.py\"" | grep -q "^ok" || { echo "$C scarf import failed"; exit 1; }
DD=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().get('$C')['ue_folder'].rsplit('/',1)[0])")
bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${RUN}_tuck.json\"; BACKUP = \"$DD/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -q "saved True" && echo "$C: scarf on, face tucked"
