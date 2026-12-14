#!/bin/bash
# women_reattach.sh <W..>...: after a rebuild, dress + shami re-imported (attach) and the shami+neck tuck re-applied (face checked)
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/newpeople
for C in "$@"; do
  .venv/Scripts/python.exe scratch/mk_ue_import_char.py $R/${C}_Dress ${C}_Dress $C > /dev/null
  echo -n "$C dress $(bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/${C}_Dress/ue_import.py\"" | grep -c '^ok') "
  .venv/Scripts/python.exe - "$R/${C}_Shami" "$C" <<'PY'
import sys, os; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath(sys.argv[1]); c = sys.argv[2]
res = dict(out_dir=d, view=[dict(path=os.path.join(d, c + "_Shami.fbx"), role="hat", texture=os.path.join(d, "textures", c + "_Shami_D.png"))])
write_import_script(res, dict(Library().get(c)), c + "_Scarf", attach=True)
PY
  echo -n "shami $(bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/${C}_Shami/ue_import.py\"" | grep -c '^ok') "
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py input/newpeople/${C}_face.fbx input/newpeople/${C}.json $R/${C}_Shami_tuck.json input/newpeople/${C}_body.fbx 2>&1 | grep -v Warn | cut -d: -f2-)
  echo "$FM" | grep -qE "lod[0-9] [1-9]" && { echo "FACE MOVED $FM"; continue; }
  echo "tuck $(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${C}_Shami_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Women/$C/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -c 'saved True')"
done
