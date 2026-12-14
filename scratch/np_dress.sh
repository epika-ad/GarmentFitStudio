#!/bin/bash
# np_dress.sh <character> <garment fbx> <run name> <opts json> <recolor variant 0-3> <suit|folk>: keep-shape fit, recolor, neck tuck, import + attach to the BP, apply tuck
C=$1; GF=$2; NAME=$3; OPTS=$4; VAR=$5; FAM=$6
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work
R=output/newpeople; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
CHAR=$C FACEF=input/newpeople/${C}_face.fbx .venv/Scripts/python.exe scratch/pilot_np.py "$GF" "$NAME" "$OPTS" > $R/$NAME.log 2>&1
grep -q "RESULT" $R/$NAME.log || { echo "$NAME: fit failed"; tail -3 $R/$NAME.log; exit 1; }
[ "$VAR" != "0" ] && .venv/Scripts/python.exe scratch/recolor.py $R/$NAME/textures/${NAME}_D.png $R/$NAME/textures/${NAME}_D.png $VAR $FAM > /dev/null
BODYF=input/newpeople/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $R/$NAME input/newpeople/${C}_face.fbx input/newpeople/${C}.json output/pilot/o10_pose.json $R/${NAME}_tuck.json > $R/${NAME}_tuck.log 2>&1
TK=$(grep -E "^after pass" $R/${NAME}_tuck.log | tail -1); MAP=$(grep -m1 "engine LOD0" $R/${NAME}_tuck.log)
.venv/Scripts/python.exe scratch/mk_ue_import_char.py $R/$NAME $NAME $C > /dev/null
bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/$NAME/ue_import.py\"" | grep -q "^ok" || { echo "$NAME: import failed"; exit 1; }
D=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().get('$C')['ue_folder'].rsplit('/',1)[0])")
bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${NAME}_tuck.json\"; BACKUP = \"$D/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -q "saved True" || { echo "$NAME: tuck apply failed"; exit 1; }
echo "$NAME: $(grep -o 'garment: .*' $R/$NAME.log | cut -c1-90) | $(grep -o 'P6.*%' $R/$NAME.log | head -1 | tr -s ' ') | neck $TK | $MAP"
