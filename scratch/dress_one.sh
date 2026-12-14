#!/bin/bash
# dress_one.sh <Oxx> <outfit key> <tripo id> <suit|folk> <variant 0-3>: fit on the official's own face, recolor, neck tuck, import, dress
OFF=$1; KEY=$2; ID=$3; FAM=$4; VAR=$5
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work
R=output/officials_final; mkdir -p $R output/faces; NAME=${OFF}_${KEY}; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
if [ ! -f output/faces/${OFF}_face.fbx ] || [ ! -f output/faces/${OFF}.json ]; then
bash $W/bridge.sh "$S/face_dump.py" "ACTOR = \"Zyrtar_${OFF}_MH\"; PATH = \"$ROOT/output/faces/${OFF}.json\"" | grep -q lods || { echo "$OFF: face dump failed"; exit 1; }
FA=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('output/faces/${OFF}.json'))['path'].split('.')[0])"); SRC=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('output/faces/${OFF}.json'))['source'].split('.')[0])")
bash $W/bridge.sh "$S/export_mesh.py" "ASSET = \"$SRC\"; FILE = \"$ROOT/output/faces/${OFF}_face.fbx\"" | grep -q "export True" || { echo "$OFF: face export failed"; exit 1; }
fi
FA=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('output/faces/${OFF}.json'))['path'].split('.')[0])" | tr -d '')
G=$(ls input/tripo_1111/$ID*/*.fbx)
sed "s#output/pilot/#$R/#" scratch/pilot.py > scratch/pilot_final.py
FACEF="output/faces/${OFF}_face.fbx" .venv/Scripts/python.exe scratch/pilot_final.py "$G" "$NAME" '{"keep_shape": true, "ue_pose": "output/pilot/o10_pose.json"}' > $R/$NAME.log 2>&1
grep -q "RESULT" $R/$NAME.log || { echo "$OFF: fit failed"; tail -5 $R/$NAME.log; exit 1; }
[ "$VAR" != "0" ] && .venv/Scripts/python.exe scratch/recolor.py $R/$NAME/textures/${NAME}_D.png $R/$NAME/textures/${NAME}_D.png $VAR $FAM > /dev/null
.venv/Scripts/python.exe scratch/tuck_face.py $R/$NAME output/faces/${OFF}_face.fbx output/faces/${OFF}.json output/pilot/o10_pose.json $R/${NAME}_tuck.json > $R/${NAME}_tuck.log 2>&1
TK=$(grep -E "^after pass" $R/${NAME}_tuck.log | tail -1)
MSYS_NO_PATHCONV=1 .venv/Scripts/python.exe scratch/mk_ue_import.py $R/$NAME $NAME /Game/Clothes/Tripo/Officials/$OFF > /dev/null
bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/$NAME/ue_import.py\"" | grep -q "^ok" || { echo "$OFF: import failed"; exit 1; }
bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${NAME}_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Zyrtar/$OFF/Backup/$(basename $FA)_preNeckTuck\"" | grep -q "saved True" || { echo "$OFF: tuck apply failed"; exit 1; }
D=/Game/Clothes/Tripo/Officials/$OFF
bash $W/bridge.sh "$S/dress_bp.py" "ACTOR = \"Zyrtar_${OFF}_MH\"; BODY = \"$D/SK_${NAME}_BodyHidden\"; OUTFIT = \"$D/SK_${NAME}_Outfit\"" | grep -q "bp saved True" || { echo "$OFF: dress failed"; exit 1; }
echo "$OFF $KEY v$VAR: $(grep RESULT $R/$NAME.log | cut -c1-40) | neck $TK"
