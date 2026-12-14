#!/bin/bash
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; R=output/officials_final; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
.venv/Scripts/python.exe -c "import json;[print(r[0], r[1]) for r in json.load(open('$R/assignment.json'))]" | tr -d '\r' | while read OFF KEY; do
  NAME=${OFF}_${KEY}
  .venv/Scripts/python.exe scratch/tuck_face.py $R/$NAME output/faces/${OFF}_face.fbx output/faces/${OFF}.json output/pilot/o10_pose.json $R/${NAME}_tuck.json > $R/${NAME}_tuck.log 2>&1
  FA=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('output/faces/${OFF}.json'))['path'].split('.')[0])" | tr -d '\r')
  r=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${NAME}_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Zyrtar/$OFF/Backup/$(basename $FA)_preNeckTuck\"" | grep -c "saved True")
  echo "$OFF $(grep 'neck tuck' $R/${NAME}_tuck.log | head -1) | $(grep '^after pass' $R/${NAME}_tuck.log | tail -1 | cut -c1-120) | applied $r"
done
