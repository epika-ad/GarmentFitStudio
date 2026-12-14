#!/bin/bash
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work
LOG=output/officials_final/batch.log; n=0
.venv/Scripts/python.exe -c "import json;[print(*r) for r in json.load(open('output/officials_final/assignment.json')) if r[0] != 'O10']" | while read OFF KEY ID FAM VAR; do
  bash scratch/dress_one.sh $OFF $KEY $ID $FAM $VAR >> $LOG 2>&1; n=$((n+1))
  if [ $((n % 4)) -eq 0 ]; then bash $W/bridge.sh "$S/save_level.py" >> $LOG; fi
done
bash $W/bridge.sh "$S/save_level.py" >> $LOG; echo DONE >> $LOG
