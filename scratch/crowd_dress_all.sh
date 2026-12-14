#!/bin/bash
# crowd_dress_all.sh: each crowd MetaHuman in its own original clothes (arms lowered, hands/neck skin removed, pixel-exact collar),
# keep-shape fit, neck tuck + face check, import (masked material), apply tuck. Then placement (incl. copies). Log output/crowd_dress.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/crowd_dress.log
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/newpeople
O='{"keep_shape": true, "garment_type": "auto", "sleeve_rig": false, "shoes": "yes", "ue_pose": "output/pilot/o10_pose.json"}'
n=0
for C in Malo_31 Malo_41 Malo_51 Malo_61 Malo_71 SK_Businessman SK_Hoxha SK_Zyrtar2 SK_Zyrtar3_Fixed Sulo_11 Tixhe_21 Tixhe_31; do
  RP=$(SKIN_DE=34 .venv/Scripts/python.exe scratch/tripo_repose.py input/crowd/$C.fbx input/newpeople/${C}_body.fbx input/crowd/${C}_slot0.png input/crowd_posed/$C 2>&1 | grep -E "pixel-masked|written" | head -1 | cut -c1-60)
  [ -f input/crowd_posed/$C/${C}_posed.obj ] || { echo "$(date +%T) $C: repose failed" >> $L; continue; }
  CHAR=$C FACEF=input/newpeople/${C}_face.fbx .venv/Scripts/python.exe scratch/pilot_np.py input/crowd_posed/$C/${C}_posed.obj ${C}_Clothes "$O" > $R/${C}_Clothes.log 2>&1
  grep -q RESULT $R/${C}_Clothes.log || { echo "$(date +%T) $C: fit failed $(tail -1 $R/${C}_Clothes.log | cut -c1-100)" >> $L; continue; }
  BODYF=input/newpeople/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $R/${C}_Clothes input/newpeople/${C}_face.fbx input/newpeople/${C}.json output/pilot/o10_pose.json $R/${C}_Clothes_tuck.json > $R/${C}_Clothes_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved.py $C $R/${C}_Clothes_tuck.json 2>&1 | grep -v Warn | cut -d: -f2-)
  if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then echo "$(date +%T) $C: FACE MOVED ($FM) -> not imported" >> $L; continue; fi
  .venv/Scripts/python.exe scratch/mk_ue_import_char.py $R/${C}_Clothes ${C}_Clothes $C > /dev/null
  bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/${C}_Clothes/ue_import.py\"" | grep -q "^ok" || { echo "$(date +%T) $C: import failed" >> $L; continue; }
  AP=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${C}_Clothes_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Crowd/$C/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -c "saved True")
  echo "$(date +%T) $C: $(grep -o 'P6.*%' $R/${C}_Clothes.log | head -1 | tr -s ' ' | cut -c50-) | tuck $AP | face:$FM | $RP" >> $L
  n=$((n + 1)); if [ $((n % 6)) = 0 ]; then echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; fi
done
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L
# placement: every garden actor whose original has a crowd MetaHuman (copies use the same one for now)
.venv/Scripts/python.exe -c "
import json; d = json.load(open('input/crowd/crowd.json'))
for l, v in d.items(): print(l, v['mesh'].rsplit('/', 1)[1])" | tr -d '\r' | while read ORIG MESH; do
  [ -f "/c/Users/user/Documents/Unreal Projects/MyProject2/Content/CharactersMetaHuman/Crowd/$MESH/Unpacked/MHC_$MESH/BP_MHC_$MESH.uasset" ] || { echo "$(date +%T) $ORIG ($MESH): no MetaHuman, original kept" >> $L; continue; }
  echo "$(date +%T) $(bash $W/bridge.sh $S/crowd_place.py "ORIG = \"$ORIG\"; BP = \"/Game/CharactersMetaHuman/Crowd/$MESH/Unpacked/MHC_$MESH/BP_MHC_$MESH\"; YAWFIX = 0; HIDE = []" | grep -E "^MH_|ERR" | head -1)" >> $L
done
.venv/Scripts/python.exe -c "
import json; d = json.load(open('input/crowd/crowd.json'))
for l, v in d.items(): print(l)" | tr -d '\r' | while read ORIG; do
  bash $W/bridge.sh $S/set_idle.py "ACTOR = \"MH_Crowd_${ORIG#Crowd_}\"; ANIM = \"/Game/IsmailMH/Ismail/Anims/A_StandingIdle_IsmailNew\"" > /dev/null 2>&1; done
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L
echo "$(date +%T) all done" >> $L
