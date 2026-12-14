#!/bin/bash
# crowd_redress.sh: clothes again (hands cut past the wrist), neck + hat tuck together, face check, import, apply. Log output/crowd_redress.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/crowd_redress.log
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/newpeople
O='{"keep_shape": true, "garment_type": "auto", "sleeve_rig": false, "shoes": "yes", "ue_pose": "output/pilot/o10_pose.json"}'
n=0
for C in Malo_21 Malo_31 Malo_41 Malo_51 Malo_61 Malo_71 SK_Businessman SK_Hoxha SK_Zyrtar2 SK_Zyrtar3_Fixed Sulo_11 Tixhe_21 Tixhe_31; do
  SKIN_DE=34 .venv/Scripts/python.exe scratch/tripo_repose.py input/crowd/$C.fbx input/newpeople/${C}_body.fbx input/crowd/${C}_slot0.png input/crowd_posed/$C > /dev/null 2>&1
  CHAR=$C FACEF=input/newpeople/${C}_face.fbx .venv/Scripts/python.exe scratch/pilot_np.py input/crowd_posed/$C/${C}_posed.obj ${C}_Clothes "$O" > $R/${C}_Clothes.log 2>&1
  grep -q RESULT $R/${C}_Clothes.log || { echo "$(date +%T) $C: fit failed" >> $L; continue; }
  WR=""; [ -f $R/${C}_Hat/wrap.npz ] && WR=$R/${C}_Hat/wrap.npz
  WRAP=$WR WRAPGAP=0.006 BODYF=input/newpeople/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $R/${C}_Clothes input/newpeople/${C}_face.fbx input/newpeople/${C}.json output/pilot/o10_pose.json $R/${C}_all_tuck.json > $R/${C}_all_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved.py $C $R/${C}_all_tuck.json 2>&1 | grep -v Warn | cut -d: -f2-)
  if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then echo "$(date +%T) $C: FACE MOVED ($FM) -> not imported" >> $L; continue; fi
  .venv/Scripts/python.exe scratch/mk_ue_import_char.py $R/${C}_Clothes ${C}_Clothes $C > /dev/null
  bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/${C}_Clothes/ue_import.py\"" | grep -q "^ok" || { echo "$(date +%T) $C: import failed" >> $L; continue; }
  AP=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${C}_all_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Crowd/$C/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -c "saved True")
  echo "$(date +%T) $C: $(grep -o 'P6.*%' $R/${C}_Clothes.log | head -1 | tr -s ' ' | cut -c50-) | hat $( [ -n "$WR" ] && echo yes || echo no) | tuck $AP | face:$FM" >> $L
  n=$((n + 1)); if [ $((n % 6)) = 0 ]; then echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; fi
done
bash $W/bridge.sh "$S/tex_cap.py" 'ROOT = "/Game/CharactersMetaHuman/Crowd"; CAP = 2048' | grep capped >> $L
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; echo "$(date +%T) all done" >> $L
