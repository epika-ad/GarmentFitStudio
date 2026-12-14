#!/bin/bash
# crowd_tripo.sh: crowd MetaHumans in new Tripo outfits / officials' suits. Fit (keep-shape), optional suit recolor, neck + hat tuck,
# face check, import + attach, apply. Log output/crowd_tripo.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/crowd_tripo.log
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/newpeople
O='{"keep_shape": true, "garment_type": "auto", "shoes": "yes", "ue_pose": "output/pilot/o10_pose.json"}'
n=0
one() {  # character, garment fbx, recolor variant (0 = none), extra env
  C=$1; GF=$2; V=$3; RUN=${C}_Tripo
  env $4 CHAR=$C FACEF=input/newpeople/${C}_face.fbx .venv/Scripts/python.exe scratch/pilot_np.py "$GF" $RUN "$O" > $R/$RUN.log 2>&1
  grep -q RESULT $R/$RUN.log || { echo "$(date +%T) $C: fit failed $(tail -1 $R/$RUN.log | cut -c1-90)" >> $L; return; }
  [ "$V" != "0" ] && .venv/Scripts/python.exe scratch/recolor.py $R/$RUN/textures/${RUN}_D.png $R/$RUN/textures/${RUN}_D.png $V suit > /dev/null
  WR=""; [ -f $R/${C}_Hat/wrap.npz ] && WR=$R/${C}_Hat/wrap.npz
  WRAP=$WR WRAPGAP=0.006 BODYF=input/newpeople/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN input/newpeople/${C}_face.fbx input/newpeople/${C}.json output/pilot/o10_pose.json $R/${RUN}_tuck.json > $R/${RUN}_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved.py $C $R/${RUN}_tuck.json 2>&1 | grep -v Warn | cut -d: -f2-)
  if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then echo "$(date +%T) $C: FACE MOVED ($FM) -> not imported" >> $L; return; fi
  .venv/Scripts/python.exe scratch/mk_ue_import_char.py $R/$RUN $RUN $C > /dev/null
  bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/$RUN/ue_import.py\"" | grep -q "^ok" || { echo "$(date +%T) $C: import failed" >> $L; return; }
  AP=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${RUN}_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Crowd/$C/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -c "saved True")
  echo "$(date +%T) $C: $(grep -o 'P6.*%' $R/$RUN.log | head -1 | tr -s ' ' | cut -c50-) | hat $( [ -n "$WR" ] && echo yes || echo no) | tuck $AP | face:$FM" >> $L
  n=$((n + 1)); if [ $((n % 5)) = 0 ]; then echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; fi
}
T=input/tripo_1113; f() { ls $1*/*.fbx; }
one Malo_21 "$(f $T/cafdf0fa)" 0
one Malo_31 "$(f $T/b8f861dd)" 0
one Malo_71 "$(f $T/b8f861dd)" 0
one Malo_41 "$(f $T/09b3fdd7)" 0
one Malo_51 "$(f $T/2e6fe39c)" 0
one SK_Hoxha "$(f $T/15c479db)" 0 KEEP_FOREARM=1
one Tixhe_31 "$(f $T/59096574)" 0
one SK_Businessman "$(f input/tripo_1111/ee583109)" 3
one SK_Zyrtar2 "$(f input/tripo_1111/8f837e92)" 3
one SK_Zyrtar3_Fixed "$(f input/tripo_1111/5e066df1)" 3
bash $W/bridge.sh "$S/tex_cap.py" 'ROOT = "/Game/CharactersMetaHuman/Crowd"; CAP = 2048' | grep capped >> $L
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; echo "$(date +%T) all done" >> $L
