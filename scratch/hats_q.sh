#!/bin/bash
# hats_all.sh: every official's / room man's / woman's head piece: generate (scarf_gen or Ismail's fez), skin, head tuck, FACE CHECK
# (skip the import if any visible face point moves), import, wear (hair hidden), materials, apply the tuck. Log output/hats_all.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/hats_q.log
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
OB=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().files('Officials (O06)')['body'])")
RED='"/Game/IsmailStudio/Fez/SM_Fez/Materials/M_Fez_Felt", "/Game/IsmailStudio/Fez/SM_Fez/Materials/M_Fez_Tassel"'
BLK='"/Game/IsmailStudio/Fez/M_Fez_Black", "/Game/IsmailStudio/Fez/SM_Fez/Materials/M_Fez_Tassel"'
n=0
one() {  # $1 who (Oxx | G_x | Wxx)  $2 run dir  $3 type  $4 fez colour (red|black|-)
  who=$1; run=$2; t=$3; col=$4
  if [[ $who == O* ]]; then BF="$OB"; FF=output/faces/${who}_face.fbx; FJ=output/faces/${who}.json; D=output/officials_final/${who}_Hat; FR=1; ACT="Zyrtar_${who}_MH"; COMP=FezMesh
  else BF=input/newpeople/${who}_body.fbx; FF=input/newpeople/${who}_face.fbx; FJ=input/newpeople/${who}.json; D=output/newpeople/${who}_Hat; FR=; COMP=Hat
       [[ $who == G_* ]] && ACT="MH_Garden_${who#G_}" || ACT="MH_New_${who}"; [ -n "$ACTOR_OVR" ] && ACT="$ACTOR_OVR"; fi
  mkdir -p $D/textures
  if [ $t = ismailfez ]; then .venv/Scripts/python.exe scratch/fez_fit.py input/fez/SK_Fez_Ismail.fbx $FF $D/wrap.npz "$BF" 2>&1 | grep "fez fit" | cut -c1-120 >> $L
  else rm -rf $D/textures; mkdir -p $D/textures; .venv/Scripts/python.exe scratch/scarf_gen.py "$BF" $FF $run $D $t > /dev/null 2>&1; cp $D/textures/*_D.png $D/textures/${who}_Hat_D.png 2>/dev/null; fi
  TEX=""; [ -f $D/textures/${who}_Hat_D.png ] && TEX="$D/textures/${who}_Hat_D.png"
  BODYF=$BF .venv/Scripts/python.exe scratch/wrap_skin.py $D/wrap.npz $FF $D/${who}_Hat.fbx $TEX > /dev/null 2>&1
  FACEREF=$FR BODYF=$BF WRAPGAP=0.006 WRAP=$D/wrap.npz .venv/Scripts/python.exe scratch/tuck_face.py $run $FF $FJ output/pilot/o10_pose.json $D/tuck.json > $D/tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $FF $FJ $D/tuck.json "$BF" 2>&1 | grep -v Warn | cut -d: -f2-)
  if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then echo "$(date +%T) $who $t: FACE MOVED ($FM) -> not imported" >> $L; return; fi
  .venv/Scripts/python.exe - "$D" "$who" <<PY
import sys, os; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath(sys.argv[1]); w = sys.argv[2]; t = os.path.join(d, "textures", w + "_Hat_D.png")
res = dict(out_dir=d, view=[dict(path=os.path.join(d, w + "_Hat.fbx"), role="hat", texture=t if os.path.isfile(t) else None)])
if w.startswith("O"):
    ch = dict(Library().get("Officials (O06)")); ch["ue_folder"] = "/Game/Clothes/Tripo/Officials/" + w; write_import_script(res, ch, w + "_Hat")
else:
    write_import_script(res, dict(Library().get(w)), w + "_Hat", attach=True)
PY
  bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$D/ue_import.py\"" | grep -q "^ok" || { echo "$(date +%T) $who: import failed" >> $L; return; }
  if [[ $who == O* ]]; then HA="/Game/Clothes/Tripo/Officials/$who/SK_${who}_Hat_Hat"; bash $W/bridge.sh "$S/wear_wrap.py" "ACTOR = \"$ACT\"; WRAP = \"$HA\"" > /dev/null; fi
  M=""; [ "$col" = red ] && M="$RED"; [ "$col" = black ] && M="$BLK"
  bash $W/bridge.sh "$S/hat_finish.py" "ACTOR = \"$ACT\"; COMP = \"$COMP\"; MATS = [$M]; HIDE = ([\"FezMesh\"] if \"$COMP\" == \"Hat\" else []) + ([] if \"$KEEPHAIR\" else [\"Hair\"]); SHOW = [\"Hair\"] if \"$KEEPHAIR\" else []" | grep -q "bp saved True" || echo "$(date +%T) $who: finish failed" >> $L
  if [[ $who == O* ]]; then FA=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('$FJ'))['path'].split('.')[0])" | tr -d '\r'); BK="/Game/CharactersMetaHuman/Zyrtar/$who/Backup/$(basename $FA)_preNeckTuck"
  else DD=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().get('$who')['ue_folder'].rsplit('/',1)[0])" | tr -d '\r'); BK="$DD/Backup/SKM_MHC_${who}_FaceMesh_preNeckTuck"; fi
  AP=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$D/tuck.json\"; BACKUP = \"$BK\"" | grep -c "saved True")
  echo "$(date +%T) $who $t $col: imported, face tuck applied $AP | face check:$FM" >> $L
  n=$((n + 1)); if [ $((n % 7)) = 0 ]; then echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; fi
}

echo "$(date +%T) start: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L
R=output/officials_final; N=output/newpeople
KEEPHAIR=1 one O09 $R/O09_NorthA qeleshe -; KEEPHAIR=1 one O26 $R/O26_NorthA qeleshe -; KEEPHAIR=1 one O28 $R/O28_NorthA qeleshe -
KEEPHAIR=1 one O03 $R/O03_NorthCape qeleshe -; KEEPHAIR=1 one O13 $R/O13_NorthCape qeleshe -
KEEPHAIR=1 one G_ElderTownsman $N/G_ElderTownsman_SuitVint qeleshe -
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L
# crowd (hat goes on the shared Blueprint; ACTOR_OVR = one placed copy for the instance-level finish)
ACTOR_OVR=MH_Crowd_garden_16 one Malo_31 $N/Malo_31_Clothes ismailfez red
ACTOR_OVR=MH_Crowd_garden_13 one Malo_71 $N/Malo_71_Clothes ismailfez red
FELT=96,74,58 KEEPHAIR=1 ACTOR_OVR=MH_Crowd_garden_15 one Malo_41 $N/Malo_41_Clothes qeleshe -
KEEPHAIR=1 ACTOR_OVR=MH_Crowd_garden_11 one Malo_61 $N/Malo_61_Clothes qeleshe -
KEEPHAIR=1 ACTOR_OVR=MH_Crowd_garden_18 one Sulo_11 $N/Sulo_11_Clothes qeleshe -
FELT=70,70,74 KEEPHAIR=1 ACTOR_OVR=MH_Crowd_garden_08 one SK_Zyrtar2 $N/SK_Zyrtar2_Clothes qeleshe -
ACTOR_OVR=MH_Crowd_garden_04 one Malo_51 $N/Malo_51_Clothes shall -
ACTOR_OVR=MH_Crowd_garden_06 one SK_Hoxha $N/SK_Hoxha_Clothes shall -
FELT=22,20,20 ACTOR_OVR=MH_Crowd_garden_17 one Malo_21 $N/Malo_21_Clothes plis_small -
ACTOR_OVR=MH_Crowd_garden_02 one Tixhe_21 $N/Tixhe_21_Clothes shami -
ACTOR_OVR=MH_Crowd_garden_05 one Tixhe_31 $N/Tixhe_31_Clothes shami -
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; echo "$(date +%T) all done" >> $L
