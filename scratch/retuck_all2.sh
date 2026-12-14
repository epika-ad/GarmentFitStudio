#!/bin/bash
# retuck_all2.sh: neck tuck (12 Nov collar-gap fix) + hat tuck for every official / room man / boy, face check, apply. Log output/retuck2.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/retuck2.log
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
OB=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().files('Officials (O06)')['body'])")
do1() {  # who run
  who=$1; run=$2
  if [[ $who == O* ]]; then BF="$OB"; FF=output/faces/${who}_face.fbx; FJ=output/faces/${who}.json; HD=output/officials_final/${who}_Hat; FR=1
    FA=$(.venv/Scripts/python.exe -c "import json;print(json.load(open('$FJ'))['path'].split('.')[0])" | tr -d '\r'); BK="/Game/CharactersMetaHuman/Zyrtar/$who/Backup/$(basename $FA)_preNeckTuck"
  else BF=input/newpeople/${who}_body.fbx; FF=input/newpeople/${who}_face.fbx; FJ=input/newpeople/${who}.json; HD=output/newpeople/${who}_Hat; FR=
    DD=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().get('$who')['ue_folder'].rsplit('/',1)[0])" | tr -d '\r'); BK="$DD/Backup/SKM_MHC_${who}_FaceMesh_preNeckTuck"; fi
  WR=""; [ -f $HD/wrap.npz ] && WR=$HD/wrap.npz
  T=output/retuck2/${who}.json; mkdir -p output/retuck2
  WRAP=$WR FACEREF=$FR BODYF=$BF WRAPGAP=0.006 .venv/Scripts/python.exe scratch/tuck_face.py $run $FF $FJ output/pilot/o10_pose.json $T > output/retuck2/${who}.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $FF $FJ $T "$BF" 2>&1 | grep -v Warn | cut -d: -f2-)
  if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then echo "$(date +%T) $who: FACE MOVED ($FM) -> not applied" >> $L; return; fi
  AP=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$T\"; BACKUP = \"$BK\"" | grep -c "saved True")
  echo "$(date +%T) $who: applied $AP | neck $(grep -E '^after pass' output/retuck2/${who}.log | tail -1 | cut -c1-70) |$FM" >> $L
}
.venv/Scripts/python.exe -c "import json;[print(r[0], r[1]) for r in json.load(open('output/officials_final/assignment.json'))]" | tr -d '\r' | while read O K; do do1 $O output/officials_final/${O}_$K; done
do1 G_OldManSuit output/newpeople/G_OldManSuit_Suit3P; do1 G_ElderTownsman output/newpeople/G_ElderTownsman_SuitVint; do1 G_Dashi output/newpeople/G_Dashi_SuitFormal
do1 G_FatMan output/newpeople/G_FatMan_Suit13; do1 G_VintageBusinessman output/newpeople/G_VintageBusinessman_Coat575
do1 K01 output/newpeople/K01_Kid; do1 K02 output/newpeople/K02_Kid; do1 K03 output/newpeople/K03_Kid
echo "$(date +%T) all done" >> $L
