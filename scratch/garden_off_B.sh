#!/bin/bash
# garden_off_B.sh <GOxx:Oxx ...> (14 Nov late): neck tucks for the garden officials' NEW faces under their official's suit, with the
# officials' final settings (plan_necks2.sh: GUARD_FEATHER 0.03, NECK_SOFT, FACEREF, shared officials body, o10 pose; no hat wrap: hats off).
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; I=input/gardenoff; R=output/gardenoff; mkdir -p $R
OB=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().files('Officials (O06)')['body'])" | tr -d '\r')
for pair in "$@"; do
  GO=${pair%%:*}; O=${pair##*:}
  K=$(.venv/Scripts/python.exe -c "import json;print([r[1] for r in json.load(open('output/officials_final/assignment.json')) if r[0]=='$O'][0])" | tr -d '\r'); RUN=output/officials_final/${O}_$K
  GUARD_FEATHER=0.03 NECK_SOFT=1 FACEREF=1 BODYF="$OB" WRAPGAP=0.006 .venv/Scripts/python.exe scratch/tuck_face.py $RUN $I/${GO}_face.fbx $I/$GO.json output/pilot/o10_pose.json $R/${GO}_tuck.json > $R/${GO}_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $I/${GO}_face.fbx $I/$GO.json $R/${GO}_tuck.json "$OB" 2>&1 | grep -v Warn | cut -d: -f2-)
  if [ ! -f $R/${GO}_tuck.json ]; then echo "$GO: NO TUCK ($(tail -1 $R/${GO}_tuck.log | cut -c1-100))"; continue; fi
  if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then mv $R/${GO}_tuck.json $R/${GO}_tuck.json.facemoved; echo "$GO: FACE MOVED ($FM) -> not applied"; continue; fi
  echo "$GO ($O $K): $(grep -E '^after pass|after re-tuck' $R/${GO}_tuck.log | tail -1 | cut -c1-100) | face moved:$FM"
done
