#!/bin/bash
# capehug.sh <Oxx> (15 Nov, user: "some necks are not good"): the NorthCape cape officials (O03, O13, O17) showed a jagged line where the
# neck crosses the shirt's collar band (open collar, so neither a neck tuck nor no tuck hid it). Refit the same Tripo cape with the user's
# 14 Nov "widen collar only" exception (COLLAR_HUG=0.004: only cloth inside the neck moves out to skin + 4 mm), then a shoulder-only tuck.
# 15 Nov later: + COLLAR_TIP_SHRINK (the collar top flaps showed as white tips by the jaw) and the SH_MINHIT=0.06 throat guard.
# Offline only: output/capehug/<Oxx>_NorthCapeHug + <Oxx>_tuck.json. Original fit + Unreal assets untouched.
OFF=$1; cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=${OUTROOT:-output/capehug}; NAME=${OFF}_NorthCapeHug
OB=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().files('Officials (O06)')['body'])" | tr -d '\r')
G=$(ls input/tripo_1111/c8b9b0e8*/*.fbx)
OUTROOT=$R COLLAR_TIP_SHRINK=${COLLAR_TIP_SHRINK:-0.035} COLLAR_HUG=0.004 FACEF="output/faces/${OFF}_face.fbx" .venv/Scripts/python.exe scratch/pilot_capehug.py "$G" "$NAME" '{"keep_shape": true, "ue_pose": "output/pilot/o10_pose.json"}' > $R/$NAME.log 2>&1
grep -q "RESULT" $R/$NAME.log || { echo "$OFF: fit failed"; tail -5 $R/$NAME.log; exit 1; }
WR=""; [ -f output/officials_final/${OFF}_Hat/wrap.npz ] && WR=output/officials_final/${OFF}_Hat/wrap.npz
SH_MINHIT=0.06 NO_NECK_TUCK=1 GUARD_FEATHER=0.03 WRAP=$WR FACEREF=1 BODYF="$OB" WRAPGAP=0.006 .venv/Scripts/python.exe scratch/tuck_face.py $R/$NAME output/faces/${OFF}_face.fbx output/faces/${OFF}.json output/pilot/o10_pose.json $R/${OFF}_tuck.json > $R/${OFF}_tuck.log 2>&1
FM=$(.venv/Scripts/python.exe scratch/face_moved2.py output/faces/${OFF}_face.fbx output/faces/${OFF}.json $R/${OFF}_tuck.json "$OB" 2>&1 | grep -v Warn | cut -d: -f2-)
echo "$OFF: $(grep -i "collar hug\|collar_hug" $R/$NAME.log | tail -1 | cut -c1-120) | before $(grep '^before' $R/${OFF}_tuck.log | cut -c1-110) | face moved:$FM"
