#!/bin/bash
# women_hair_B.sh [names] (14 Nov, user: "dont use shami use hair"): neck-only tucks (no shami head tuck) for the women, smoothed;
# previews of the dress + tucked face in the Unreal idle. Inputs input/women14 (plan_women_hair_A.sh / plan_w07_A.sh).
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; I=input/women14; R=output/women14
for C in ${*:-W01 W02 W06 W07}; do
  RUN=output/newpeople/${C}_Dress; [ $C = W07 ] && RUN=output/women14/W07_Dress
  TUCK_SMOOTH=25 TUCK_SMOOTH_STAGE=pre SH_LOOKDOWN=0.02 SH_TUCKDOWN=0.004 GUARD_FEATHER=0.03 NECK_SOFT=1 SAVE_FIT=$R/${C}_hair_tucked.npy BODYF=$I/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $RUN $I/${C}_face.fbx $I/$C.json $I/idle_$C.json $R/${C}_hair_tuck.json > $R/${C}_hair_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $I/${C}_face.fbx $I/$C.json $R/${C}_hair_tuck.json $I/${C}_body.fbx 2>&1 | grep -v Warn | cut -d: -f2-)
  .venv/Scripts/python.exe scratch/hero_pose_view.py $I $C $RUN $R/${C}_hair_tucked.npy $R/${C}_hair_idle.png > /dev/null 2>&1
  echo "$C: $(grep -E 'after re-tuck|^after pass' $R/${C}_hair_tuck.log | tail -1 | cut -c1-120) | wrap: $(grep -c 'wrap tuck' $R/${C}_hair_tuck.log) | face moved:$FM"
done
