#!/bin/bash
# women_blend_B.sh [names] (14 Nov evening, step 2): neck-only tucks for the women's NEW blended faces (input/women14b: new face fbx +
# json; body + idle copied from input/women14), same settings as women_hair_B.sh; idle previews; face-moved check.
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; I=input/women14b; R=output/women14b; mkdir -p $R
for C in ${*:-W01 W02 W06 W07}; do
  cp -n input/women14/${C}_body.fbx input/women14/idle_${C}.json $I/ 2>/dev/null
  RUN=output/newpeople/${C}_Dress; [ $C = W07 ] && RUN=output/women14/W07_Dress
  TUCK_SMOOTH=25 TUCK_SMOOTH_STAGE=pre SH_LOOKDOWN=0.02 SH_TUCKDOWN=0.004 GUARD_FEATHER=0.03 NECK_SOFT=1 SAVE_FIT=$R/${C}_hair_tucked.npy BODYF=$I/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $RUN $I/${C}_face.fbx $I/$C.json $I/idle_$C.json $R/${C}_hair_tuck.json > $R/${C}_hair_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $I/${C}_face.fbx $I/$C.json $R/${C}_hair_tuck.json $I/${C}_body.fbx 2>&1 | grep -v Warn | cut -d: -f2-)
  .venv/Scripts/python.exe scratch/hero_pose_view.py $I $C $RUN $R/${C}_hair_tucked.npy $R/${C}_hair_idle.png > /dev/null 2>&1
  echo "$C: $(grep -E 'after re-tuck|^after pass' $R/${C}_hair_tuck.log | tail -1 | cut -c1-120) | wrap: $(grep -c 'wrap tuck' $R/${C}_hair_tuck.log) | face moved:$FM"
done
