#!/bin/bash
# heroes_B.sh [names]: 14 Nov keep-shape refit of the heroes' own outfits on their current MetaHuman bodies (no Unreal), neck tuck, checks
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; W=../Handover_2026-11-10/work; I=input/heroes; R=output/heroes
NAMES="${*:-Luigj Isa Dom}"
for C in $NAMES; do
  case $C in
    Luigj) G=$W/mh_luigj/luigj_clothes.fbx; T='{"garment_type": "suit", "cover": "jaw:floor", "shoes": "yes"}'; E="WEIGHT_SMOOTH_R=0.025 HIDE_INNER_MATS=FS_Shirt COLLAR_HUG=0.004 COLLAR_HUG_SIGMA=0.03";;
    Isa)   G=$W/mh_isa/isa_clothes.fbx;     T='{"garment_type": "suit", "cover": "jaw:floor", "shoes": "yes"}'; E="WEIGHT_SMOOTH_R=0.025 COLLAR_HUG=0.004";;
    Dom)   G=$W/mh_dom/dom_cassock_noshoes.fbx; T='{"garment_type": "dress", "cover": "neck:floor", "shoes": "no"}'; E="HIDE_FEET=0.115 WEIGHT_SMOOTH_R=0.025 COLLAR_HUG=0.004";;
  esac
  RUN=${C}_Keep; rm -rf "${R:?}/${RUN:?}"
  T=${T%\}}", \"ue_pose\": \"$I/idle_$C.json\"}"
  env $E .venv/Scripts/python.exe scratch/hero_fit.py $G $I/${C}_body.fbx $I/${C}_face.fbx $R/$RUN $RUN "$T" > $R/$RUN.log 2>&1
  grep -q RESULT $R/$RUN.log || { echo "$C: fit failed $(tail -2 $R/$RUN.log)"; continue; }
  TE="TUCK_SMOOTH=25 TUCK_SMOOTH_STAGE=pre SH_LOOKDOWN=0.02 SH_TUCKDOWN=0.004"; [ $C = Isa ] && TE="TUCK_SMOOTH=25 TUCK_SMOOTH_STAGE=pre SH_TUCKDOWN=0.006 SH_RMIN=0.045 SHGAP=0.010 SH_LOOKDOWN=0.05"
  env $TE SAVE_FIT=$R/${RUN}_tucked.npy GUARD_FEATHER=0.03 NECK_SOFT=1 BODYF=$I/${C}_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN $I/${C}_face.fbx $I/$C.json $I/idle_$C.json $R/${RUN}_tuck.json > $R/${RUN}_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $I/${C}_face.fbx $I/$C.json $R/${RUN}_tuck.json $I/${C}_body.fbx 2>&1 | grep -v Warn | cut -d: -f2-)
  .venv/Scripts/python.exe scratch/hero_neck_view.py $I $C $R/$RUN $R/${RUN}_tucked.npy $R/${C}_neck.png > /dev/null 2>&1; .venv/Scripts/python.exe scratch/hero_pose_view.py $I $C $R/$RUN $R/${RUN}_tucked.npy $R/${C}_idle.png > /dev/null 2>&1
  echo "$C: $(grep RESULT $R/$RUN.log | cut -c1-40) | $(grep 'align: cover' $R/$RUN.log | sed 's/.*align: //' | cut -c1-60) | neck $(grep -E '^before|^after pass' $R/${RUN}_tuck.log | tail -1 | cut -c1-150) | face moved:$FM"
done
