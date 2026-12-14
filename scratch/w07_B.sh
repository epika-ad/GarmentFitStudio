#!/bin/bash
# w07_B.sh (14 Nov): W07's own dress refit FACING FORWARD (yaw 0; 12 Nov it was fitted backwards), new dark shami over it, neck +
# shami tuck, previews. No Unreal. Inputs from plan_w07_A.sh (input/women14), outputs output/women14.
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; I=input/women14; R=output/women14; mkdir -p $R
G=$(ls input/tripo_1111/b7ac38e3*/*.fbx); RUN=W07_Dress; HD=$R/W07_Shami
rm -rf "${R:?}/${RUN:?}" "${HD:?}"; mkdir -p $HD/textures
WEIGHT_SMOOTH_R=0.025 .venv/Scripts/python.exe scratch/hero_fit.py $G $I/W07_body.fbx $I/W07_face.fbx $R/$RUN $RUN "{\"garment_type\": \"dress\", \"cover\": \"neck:floor\", \"shoes\": \"yes\", \"ue_pose\": \"$I/idle_W07.json\"}" > $R/$RUN.log 2>&1
grep -q RESULT $R/$RUN.log || { echo "fit failed: $(tail -3 $R/$RUN.log)"; exit 1; }
.venv/Scripts/python.exe scratch/scarf_gen.py $I/W07_body.fbx $I/W07_face.fbx $R/$RUN $HD shami 55,49,45 > $HD/gen.log 2>&1
BODYF=$I/W07_body.fbx .venv/Scripts/python.exe scratch/wrap_skin.py $HD/wrap.npz $I/W07_face.fbx $HD/W07_Shami.fbx $HD/textures/W07_Shami_D.png > $HD/skin.log 2>&1
WRAP=$HD/wrap.npz WRAPGAP=0.012 GUARD_FEATHER=0.03 NECK_SOFT=1 SH_RMIN=0.045 SHGAP=0.010 SH_LOOKDOWN=0.05 SAVE_FIT=$R/${RUN}_tucked.npy BODYF=$I/W07_body.fbx .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN $I/W07_face.fbx $I/W07.json $I/idle_W07.json $R/${RUN}_tuck.json > $R/${RUN}_tuck.log 2>&1
FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $I/W07_face.fbx $I/W07.json $R/${RUN}_tuck.json $I/W07_body.fbx 2>&1 | grep -v Warn | cut -d: -f2-)
EXTRA=$HD/W07_Shami.fbx .venv/Scripts/python.exe scratch/hero_pose_view.py $I W07 $R/$RUN $R/${RUN}_tucked.npy $R/W07_idle.png > /dev/null 2>&1
.venv/Scripts/python.exe scratch/hero_pose_view.py $I W07 $R/$RUN $R/${RUN}_tucked.npy $R/W07_idle_noshami.png > /dev/null 2>&1
echo "W07: $(grep RESULT $R/$RUN.log | cut -c1-40) | $(grep 'align: cover' $R/$RUN.log | sed 's/.*align: //' | cut -c1-60) | $(grep -E 'G4 ' $R/$RUN.log | tr -s ' ' | cut -c1-140 | tr '\n' ' ') | shami $(tail -1 $HD/gen.log | cut -c1-120) | skin $(tail -1 $HD/skin.log | cut -c1-80) | neck $(grep -E '^after pass' $R/${RUN}_tuck.log | tail -1 | cut -c1-120) | $(grep 'wrap tuck' $R/${RUN}_tuck.log) | face moved:$FM"
