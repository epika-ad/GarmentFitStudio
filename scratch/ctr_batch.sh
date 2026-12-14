#!/bin/bash
# ctr_batch.sh <C> <garment dir> "<env>": two centred refits of a crowd outfit (neutral pose) + back-only tucks, for comparison:
#   <C>_TripoCtr  = collar centred + buried collar cloth out to skin + 4 mm (all cloth)
#   <C>_TripoCtr2 = collar centred only (original size)
C=$1; GD=$2; EV=$3; R=output/newpeople; O="{\"keep_shape\": true, \"garment_type\": \"auto\", \"shoes\": \"yes\", \"ue_pose\": \"output/pilot/idle_$C.json\"}"
COMMON="TUCK_SMOOTH=25 TUCK_SMOOTH_STAGE=pre SH_LOOKDOWN=0.02 SH_TUCKDOWN=0.004 GUARD_FEATHER=0.03 NECK_SOFT=1 WRAPGAP=0.006 BODYF=input/newpeople/${C}_body.fbx"
for V in Ctr Ctr2; do
  RUN=${C}_Tripo$V; X=""; [ $V = Ctr ] && X="COLLAR_HUG=0.004"
  env $EV $X COLLAR_CENTER=1 CHAR=$C FACEF=input/newpeople/${C}_face.fbx .venv/Scripts/python.exe scratch/pilot_np.py "$(ls $GD*/*.fbx)" $RUN "$O" > $R/$RUN.log 2>&1
  env $EV $COMMON TUCK_BACK_DEG=70 SAVE_FIT=$R/${RUN}_back70.npy .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN input/newpeople/${C}_face.fbx input/newpeople/${C}.json output/pilot/idle_${C}.json $R/${RUN}_back70.json > $R/${RUN}_back70.log 2>&1
  echo "$RUN: $(grep -h 'collar centre' $R/$RUN.log | cut -c1-120) | $(grep -h 'collar hug' $R/$RUN.log | cut -c1-70) | after tuck $(grep 'front untucked' $R/${RUN}_back70.log | grep -o "{.*}") | $(.venv/Scripts/python.exe scratch/face_moved.py $C $R/${RUN}_back70.json 2>&1 | grep -v Warn | tail -1 | cut -d: -f2)"
done
