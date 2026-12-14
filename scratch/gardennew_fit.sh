#!/bin/bash
# gardennew_fit.sh (16 Nov night; user: "populate [the garden] with some women and more ordinary people (alot of poor people and traditional
# clothing people)", "ready made ones, maybe just change the colors a little bit (a lil darker or more open)", "like 10 more people"):
# fit the 10 unused ready-made outfits onto existing bodies (keep shape, collar centred, size as brought), neck tuck (heroes settings),
# face-moved check, colour variant (texture a little darker / lighter). Offline only -> output/gardennew/<NAME>_Fit (+ _tuck.json).
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/gardennew; mkdir -p $R; L=$R/fit.log
TABLE="GN01|O11|input/tripo_1111/3d43c084|1.00|officials
GN02|N_Sulo_11|input/tripo_1111/b859f4fa|0.88|newpeople
GN03|N_SK_Zyrtar2|input/tripo_1111/52df9f88|1.00|newpeople
GN04|N_Malo_41|input/tripo_1111/dc2fe8f9|1.00|newpeople
GN05|O20|input/tripo_1112/d08d43a9|1.00|officials
GN06|N_SK_Hoxha|input/tripo_1112/cdc041b6|1.00|newpeople
GN07|N_SK_Zyrtar3_Fixed|input/tripo_1111/51e7d985|1.00|newpeople
GN08|N_SK_Businessman|input/tripo_1111/402de04d|1.00|newpeople
GN09|N_Tixhe_21|input/tripo_1113/59096574|1.00|newpeople_w
GN10|N_Tixhe_31|input/tripo_1113/59096574|0.80|newpeople_w"
echo "$(date +%T) start" >> $L
while IFS='|' read -r NAME C GD BR SRC; do
  [ -z "$NAME" ] && continue
  if [ $SRC = officials ]; then BF="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFit/work/target_body.fbx"; FF=output/faces/${C}_face.fbx; FJ=output/faces/$C.json; PF=output/pilot/o10_pose.json
  else BF=input/newpeople/${C}_body.fbx; FF=input/newpeople/${C}_face.fbx; FJ=input/newpeople/$C.json; PF=output/pilot/idle_$C.json; [ -f $PF ] || PF=output/pilot/o10_pose.json; fi
  RUN=${NAME}_Fit; O="{\"keep_shape\": true, \"garment_type\": \"auto\", \"shoes\": \"yes\", \"ue_pose\": \"$PF\"}"
  [ $SRC = newpeople_w ] && O="{\"keep_shape\": true, \"garment_type\": \"dress\", \"cover\": \"neck:floor\", \"shoes\": \"yes\", \"ue_pose\": \"$PF\"}"
  COLLAR_CENTER=1 NECK_SOFT=1 WEIGHT_SMOOTH_R=0.025 .venv/Scripts/python.exe scratch/hero_fit.py "$(ls $GD*/*.fbx)" "$BF" "$FF" $R/$RUN $RUN "$O" > $R/$RUN.log 2>&1
  grep -q RESULT $R/$RUN.log || { echo "$(date +%T) $NAME: fit failed $(tail -1 $R/$RUN.log | cut -c1-120)" >> $L; continue; }
  TUCK_SMOOTH=25 TUCK_SMOOTH_STAGE=pre SH_LOOKDOWN=0.02 SH_TUCKDOWN=0.004 GUARD_FEATHER=0.03 NECK_SOFT=1 TUCK_BACK_DEG=70 BODYF="$BF" .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN $FF $FJ $PF $R/${RUN}_tuck.json > $R/${RUN}_tuck.log 2>&1
  FM=$(.venv/Scripts/python.exe scratch/face_moved2.py $FF $FJ $R/${RUN}_tuck.json "$BF" 2>&1 | grep -v Warn | cut -d: -f2-)
  if [ "$BR" != "1.00" ]; then for t in $R/$RUN/textures/*_D.png; do .venv/Scripts/python.exe -c "import cv2, numpy as np; im=cv2.imread(r'$t'); cv2.imwrite(r'$t', np.clip(im.astype(np.float32)*$BR,0,255).astype(np.uint8))"; done; fi
  echo "$(date +%T) $NAME ($C, $GD, colour x$BR): $(grep -h 'collar centre' $R/$RUN.log | cut -c1-80) | neck $(grep -E 'front untucked|^after re-tuck|^after pass' $R/${RUN}_tuck.log | tail -1 | grep -o "'unreal idle': ([0-9, ]*)") | face moved:$FM" >> $L
done <<< "$TABLE"
echo "$(date +%T) done" >> $L
