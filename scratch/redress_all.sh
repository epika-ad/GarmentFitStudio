#!/bin/bash
# redress_all.sh: every official in assignment.json refitted with the 12 Nov method (sleeves on the joints, twist weights, cut edges
# hidden, idle poke mask); folk outfits keep their ORIGINAL colours (variant forced to 0); wrap wearers keep their wrap tuck.
# Editor restarted every 7 imports. Log: output/officials_final/redress.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/officials_final/redress.log; W=/c/Users/user/Documents/CharacterFix/work
n=0
.venv/Scripts/python.exe -c "import json;[print(*r) for r in json.load(open('output/officials_final/assignment.json'))]" | tr -d '\r' | while read OFF KEY ID FAM VAR; do
  [ -n "$SKIP" ] && [ "$OFF" = "$SKIP" ] && continue
  [ "$FAM" = "folk" ] && VAR=0
  WR=""; [ -f output/officials_final/${OFF}_Wrap/wrap.npz ] && WR=output/officials_final/${OFF}_Wrap/wrap.npz
  echo "$(date +%T) $(WRAP=$WR bash scratch/dress_one.sh $OFF $KEY $ID $FAM $VAR 2>&1 | tail -1 | cut -c1-140)" >> $L
  echo "$(date +%T)   idle: $(.venv/Scripts/python.exe scratch/idle_poke.py output/officials_final/${OFF}_${KEY} 2>&1 | grep -E 'forearm|neck/torso|legs' | tr -s ' ' | tr '\n' ' ')" >> $L
  n=$((n + 1)); if [ $((n % 7)) = 0 ]; then echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L; fi
done
echo "$(date +%T) done" >> $L
# room men (5) in the good suits, then the 4 women and 3 boys with their outfits (same method)
O='{"keep_shape": true, "garment_type": "auto", "shoes": "yes", "ue_pose": "output/pilot/o10_pose.json"}'
for pair in "G_OldManSuit:tripo_1112/4e4ef430:Suit3P" "G_ElderTownsman:tripo_1112/1fd74a0a:SuitVint" "G_FatMan:tripo_1111/13bf92d3:Suit13" "G_VintageBusinessman:tripo_1111/575bbfcb:Coat575" "K01:tripo_1111/d969e455:Kid" "K02:tripo_1111/d969e455:Kid" "K03:tripo_1111/d969e455:Kid"; do C=${pair%%:*}; r=${pair#*:}; d=${r%%:*}; k=${r#*:}
  V=0; [ "$C" = K02 ] && V=1; [ "$C" = K03 ] && V=2
  echo "$(date +%T) $(bash scratch/np_dress.sh $C "$(ls input/$d*/*.fbx)" ${C}_$k "$O" $V suit | cut -c1-60) | $(.venv/Scripts/python.exe scratch/face_moved.py $C output/newpeople/${C}_${k}_tuck.json 2>&1 | grep -v Warn)" >> $L
done
echo "$(date +%T) restart: $(bash $W/ue_kill_relaunch.sh | tail -1)" >> $L
echo "$(date +%T) all done" >> $L
