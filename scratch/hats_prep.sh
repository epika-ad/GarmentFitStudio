#!/bin/bash
# hats_prep.sh: generate + skin + tuck (with face check) every official's head piece. Log output/officials_final/hats_prep.log
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/officials_final; L=$R/hats_prep.log
OB=$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;print(Library().files('Officials (O06)')['body'])")
for x in O09:NorthA:plis O20:NorthA:shall O26:NorthA:plis_small O28:NorthA:plis_big O03:NorthCape:plis_big O13:NorthCape:plis_small O17:NorthCape:shall O22:SouthB:tall O24:SouthB:fez O27:SouthB:tall O12:Tweed:fez O19:Historical:fez O25:Historical:fez O29:VintageB:fez; do
  o=${x%%:*}; r=${x#*:}; k=${r%%:*}; t=${r#*:}; D=$R/${o}_Hat
  .venv/Scripts/python.exe scratch/scarf_gen.py "$OB" output/faces/${o}_face.fbx $R/${o}_$k $D $t > /dev/null 2>&1
  .venv/Scripts/python.exe scratch/wrap_skin.py $D/wrap.npz output/faces/${o}_face.fbx $D/${o}_Hat.fbx "$D/textures/${o}_Hat_D.png" > /dev/null 2>&1
  FACEREF=1 WRAPGAP=0.008 WRAP=$D/wrap.npz .venv/Scripts/python.exe scratch/tuck_face.py $R/${o}_$k output/faces/${o}_face.fbx output/faces/${o}.json output/pilot/o10_pose.json $R/${o}_${k}_tuck.json > $R/${o}_hat_tuck.log 2>&1
  echo "$(date +%T) $o $t: $(ls $D/${o}_Hat.fbx 2>/dev/null | wc -l) fbx | $(grep -E '^wrap tuck' $R/${o}_hat_tuck.log) | $(.venv/Scripts/python.exe scratch/face_moved2.py output/faces/${o}_face.fbx output/faces/${o}.json $R/${o}_${k}_tuck.json 2>&1 | grep -v Warn | cut -d: -f2-)" >> $L
done
echo "$(date +%T) done" >> $L
