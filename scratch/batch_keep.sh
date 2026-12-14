#!/bin/bash
# batch_keep.sh id:name ... : keep-shape fits onto the officials' body into output/officials_tripo/<name>
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
eval $(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;f=Library().files('Officials (O06)');print('export BODY=\"%s\" FACE=\"%s\"'%(f['body'],f['face']))")
for item in "$@"; do id=${item%%:*}; name=${item#*:}; G=$(ls input/tripo_1111/$id*/*.fbx)
  sed "s#output/pilot/#output/officials_tripo/#" scratch/pilot.py > scratch/pilot_ot.py
  .venv/Scripts/python.exe scratch/pilot_ot.py "$G" "$name" '{"keep_shape": true, "ue_pose": "output/pilot/o10_pose.json"}' > output/officials_tripo/$name.log 2>&1
  echo "$name: $(grep RESULT output/officials_tripo/$name.log) | $(grep -E 'FAIL +(G1|G6|G7|P6|D1)' output/officials_tripo/$name.log | awk '{print $2, $NF-0}' | tr '\n' ';')"
  .venv/Scripts/python.exe scratch/tex_view.py output/officials_tripo/${name}_view.png output/officials_tripo/$name > /dev/null 2>&1
done
