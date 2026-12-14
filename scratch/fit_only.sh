#!/bin/bash
# fit_only.sh id:name ... into output/officials_tripo (renders only, no Unreal)
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
eval $(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'.');from garmentfit.library import Library;f=Library().files('Officials (O06)');print('export BODY=\"%s\" FACE=\"%s\"'%(f['body'],f['face']))")
sed "s#output/pilot/#output/officials_tripo/#" scratch/pilot.py > scratch/pilot_ot.py
for item in "$@"; do id=${item%%:*}; name=${item#*:}; G=$(ls input/tripo_1111/$id*/*.fbx)
  DEF='{"keep_shape": true, "ue_pose": "output/pilot/o10_pose.json"}'; .venv/Scripts/python.exe scratch/pilot_ot.py "$G" "$name" "${OPTS:-$DEF}" > output/officials_tripo/$name.log 2>&1
  echo "$name: $(grep -o 'sleeves turned.*' output/officials_tripo/$name.log | cut -c1-200)"
  .venv/Scripts/python.exe scratch/tex_view.py output/officials_tripo/${name}_view.png output/officials_tripo/$name > /dev/null 2>&1
done
