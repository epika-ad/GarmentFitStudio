#!/bin/bash
# play_check.sh Oxx ... : (Play must be running) 4 settled shots per official -> output/officials_final/check_<Oxx>.png
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work
SS="/c/Users/user/Documents/Unreal Projects/MyProject2/Saved/Screenshots/WindowsEditor"
shot(){ rm -f "$SS/$1.png"; bash $W/bridge.sh "$S/pl_cam.py" "KEY=\"$2${SUF-_MH}\"; BONE=\"$3\"; DIST=$4; SIDE=0; ZOFF=$5; ZLOOK=0; FWD=1; YAWOFF=$6" > /dev/null && bash $W/bridge.sh $W/shot_settled.py "NAME=\"$1\"; FRAMES=90; MULT=1" > /dev/null; for i in $(seq 1 20); do [ -f "$SS/$1.png" ] && break; sleep 2; done; }
for O in "$@"; do
  shot c_${O}_full $O spine_03 150 0 0; shot c_${O}_nf $O neck_01 34 3 0; shot c_${O}_nb $O neck_01 34 3 180; shot c_${O}_nq $O neck_01 34 3 135
  .venv/Scripts/python.exe - "$O" <<'PY'
import sys, cv2, numpy as np
O = sys.argv[1]; SS = "C:/Users/user/Documents/Unreal Projects/MyProject2/Saved/Screenshots/WindowsEditor/"
ims = []
for k in ("full", "nf", "nb", "nq"):
    i = cv2.imdecode(np.fromfile(SS + "c_%s_%s.png" % (O, k), np.uint8), 1)
    if i is None: i = np.zeros((600, 600, 3), np.uint8)
    h, w = i.shape[:2]; i = i[:, int(w * 0.2):int(w * 0.8)] if k == "full" else i[int(h * 0.1):int(h * 0.9), int(w * 0.25):int(w * 0.75)]
    ims.append(cv2.resize(i, (int(i.shape[1] * 420 / i.shape[0]), 420)))
im = np.hstack(ims); cv2.putText(im, O, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imencode(".png", im)[1].tofile("output/officials_final/check_%s.png" % O)
PY
  echo "checked $O"
done
