#!/bin/bash
# head_check.sh Oxx: 5 settled head shots in Play (Play must run) -> output/officials_final/wrap_<Oxx>_play.png
O=$1; cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; SS="/c/Users/user/Documents/Unreal Projects/MyProject2/Saved/Screenshots/WindowsEditor"
shot(){ rm -f "$SS/$1.png"; timeout 120 bash $W/bridge.sh "$S/pl_cam.py" "KEY=\"${O}${SUF:-_MH}\"; BONE=\"head\"; DIST=50; SIDE=0; ZOFF=2; ZLOOK=0; FWD=1; YAWOFF=$2" > /dev/null && timeout 120 bash $W/bridge.sh $W/shot_settled.py "NAME=\"$1\"; FRAMES=90; MULT=1" > /dev/null; for i in $(seq 1 20); do [ -f "$SS/$1.png" ] && break; sleep 2; done; }
for a in 0 50 100 180 -100; do shot w_${O}_$a $a; done
.venv/Scripts/python.exe - "$O" <<'PY'
import sys, cv2, numpy as np
O = sys.argv[1]; SS = "C:/Users/user/Documents/Unreal Projects/MyProject2/Saved/Screenshots/WindowsEditor/"; ims = []
for a in (0, 50, 100, 180, -100):
    i = cv2.imdecode(np.fromfile(SS + "w_%s_%d.png" % (O, a), np.uint8), 1)
    if i is None: i = np.zeros((500, 400, 3), np.uint8)
    h, w = i.shape[:2]; i = i[:, int(w * 0.22):int(w * 0.78)]; ims.append(cv2.resize(i, (int(i.shape[1] * 500 / i.shape[0]), 500)))
cv2.imencode(".png", np.hstack(ims))[1].tofile("output/officials_final/wrap_%s_play.png" % O)
PY
