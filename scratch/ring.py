import cv2, numpy as np, sys
SS = "C:/Users/user/Documents/Unreal Projects/MyProject2/Saved/Screenshots/WindowsEditor/"
ims = []
for a in (0, 45, 90, 135, 180, -135, -90, -45):
    i = cv2.imdecode(np.fromfile(SS + "nk_%d.png" % a, np.uint8), 1); h, w = i.shape[:2]
    i = i[int(h * 0.15):int(h * 0.85), int(w * 0.25):int(w * 0.75)]; ims.append(cv2.resize(i, (640, int(i.shape[0] * 640 / i.shape[1]))))
cv2.imencode(".png", np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])]))[1].tofile(sys.argv[1])
