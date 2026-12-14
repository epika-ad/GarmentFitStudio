import sys, glob; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import find_textures
for f in sys.argv[1:]: print(find_textures(f))
