import ufbx, glob, numpy as np, sys
for f in sorted(glob.glob("testdata/unpacked/*/*/*.fbx") + glob.glob("testdata/unpacked/*/*.fbx")) + ["C:/Users/user/Documents/CharacterFix/work/collars/face_O06.fbx"]:
    s = ufbx.load_file(f); st = s.settings
    ms = s.meshes; info = []
    for m in ms:
        V = np.asarray(m.vertices); sds = m.skin_deformers
        info.append((m.name[:20], len(V), m.num_faces, len(sds), m.vertex_uv.exists))
    nb = len(s.bones)
    print("%-70s axes %d %d %d unit %.3f bones %d %s" % (f[-70:], st.axes.right, st.axes.up, st.axes.front, st.unit_meters, nb, info), flush=True)
    insts = []
    for m in ms:
        for inst in m.instances:
            g = inst.geometry_to_world; insts.append((round(g.c3.x,2), round(g.c3.y,2), round(g.c3.z,2), round(g.c0.x,3)))
    print("   instances", insts[:3], flush=True)
