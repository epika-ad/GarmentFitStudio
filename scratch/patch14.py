p = "garmentfit/io/fbx_read.py"; s = open(p, encoding="utf-8").read()
a = '''    mesh_world: np.ndarray = field(default_factory=lambda: np.eye(4))
    mesh_name: str = "Body"'''
b = '''    mesh_world: np.ndarray = field(default_factory=lambda: np.eye(4))
    mesh_name: str = "Body"
    uv: np.ndarray = None            # (m,3,2) per triangle corner
    mat: np.ndarray = None           # (m,) material slot per triangle
    material_names: list = field(default_factory=list)'''
assert a in s; s = s.replace(a, b)
a = '''    corners, _ = _triangulate(FA[:, 0], FA[:, 1])
    tri = vi[corners]

    # node hierarchy'''
b = '''    corners, src_poly = _triangulate(FA[:, 0], FA[:, 1])
    tri = vi[corners]
    buv = np.zeros((len(tri), 3, 2), np.float32)
    uvl = _k(mesh.vertex_uv)
    if uvl.exists:
        UVv = np.asarray(_k(uvl.values), dtype=np.float64).reshape(-1, 2); UIi = np.asarray(_k(uvl.indices), dtype=np.int64)
        buv = UVv[UIi[corners]].astype(np.float32)
    fmat = _k(mesh.face_material)
    bmat = (np.asarray(fmat, dtype=np.int64) if len(fmat) else np.zeros(len(FA), np.int64))[src_poly]
    mats = _k(mesh.materials)
    bmat_names = [_k(mats[k]).name for k in range(len(mats))] or ["Body"]

    # node hierarchy'''
assert a in s; s = s.replace(a, b)
a = '''    return Body(path, Vw, tri, bone_names, parents, rest, w_idx, w_val, axes, um, C, hier, bind, mesh_world_file, node.name)'''
b = '''    return Body(path, Vw, tri, bone_names, parents, rest, w_idx, w_val, axes, um, C, hier, bind, mesh_world_file, node.name,
                buv, bmat, bmat_names)'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s)
p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''        R.fbx = fbx
        step(0.78, "Checking the exported file")'''
b = '''        R.fbx = fbx
        if opt.keep_garment_shoes and det["shoes"] and body.uv is not None:
            bix = {n: i for i, n in enumerate(body.bones)}
            fb = [bix[n] for n in ("foot_l", "ball_l", "foot_r", "ball_r") if n in bix]
            fdom = (np.isin(body.w_idx, fb) * body.w_val).sum(1)
            hide = (fdom[body.faces] > 0.5).all(1)
            bf = os.path.join(out_dir, name + "_body_feet_hidden.fbx")
            write_skinned_garment(bf, body, body.verts, body.faces[~hide], body.uv[~hide], body.mat[~hide], body.material_names,
                                  body.w_idx, body.w_val, mesh_name=body.mesh_name + "_FeetHidden")
            R.textures["body_feet_hidden"] = bf
            say("body with the feet hidden under the shoes: %s (%d triangles removed)" % (os.path.basename(bf), int(hide.sum())))
        step(0.78, "Checking the exported file")'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
