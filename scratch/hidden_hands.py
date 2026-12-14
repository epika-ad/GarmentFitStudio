# hidden_hands.py <body.fbx> <fit_dir> <fit_name> (16 Nov): rebuild <fit>_body_hidden.fbx so only the hands (+ wrists), the neck and the
# upper chest near the midline stay visible; everything else under the clothes is removed (legs, feet, arms, shoulders, loose islands that
# floated beside the shins / shoulders on the check stage). Faces visible before AND in that region stay; hands always stay.
import sys, os, re, shutil, numpy as np, collections; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
from garmentfit.io.fbx_write import write_skinned_garment
bf, fd, fn = sys.argv[1:4]; hp = os.path.join(fd, fn + "_body_hidden.fbx"); bk = os.path.join(fd, fn + "_body_hidden_pre16.fbx")
if not os.path.exists(bk): shutil.copy(hp, bk)
b = load_body(bf); h = load_body(bk)
key = lambda v: tuple(np.round(v * 2000).astype(int))
idx = {key(v): i for i, v in enumerate(b.verts)}
hv = np.array([idx.get(key(v), -1) for v in h.verts]); assert (hv >= 0).mean() > 0.99, (hv >= 0).mean()
fset = {tuple(sorted(f)) for f in b.faces.tolist()}; vis0 = np.zeros(len(b.faces), bool)
fpos = {tuple(sorted(f)): i for i, f in enumerate(b.faces.tolist())}
for f in h.faces:
    t = tuple(sorted(hv[f].tolist()))
    if t in fpos: vis0[fpos[t]] = True
dom = np.array([b.bones[b.w_idx[i][np.argmax(b.w_val[i])]] for i in range(len(b.verts))])
bi = {n: i for i, n in enumerate(b.bones)}; P = lambda n: b.rest[bi[n]][:3, 3]
HAND = re.compile(r"^(hand|thumb|index|middle|ring|pinky)_.*_[lr]$|^hand_[lr]$")
ishand = np.array([bool(HAND.match(d)) for d in dom])
V = b.verts; wrist = np.zeros(len(V), bool)
for s in "lr":
    hpos = P("hand_" + s); wrist |= (np.char.startswith(dom.astype(str), "lowerarm") & (np.linalg.norm(V - hpos, axis=1) < 0.07))
nz = P("neck_01")[2]
neck = np.char.startswith(dom.astype(str), "neck") | np.char.startswith(dom.astype(str), "head")
chest = np.zeros(len(V), bool)   # 16 Nov: the only chest faces kept were a poke-through patch on GN09, none wanted
handf = (ishand | wrist)[b.faces].all(1)
keepf = handf | (vis0 & (neck | chest)[b.faces].all(1))
# drop small loose islands that do not touch a hand face
par = list(range(len(V)))
def fnd(a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a
for f in b.faces[keepf]:
    r0 = fnd(f[0])
    for x in f[1:]: par[fnd(x)] = r0
comp = collections.Counter(); hc = set()
for i in np.where(keepf)[0]:
    r_ = fnd(b.faces[i][0]); comp[r_] += 1
    if handf[i]: hc.add(r_)
small = {r_ for r_, c in comp.items() if c < 40 and r_ not in hc}
for i in np.where(keepf)[0]:
    if fnd(b.faces[i][0]) in small: keepf[i] = False
hidden = ~keepf
buv = b.uv if b.uv is not None else np.zeros((len(b.faces), 3, 2), np.float32); bmat = b.mat if b.mat is not None else np.zeros(len(b.faces), int)
write_skinned_garment(hp, b, b.verts, b.faces[~hidden], buv[~hidden], bmat[~hidden], b.material_names or ["Body"], b.w_idx, b.w_val, mesh_name=(b.mesh_name or "Body") + "_Hidden")
print("%s: visible before %d, now %d (hands %d, neck/chest %d, islands dropped %d)" % (fn, vis0.sum(), keepf.sum(), handf.sum(), (keepf & ~handf).sum(), len(small)))
