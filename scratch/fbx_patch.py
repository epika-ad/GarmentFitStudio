"""fbx_patch.py (16 Nov): read a binary FBX written by garmentfit.io.fbx_write into the same N node tree, so a file can be
changed in one place (e.g. only the skin clusters) and written back with every other byte unchanged.
Only the property types fbx_write produces are supported (C I L D R S and f d i l arrays)."""
import struct, zlib
import numpy as np
from garmentfit.io.fbx_write import N, I32, I64, F64, Raw, write_nodes, _node

_ARR = {b"f": np.float32, b"d": np.float64, b"i": np.int32, b"l": np.int64}


def _props(buf, pos, n):
    out = []
    for _ in range(n):
        t = buf[pos:pos + 1]; pos += 1
        if t == b"C":
            out.append(bool(buf[pos])); pos += 1
        elif t == b"I":
            out.append(I32(struct.unpack_from("<i", buf, pos)[0])); pos += 4
        elif t == b"L":
            out.append(I64(struct.unpack_from("<q", buf, pos)[0])); pos += 8
        elif t == b"D":
            out.append(F64(struct.unpack_from("<d", buf, pos)[0])); pos += 8
        elif t in (b"S", b"R"):
            ln = struct.unpack_from("<I", buf, pos)[0]; pos += 4
            raw = bytes(buf[pos:pos + ln]); pos += ln
            out.append(Raw(raw) if t == b"R" else raw)
        elif t in _ARR:
            cnt, enc, ln = struct.unpack_from("<III", buf, pos); pos += 12
            raw = bytes(buf[pos:pos + ln]); pos += ln
            if enc == 1:
                raw = zlib.decompress(raw)
            out.append(np.frombuffer(raw, _ARR[t], cnt).copy())
        else:
            raise ValueError("FBX property type %r not supported" % t)
    return out, pos


def _read_node(buf, pos):
    end, nprop, plen, nlen = struct.unpack_from("<IIIB", buf, pos)
    if end == 0:
        return None, pos + 13
    name = bytes(buf[pos + 13:pos + 13 + nlen]).decode("ascii")
    p = pos + 13 + nlen
    props, p2 = _props(buf, p, nprop)
    assert p2 == p + plen, name
    n = N(name, *props)
    q = p2
    while q < end:
        k, q = _read_node(buf, q)
        if k is None:
            break
        n.kids.append(k)
    assert q == end, (name, q, end)
    return n, end


def read_nodes(path):
    buf = open(path, "rb").read()
    assert buf[:23] == b"Kaydara FBX Binary  \x00\x1a\x00"
    version = struct.unpack_from("<I", buf, 23)[0]
    pos = 27; top = []
    while True:
        n, pos = _read_node(buf, pos)
        if n is None:
            break
        top.append(n)
    return top, version


def find(top, name):
    return next(n for n in top if n.name == name)
