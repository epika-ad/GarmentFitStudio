import sys; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.core import qa
    b = worker.call("load_body", "../Handover_2026-11-10/work/mh_marigo/final_body.fbx"); bi = {n: i for i, n in enumerate(b.bones)}
    for s in (-35, 35):
        Dm = qa.fk(b, {"upperarm_l": (0, s, 0), "upperarm_r": (0, -s, 0)})
        for side in "lr":
            h = b.rest[bi["hand_" + side]][:3, 3]; h2 = Dm[bi["hand_" + side]][:3, :3] @ h + Dm[bi["hand_" + side]][:3, 3]
            print(s, side, "hand", h.round(3), "->", h2.round(3))
