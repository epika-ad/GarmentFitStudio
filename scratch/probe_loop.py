import ufbx, sys
s = ufbx.load_file("../GarmentFit/work/target_body.fbx"); nodes = s.nodes
mode = sys.argv[1]
keep = []
for i in range(len(nodes)):
    n = nodes[i]
    if mode == "keep": keep.append(n)
    x = n.name; y = n.parent
print("ok", mode, len(nodes))
