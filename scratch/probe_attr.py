import ufbx, sys
s = ufbx.load_file("../GarmentFit/work/target_body.fbx"); nodes = s.nodes; n = nodes[int(sys.argv[2])]
v = getattr(n, sys.argv[1]); print(type(v).__name__)
