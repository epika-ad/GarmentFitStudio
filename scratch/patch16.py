p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''    auto_retry: bool = True
    renders: bool = True'''
b = '''    auto_retry: bool = True
    renders: bool = True
    watermark: bool = False          # trial: "TRIAL" on every check render
    export: bool = True              # trial with no exports left: fit and check, but keep no files'''
assert a in s; s = s.replace(a, b)
a = '''    def save(key, img):
        p = os.path.join(cdir, "%s.png" % key)'''
b = '''    def save(key, img):
        if watermark:
            h, w = img.shape[:2]
            ov = img.copy()
            for y in range(80, h, 220):
                cv2.putText(ov, "GarmentFit Studio TRIAL", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        p = os.path.join(cdir, "%s.png" % key)'''
assert a in s; s = s.replace(a, b)
s = s.replace("def render_checks(out_dir, name, body, best, F, uv, g, skin, textures):", "def render_checks(out_dir, name, body, best, F, uv, g, skin, textures, watermark=False):")
s = s.replace("R.renders = render_checks(out_dir, name, body, best, F, uv, g, skin, R.textures)", "R.renders = render_checks(out_dir, name, body, best, F, uv, g, skin, R.textures, watermark=opt.watermark)")
a = '''        R.passed = sum(gt["ok"] for gt in R.gates); R.total = len(R.gates); R.ok = R.passed == R.total'''
b = '''        if not opt.export:
            import shutil
            for f_ in [R.fbx] + [v for v in R.textures.values()]:
                try:
                    os.remove(f_)
                except OSError:
                    pass
            shutil.rmtree(tex_dir, ignore_errors=True)
            R.fbx = ""; R.textures = {}
            say("Trial: no exports left, so the FBX and textures were not kept. Enter a licence key to export.")
        R.passed = sum(gt["ok"] for gt in R.gates); R.total = len(R.gates); R.ok = R.passed == R.total'''
assert a in s; s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s); print("ok")
