# GarmentFit Studio

**Dress any 3D character in minutes.** GarmentFit Studio takes clothes made by AI tools or tailoring software and fits them onto
rigged characters (MetaHumans and other Unreal Engine 5 skeletons). The result is a skinned FBX that moves correctly with the body,
plus a hidden-body mask, ready for Unreal Engine. It was built for *Vlora 1912*, a VR history game with a crowd of 100+ characters
in period clothing, and is released as open source under the MIT licence.

![GarmentFit Studio demo](docs/demo.gif)

## How the pipeline fits together

```mermaid
flowchart LR
    A["Image generator<br/>(reference picture of the garment)"] --> B["Tripo / Meshy<br/>(picture to 3D garment)"]
    M["Marvelous Designer<br/>(tailored pattern garments)"] --> F
    B --> F["GarmentFit Studio<br/>fit, skin weights, 16 quality gates,<br/>hidden body, check pictures"]
    BL["Blender (headless)<br/>headwear, scarves, hair under hats"] --> F
    F --> U["Unreal Engine 5<br/>skinned FBX, materials,<br/>attached to the MetaHuman Blueprint"]
    C["Claude Code<br/>(AI assistant)"] -. "MCP tools: run fits,<br/>read check pictures, import" .-> F
    C -. "editor scripts" .-> U
```

1. **Image generator:** you make a reference picture of the garment (any image model).
2. **Tripo or Meshy:** turns the picture into a 3D garment. For exact tailoring, **Marvelous Designer** garments work too.
3. **GarmentFit Studio** (this repository):
   - places the garment on the character without reshaping it
   - transfers skin weights
   - hides the body under the cloth
   - checks the result with 16 quality gates and check pictures in several poses
4. **Blender**, run headless by the scripts in `scratch/`: builds pieces such as scarves, hats and hair that sits under a hat.
5. **Unreal Engine 5:** *Send to Unreal* imports the meshes onto the character's skeleton, builds the materials and attaches
   the result to the character's Blueprint.
6. **Claude Code** can drive the whole thing. The repository ships an MCP server (`gfit mcp`), so an AI assistant can run fits,
   look at the check pictures, retry with other settings and import into Unreal. Every job it runs shows up in the app.

## Demo

- `docs/demo.gif`: the flow above, step by step (screens from the app and results from the game).
- `docs/hands_before_after.gif`: one of the automatic fixes. A crowd animation where the hands went into the clothes (left)
  and the corrected one (right).
- `docs/screenshots/`: full-size screenshots of every page.

## Installation

You need:

- **Windows 10 or 11**, 64-bit
- **Python 3.12**, 64-bit, from [python.org](https://www.python.org/downloads/)
- **Optional:** Unreal Engine 5.x for *Send to Unreal*, Blender 4.x or 5.x for the `scratch/` tools, Claude Code for AI driving

Steps:

```powershell
git clone https://github.com/epika-ad/GarmentFitStudio.git
cd GarmentFitStudio
powershell -ExecutionPolicy Bypass -File setup_pc.ps1
```

`setup_pc.ps1` does three things:
- creates `.venv`
- installs the pinned packages from `requirements-lock.txt`
- runs the fast tests

Then start the app or the command line:

```powershell
.venv\Scripts\python.exe -m garmentfit.app.main
.venv\Scripts\python.exe -m garmentfit.cli --help
```

To build a standalone `GarmentFitStudio.exe`, run `powershell -File build_exe.ps1`.

**First run:**
- Open **Characters** and add your character: its body FBX, face FBX and Unreal paths.
- Open **Settings** and point it at your Unreal project.
- Then drop a garment on **Quick fit**.

**Using it with Claude Code:** start `claude` in the repository folder. `.mcp.json` registers the GarmentFit tools, and Claude asks
you once to approve the `garmentfit` server.

## Licence

MIT. See `LICENSE`. Third-party packages keep their own licences (`THIRD_PARTY_NOTICES.txt`).

---

# User guide
GarmentFit Studio fits clothing onto rigged characters (MetaHumans and other UE5-skeleton bodies) and writes skinned FBX files
ready for Unreal Engine. It runs offline on Windows and needs no Blender.

## Version 2: the app (11 Nov 2026)

Start it with `dist\GarmentFitStudio\GarmentFitStudio.exe` (or the **GarmentFit Studio** shortcut). It has every tool in one window:

| Tool | What it does |
|---|---|
| **Fit AI garment** | Meshy, Tripo and similar garments (any pose, no body inside) onto a character, with 16 quality gates, a hidden body and textures for Unreal. |
| **CC outfit** | Character Creator clothes onto a MetaHuman, keeping the exact tailoring. Reproduces Luigj's approved outfit to 0.0 mm. |
| **Hat** | Qeleshe, fez, caps and women's hats: uniform scale only, seated on the hat line or kept exactly as on the source head. |
| **Rigid shoes** | Re-fits a fit result's shoes as stiff pieces on each foot and lowers the hem into the shoe (Dom's cassock). |
| **Hidden body** | One body mask (trimmed FBX + MetaHuman mask PNG) for every piece a character wears. |
| **Jobs** | Every run, queued or finished, with its log, gates and pictures. Jobs run in their own processes, so Cancel always works. |
| **3D viewer** | Orbit around body, face and clothes; test poses (sit, arms forward, walk, head turns) with real skinning; a clearance heat map (red = cloth inside the skin); screenshots. Drop any FBX, OBJ or GLB onto it. |
| **Characters** | The shared library: each character's body, face, hair and Character Creator files, plus their Unreal body mesh, Blueprint and import folder. |
| **Settings** | Output folder, jobs at the same time, Unreal project and editor, licence. |

**Quick fit** (the first page) is the fast way:

1. Drop a garment.
2. Click who wears it (one or more characters).
3. Press **Fit**.

It picks the tool and recipe from the file:

| File | Tool | Recipe |
|---|---|---|
| Character Creator export | CC outfit | Tailored suit (Luigj recipe) |
| Object under 50 cm tall | Hat | Seat on the hat line |
| Anything else | Fit AI garment | Default |

You can change either before pressing **Fit**. The other pages are the advanced mode.

**Claude Code** can drive the app:

- The **Claude Code** button (bottom left) opens `claude` in a terminal at the repository.
- **Ask Claude Code** on any result opens it with that result, its failed checks and its folder as the first message.
- `.mcp.json` in the repository registers the GarmentFit MCP server (`gfit.exe mcp`), so `claude` started in the repo can use these tools:
  - **Running fits:** `characters`, `describe`, `recipes`, `quick_fit`, `fit_ai_garment`, `cc_outfit`, `hat`, `rigid_shoes`, `hidden_body`.
  - **Checking results:** `job_pictures` (the check pictures as images), `history`.
  - **Handing results back:** `unreal_import`, `show_in_app`.
- Jobs that Claude runs appear in the app's **Jobs** list.
- The first time, Claude Code asks you to approve the project's `garmentfit` server.

How to use the advanced pages:

1. Choose a **Character**. The body, face and other files fill in by themselves.
2. Choose a **Recipe**: the settings that worked before, such as *Tailored suit (Luigj recipe)* or *Cassock / long robe (Dom recipe)*. **Save recipe…** shares your own.
3. Choose the garment and press **Run** (Ctrl+Enter). **Run for several characters…** queues the same job for each character you tick.
4. Check the pictures and gates. Then use **Open in 3D**, or **Send to Unreal**. Send to Unreal imports the meshes onto the character's
   skeleton, builds materials from the textures, and can attach the meshes to the character's Blueprint.

Sharing between computers:

- `characters.json` and `presets.json` sit next to the app in the repository, so syncing Diversion shares the characters and recipes.
  Paths inside the repository are stored relative, so they work on any drive.
- `dist/GarmentFitStudio/` is the built app. Sync it, or rebuild it with `build_exe.ps1` (below).
- **Send to Unreal** works three ways:
  - With the editor open, turn on *Edit > Project Settings > Plugins > Python > Enable Remote Execution*, then press **Send to the running editor**.
  - **Copy command** puts `py "<job>/ue_import.py"` on the clipboard. Paste it into the Output Log with **Cmd** selected.
  - **Open Unreal and import** starts the editor with the script.

Command line: `gfit.exe` sits next to the app and has every tool with the same options, plus `--character` and `--recipe`:

```bash
gfit transfer --character "Luigj Gurakuqi" --recipe "Tailored suit (Luigj recipe)" --out results
gfit fit --character "Dom Kacorri" --garment cassock.fbx --recipe "Cassock / long robe (Dom recipe)" --out results
gfit hat --character "Isa Boletini" --hat isa.fbx --hat-mats tripo_mat_d5f47c0f --mode transfer --source-head isa.fbx --source-head-mats Std_Skin_Head --out results
gfit characters
gfit transfer --help
```

Build the exe (needs the `.venv` from `setup_pc.ps1`; takes a few minutes):

```bash
powershell -ExecutionPolicy Bypass -File Tools\GarmentFitStudio\build_exe.ps1 -Shortcut
```

In code, every tool is declared once in `garmentfit/ops/__init__.py` (parameters plus run function). The app's forms, the command line and
the job runner are all built from that. `scratch/cc_to_mh_outfit.py`, `mh_mask.py` and `pc_reshoe.py` are now thin wrappers around
`garmentfit/ops/`. They take the same arguments and give the same results; the originals are kept as `*_v1.py`.

---

## Version 1 notes

GarmentFit Studio fits AI-generated clothing (Meshy, Tripo and similar: FBX, GLB, OBJ) onto a rigged character, such as a
MetaHuman or a UE5 Mannequin-style skeleton. It writes a skinned FBX ready for Unreal Engine and checks the result
against fixed quality gates.

It runs offline on Windows and needs no Blender.

## What you get

For each garment, the output folder contains these files:

| File | What it is |
|---|---|
| `<name>.fbx` | The garment, skinned to your body's skeleton (same bone names, bind pose, units and axes). |
| `textures/<name>_D/_N/_R/_M.png` | Base colour, normal (green flipped for Unreal), roughness and metallic maps. |
| `<name>_body_hidden.fbx` | Your body with the skin under the clothes removed, so it can't poke through. |
| `<name>_body_mask.png` | The same thing as a MetaHuman mask (white = keep). Put it in the outfit's **Body Hidden Face Map Texture**. |
| `report.html`, `report.json` | Every quality gate with its value and limit. |
| `check/*.png` | Check pictures: rest pose, neck close-up, arms forward, sitting. |
| `run.log` | Everything the fit did. |

## Using the app

1. Choose the garment, the body FBX (with skeleton), and optionally the face FBX. The face mesh lets the app fit collars
   around the real neck.
2. Choose an output folder and press **Fit garment**.
3. Check the gates table and the check pictures. **Open report** shows everything on one page.

Defaults work for most garments. The app detects the garment type: suit, top, dress, trousers, or a full character
with a head.

| Option | When to change it |
|---|---|
| Garment type / Coverage | When the detection is wrong, for example a long coat taken for a dress. |
| Margin | Raise it if the cloth sits too tight. |
| Slim | Lower it if the garment looks baggy. |
| Keep the garment's shoes | Turn off to drop the shoes and keep the body's own feet. |
| Hide the body under the clothes | On by default. Turn off to get the full body. |
| Collar | `auto` lowers collars taller than 8 cm and pushes the collar out where the neck would come through. `keep` leaves it untouched. |

## Command line

```bash
garmentfit --garment suit.fbx --body body.fbx --face face.fbx --out results/
garmentfit --batch garments/ --body body.fbx --out results/
```

The command exits with 0 when every gate passes, 1 when some fail, and 2 on an input error. `results/summary.json` lists every
garment. Run `garmentfit --help` for all options.

## Quality gates

| Gate | Check | Limit |
|---|---|---|
| G1 | Body through the cloth at rest (visible skin) | ≤ 0.02 % of vertices |
| G2 | Body through the cloth: arms forward, stride, sit | < 0.5 % each |
| G3 | Body through the cloth, arms up | < 4 % |
| G4 | Skin left uncovered: torso, legs, sleeves | < 0.2 / 0.2 / 0.5 % |
| G5 | Edges stretched over 1.5× | < 3 % |
| G6 | Slivers | 0 |
| G7 | Neck through the collar, at rest and in head poses | 0 / ≤ 0.1 % |
| G8 | Collar top above neck_01 | ≤ 8 cm |
| G9 | Valid skin weights | 100 % |
| G11 | Exported FBX reads back identically | < 1 mm |
| G12 | Run time | < 300 s |

`testdata/RECORD.md` holds the results of the 12-garment test suite for this version.

## Licence

GarmentFit Studio is open source under the MIT licence (see `LICENSE`). There are no keys, trials or export limits.

## For developers

On a new computer, one command sets up both GarmentFit tools (needs 64-bit Python 3.12) and runs the fast tests:

```bash
powershell -ExecutionPolicy Bypass -File Tools\GarmentFitStudio\setup_pc.ps1
```

`requirements-lock.txt` pins every package to the versions tested on 10 Nov 2026. By hand:

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests -q -m "not slow"
.venv\Scripts\python -m pytest tests -q
```

Without `-m "not slow"`, pytest also runs the full fits, which take a few minutes. `tools/` holds vendor tools such as
`keygen.py`. They are never shipped.

## Hat fitter (10 Nov 2026)

`python -m garmentfit.hatcli` fits a hat (qeleshe, fez, cap, women's hats, headscarf) onto a MetaHuman head.

```bash
.venv\Scripts\python.exe -m garmentfit.hatcli --hat hat.fbx --face mh_face.fbx --body mh_body.fbx --out hat_fit.fbx
```

- **Uniform scale only.** The hat is never squashed. It is sized to the skull contour at the hat line.
- **Seated on the hat line.** That is about 9 cm below the crown at the forehead and 11 cm at the back of the skull, never on the neck. It is then lifted until no scalp point (and no hair point with `--hair`) comes through the felt. It works for hollow shells, open domes and solid AI caps.
- **Skinned 100 % to `head`.**
- **Transfer mode.** For a hat that came on another head, for example a Character Creator model, pass `--source-head <file> --source-head-materials Std_Skin_Head`, and `--hat-materials` to pick the hat out of a full-character file. The hat keeps exactly how it sat on that head, mapped onto the new one.
- **Report.** The tool writes `<out>.json` with the scale, the lift, the pokes left and the rim gap. The exit code is 0 when the hat is seated and clear of the head.
- **Tests.** `tests/test_hatfit.py` uses synthetic heads and hats. All fast tests pass (24).

**Other additions this round** (`scratch/`):

- `cc_to_mh_outfit.py`:
  - `NO_COLLIDE`, `NECK_RIGID`, `COLLIDE_EXTRA=<face.fbx>` (collar collisions against the face mesh's neck)
  - `SEAM_WELD_CM` (closes gaps between separate AI cloth pieces)
  - `CC_JOINT_FIX` (moves misplaced CC joints to the skin weights; uses `cc_joints_from_weights.py`)
- `mh_mask.py`: `MASK_GROW_CM` hides skin along cloth seams (never hands, head, neck or near the wrist).
- `pc_render_outfit.py`: renders the CC original next to the MetaHuman, in full, head and collar views.
- `pc_poke_report.py`: shows which body regions stick out through a mapped outfit, before any push.

**Rule learned:** Character Creator tailored clothes onto a MetaHuman = MetaHuman body proportions set from the CC joints (body constraints, then re-rig before every build), then `BONE_ONLY=1 TORSO_RIGID=1 POKE_PUSH=1 COLLIDE_EXTRA=<face>` — the cloth keeps its exact shape and only follows the bones.

