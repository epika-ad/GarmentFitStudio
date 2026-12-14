#!/bin/bash
# crowd_finish.sh [names]: 13 Nov, after the preset rebuild (CharacterFix/work/crowd_rebuild.sh). Per crowd character:
#   A (Entry map, editor): export new body/face/LOD dump to input/newpeople (old inputs kept in input/newpeople/conform_13nov)
#   B (python): clothes fit (keep-shape), suit recolor, head piece made for THIS head (fez fit / scarf_gen), skinned, neck + hat tuck, face check
#   C (main level, editor): import clothes + head piece (attach), hat materials + hair show/hide, apply tuck from a fresh backup
# Log output/crowd_finish.log. PHASE=A|B|C (default all). Never imports when any visible face point moves.
cd "/c/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; L=output/crowd_finish.log
S="C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad"; W=/c/Users/user/Documents/CharacterFix/work; ROOT="C:/Users/user/Documents/Unreal Projects/MyProject2/Tools/GarmentFitStudio"; R=output/newpeople
O='{"keep_shape": true, "garment_type": "auto", "shoes": "yes", "ue_pose": "POSEFILE"}'
RED='"/Game/IsmailStudio/Fez/SM_Fez/Materials/M_Fez_Felt", "/Game/IsmailStudio/Fez/SM_Fez/Materials/M_Fez_Tassel"'
BLK='"/Game/IsmailStudio/Fez/M_Fez_Black", "/Game/IsmailStudio/Fez/SM_Fez/Materials/M_Fez_Tassel"'
# name | garment dir | recolor variant | env | head piece | fez colour | keep hair | one placed actor
TABLE="Malo_21|input/tripo_1113/cafdf0fa|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_17
Malo_31|input/tripo_1113/b8f861dd|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_16
Malo_71|input/tripo_1113/b8f861dd|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_13
Malo_41|input/tripo_1113/09b3fdd7|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_15
Malo_51|input/tripo_1113/2e6fe39c|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_04
SK_Hoxha|input/tripo_1113/15c479db|0|HIDE_FEET=0.13 NECK_SOFT=1|none|-|1|MH_Crowd_garden_01
Tixhe_31|input/tripo_1111/61184fcc|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_05
SK_Businessman|input/tripo_1111/ee583109|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_09
SK_Zyrtar2|input/tripo_1111/8f837e92|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_08
SK_Zyrtar3_Fixed|input/tripo_1111/5e066df1|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_03
Sulo_11|input/tripo_1111/d969e455|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_18
Malo_61|input/tripo_1111/fa3fa1eb|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_11
Tixhe_21|input/tripo_1111/8faee44a|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_02
N_Malo_21|input/tripo_1113/cafdf0fa|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_17
N_Malo_31|input/tripo_1113/b8f861dd|0|NECK_SOFT=1 HIDE_FEET=0.70|none|-|1|MH_Crowd_garden_16
N_Malo_71|input/tripo_1113/b8f861dd|0|NECK_SOFT=1 HIDE_FEET=0.70|none|-|1|MH_Crowd_garden_13
N_Malo_41|input/tripo_1113/09b3fdd7|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_15
N_Malo_41b|input/tripo_1113/09b3fdd7|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_15
N_Malo_51|input/tripo_1113/2e6fe39c|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_04
N_SK_Hoxha|input/tripo_1113/15c479db|0|NECK_SOFT=1 HIDE_FEET=0.13|none|-|1|MH_Crowd_garden_01
N_Tixhe_31|input/tripo_1111/61184fcc|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_05
N_SK_Businessman|input/tripo_1111/ee583109|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_09
N_SK_Zyrtar2|input/tripo_1111/8f837e92|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_08
N_SK_Zyrtar3_Fixed|input/tripo_1111/5e066df1|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_03
N_Sulo_11|input/tripo_1111/d969e455|3|NECK_SOFT=1|none|-|1|MH_Crowd_garden_18
N_Malo_61|input/tripo_1111/fa3fa1eb|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_11
N_Tixhe_21|input/tripo_1111/8faee44a|0|NECK_SOFT=1|none|-|1|MH_Crowd_garden_02
N_W01|input/tripo_1111/61184fcc|0|NECK_SOFT=1|none|-|1|MH_New_W01
N_W02|input/tripo_1111/8faee44a|0|NECK_SOFT=1|none|-|1|MH_New_W02
N_W06|input/tripo_1111/a21500c5|0|NECK_SOFT=1|none|-|1|MH_New_W06
N_W07|input/tripo_1111/b7ac38e3|0|NECK_SOFT=1|none|-|1|MH_New_W07"
NAMES="$*"; [ -z "$NAMES" ] && NAMES=$(echo "$TABLE" | cut -d'|' -f1 | tr '\n' ' ')
row() { echo "$TABLE" | grep "^$1|"; }
log() { echo "$(date +%T) $*" >> $L; }

if [ -z "$PHASE" ] || [ "$PHASE" = A ]; then
  mkdir -p input/newpeople/conform_13nov
  PL=""; for C in $NAMES; do for f in ${C}_face.fbx ${C}_body.fbx ${C}.json; do [ -f input/newpeople/conform_13nov/$f ] || cp input/newpeople/$f input/newpeople/conform_13nov/ 2>/dev/null; done; PL="$PL('$C', '/Game/CharactersMetaHuman/Crowd'), "; done
  log "A export: $(bash $W/bridge.sh $S/mh_export_all.py "PEOPLE = [$PL]; OUTD = '$ROOT/input/newpeople'" | grep -c 'body True face True') of $(echo $NAMES | wc -w)"
fi

if [ -z "$PHASE" ] || [ "$PHASE" = B ]; then
  for C in $NAMES; do
    IFS='|' read -r _ GD V EV HP COL KH ACT <<< "$(row $C)"; RUN=${C}_Tripo; HD=$R/${C}_Hat
    for d in $R/$RUN $HD; do [ -d $d ] && { [ ! -d ${d}_conform13 ] && mv $d ${d}_conform13 || mv $d ${d}_prev$(date +%H%M%S); }; done
    E=""; [ "$EV" != "-" ] && E=$EV; PF=output/pilot/idle_$C.json; [ -f $PF ] || PF=output/pilot/o10_pose.json; OC=${O/POSEFILE/$PF}
    env $E CHAR=$C FACEF=input/newpeople/${C}_face.fbx .venv/Scripts/python.exe scratch/pilot_np.py "$(ls $GD*/*.fbx)" $RUN "$OC" > $R/$RUN.log 2>&1
    grep -q RESULT $R/$RUN.log || { log "$C: fit failed $(tail -1 $R/$RUN.log | cut -c1-90)"; continue; }
    [ "$V" != "0" ] && .venv/Scripts/python.exe scratch/recolor.py $R/$RUN/textures/${RUN}_D.png $R/$RUN/textures/${RUN}_D.png $V suit > /dev/null
    BF=input/newpeople/${C}_body.fbx; FF=input/newpeople/${C}_face.fbx; WR=""
    if [ "$HP" != none ]; then
      mkdir -p $HD/textures
      if [ $HP = ismailfez ]; then FEZ_PAD=0.035 FEZ_LIFTS=8 .venv/Scripts/python.exe scratch/fez_fit.py input/fez/SK_Fez_Ismail.fbx $FF $HD/wrap.npz "$BF" > $HD/gen.log 2>&1
      else Q_FRONT=0.105 Q_GAP=0.008 WRAP_OFF=$([ $HP = wrap ] && echo 0.035 || echo 0.012) .venv/Scripts/python.exe scratch/scarf_gen.py "$BF" $FF $R/$RUN $HD $HP $([ $HP = wrap ] && echo 240,236,226) > $HD/gen.log 2>&1; cp $HD/textures/*_D.png $HD/textures/${C}_Hat_D.png 2>/dev/null; fi
      TEX=""; [ -f $HD/textures/${C}_Hat_D.png ] && TEX="$HD/textures/${C}_Hat_D.png"
      BODYF=$BF .venv/Scripts/python.exe scratch/wrap_skin.py $HD/wrap.npz $FF $HD/${C}_Hat.fbx $TEX > $HD/skin.log 2>&1
      [ -f $HD/${C}_Hat.fbx ] && WR=$HD/wrap.npz || log "$C: head piece $HP failed $(tail -1 $HD/gen.log | cut -c1-80)"
    fi
    env $E WRAP=$WR WRAPGAP=0.006 BODYF=$BF .venv/Scripts/python.exe scratch/tuck_face.py $R/$RUN $FF input/newpeople/${C}.json $PF $R/${RUN}_tuck.json > $R/${RUN}_tuck.log 2>&1
    FM=$(.venv/Scripts/python.exe scratch/face_moved.py $C $R/${RUN}_tuck.json 2>&1 | grep -v Warn | cut -d: -f2-)
    if echo "$FM" | grep -qE "lod[0-9] [1-9]"; then log "$C: FACE MOVED ($FM) -> not ready"; continue; fi
    echo ok > $R/${RUN}_ready; log "$C B: $(grep -o 'P6.*%' $R/$RUN.log | head -1 | tr -s ' ' | cut -c50-) | hat $HP $( [ -n "$WR" ] && echo ok) | face:$FM"
  done
fi

if [ -z "$PHASE" ] || [ "$PHASE" = C ]; then
  nc=0
  for C in $NAMES; do
    IFS='|' read -r _ GD V EV HP COL KH ACT <<< "$(row $C)"; RUN=${C}_Tripo; HD=$R/${C}_Hat
    [ -f $R/${RUN}_ready ] || { log "$C C: not ready, skipped"; continue; }
    tasklist | grep -qi unrealeditor || log "editor was gone, relaunch: $(bash $W/ue_kill_relaunch.sh | tail -1)"
    .venv/Scripts/python.exe scratch/mk_ue_import_char.py $R/$RUN $RUN $C > /dev/null
    bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$R/$RUN/ue_import.py\"" | grep -q "^ok" || { log "$C: clothes import failed"; continue; }
    HIDE='["FezMesh"]'; SHOW='[]'
    if [ -f $HD/${C}_Hat.fbx ]; then
      .venv/Scripts/python.exe - "$HD" "$C" <<'PY'
import sys, os; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath(sys.argv[1]); c = sys.argv[2]; t = os.path.join(d, "textures", c + "_Hat_D.png")
res = dict(out_dir=d, view=[dict(path=os.path.join(d, c + "_Hat.fbx"), role="hat", texture=t if os.path.isfile(t) else None)])
write_import_script(res, dict(Library().get(c)), c + "_Hat", attach=True)
PY
      bash $W/bridge.sh "$S/run_imp.py" "IMP = \"$ROOT/$HD/ue_import.py\"" | grep -q "^ok" || log "$C: hat import failed"
      [ "$KH" = 1 ] && { HIDE='["FezMesh"]'; SHOW='["Hair"]'; } || HIDE='["FezMesh", "Hair"]'
    else HIDE='["FezMesh", "Hat"]'; SHOW='["Hair"]'; fi
    M=""; [ "$COL" = red ] && M="$RED"; [ "$COL" = black ] && M="$BLK"
    bash $W/bridge.sh "$S/hat_finish.py" "ACTOR = \"$ACT\"; COMP = \"Hat\"; MATS = [$M]; HIDE = $HIDE; SHOW = $SHOW" | grep -q "bp saved True" || log "$C: finish failed"
    AP=$(bash $W/bridge.sh "$S/apply_face_moves.py" "MOVES = \"$ROOT/$R/${RUN}_tuck.json\"; BACKUP = \"/Game/CharactersMetaHuman/Crowd/$C/Backup/SKM_MHC_${C}_FaceMesh_preNeckTuck\"" | grep -c "saved True")
    log "$C C: imported, hat $HP, tuck applied $AP"
    nc=$((nc + 1))   # 13 Nov 12:30: GPU reset after ~12 groom/hat imports in a row on the main level -> fresh editor every 4
    if [ $((nc % ${RESTART_EVERY:-4})) = 0 ] || ! tasklist | grep -qi unrealeditor; then log "restart: $(bash $W/ue_kill_relaunch.sh | tail -1)"; fi
  done
  bash $W/bridge.sh "$S/tex_cap.py" 'ROOT = "/Game/CharactersMetaHuman/Crowd"; CAP = 2048' | grep capped >> $L
fi
log "finish done ($PHASE)"
