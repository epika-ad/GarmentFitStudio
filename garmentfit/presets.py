"""Recipes: settings that worked for a kind of garment. Built-in ones come with each tool; the team's own are shared in presets.json
next to the character library (so everyone who syncs the repository has them)."""
from __future__ import annotations

import json
import os


class Presets:
    def __init__(self, lib):
        self.path = os.path.join(lib.base, "presets.json")
        try:
            self.user = json.load(open(self.path, encoding="utf-8"))
        except (OSError, ValueError):
            self.user = {}

    def names(self, op):
        from garmentfit.ops import OPS
        return list(OPS[op].presets) + [n for n in self.user.get(op, {}) if n not in OPS[op].presets]

    def get(self, op, name):
        """The full settings of a recipe: a built-in recipe on top of the tool's defaults, or a saved one."""
        from garmentfit.ops import OPS
        if name in self.user.get(op, {}):
            return dict(self.user[op][name])
        if name in OPS[op].presets:
            d = {k: v for k, v in OPS[op].defaults().items() if OPS[op].param(k).kind not in ("file", "files", "dir") and k not in ("name", "out")}
            d.update(OPS[op].presets[name]); return d
        return {}

    def save(self, op, name, values):
        self.user.setdefault(op, {})[name] = values
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.user, f, indent=1)


def all_presets(lib, op):
    P = Presets(lib)
    return {n: P.get(op, n) for n in P.names(op)}
