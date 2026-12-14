"""Character library: named characters with their body, face, hair and Character Creator files and their Unreal paths.

The library is one JSON file, characters.json, kept next to the app in the repository so everyone who syncs the repo shares it.
Paths inside the repository are stored relative to the file, so they work on any computer whatever the drive letter.
"""
from __future__ import annotations

import json
import os
import sys

FIELDS = ("name", "body", "face", "hair", "cc", "ue_skeleton_mesh", "ue_blueprint", "ue_folder", "notes")
FILE_FIELDS = ("body", "face", "hair", "cc")


def app_root():
    """Folder of the app: Tools/GarmentFitStudio (from source) or the folder above dist/ (frozen exe inside the repo)."""
    if getattr(sys, "frozen", False):
        d = os.path.dirname(sys.executable)
        for _ in range(4):                       # dist/GarmentFitStudio/GarmentFitStudio.exe -> Tools/GarmentFitStudio
            if os.path.isfile(os.path.join(d, "characters.json")) or os.path.isdir(os.path.join(d, "garmentfit")):
                return d
            d = os.path.dirname(d)
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_path():
    p = os.environ.get("GARMENTFIT_LIBRARY")
    if p:
        return p
    return os.path.join(app_root(), "characters.json")


class Library:
    def __init__(self, path=None):
        self.path = os.path.abspath(path or default_path())
        self.items = []
        self.load()

    @property
    def base(self):
        return os.path.dirname(self.path)

    def load(self):
        try:
            data = json.load(open(self.path, encoding="utf-8"))
            self.items = [dict({k: "" for k in FIELDS}, **c) for c in data.get("characters", [])]
        except (OSError, ValueError):
            self.items = []
        return self

    def save(self):
        os.makedirs(self.base, exist_ok=True)
        data = {"about": "GarmentFit Studio character library. Paths are relative to this file when they are inside the repository.",
                "characters": [{k: c.get(k, "") for k in FIELDS} for c in self.items]}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    def names(self):
        return [c["name"] for c in self.items]

    def get(self, name):
        return next((c for c in self.items if c["name"] == name), None)

    def resolve(self, value):
        """Absolute path of a stored path."""
        if not value:
            return ""
        v = os.path.expandvars(value)
        if not os.path.isabs(v):
            v = os.path.join(self.base, v)
        return os.path.normpath(v)

    def store(self, path):
        """Path as stored: relative to the library when it shares the repository root with it."""
        if not path:
            return ""
        a = os.path.abspath(path)
        try:
            rel = os.path.relpath(a, self.base)
        except ValueError:                       # another drive
            return a.replace("\\", "/")
        root = repo_root(self.base)
        if root and os.path.normcase(a).startswith(os.path.normcase(root)):
            return rel.replace("\\", "/")
        return a.replace("\\", "/")

    def files(self, name):
        """{role: absolute path} for a character (body, face, hair, cc)."""
        c = self.get(name) or {}
        return {k: self.resolve(c.get(k, "")) for k in FILE_FIELDS}

    def upsert(self, entry, old_name=None):
        e = {k: entry.get(k, "") for k in FIELDS}
        for k in FILE_FIELDS:
            e[k] = self.store(self.resolve(e[k])) if e[k] else ""
        key = old_name or e["name"]
        for i, c in enumerate(self.items):
            if c["name"] == key:
                self.items[i] = e; break
        else:
            self.items.append(e)
        self.save()

    def remove(self, name):
        self.items = [c for c in self.items if c["name"] != name]; self.save()

    def check(self, name):
        """Missing files of a character: list of (role, path)."""
        return [(k, p) for k, p in self.files(name).items() if p and not os.path.isfile(p)]


def repo_root(start):
    d = os.path.abspath(start)
    for _ in range(8):
        if os.path.isdir(os.path.join(d, ".diversion")) or os.path.isfile(os.path.join(d, "AGENTS.md")) or os.path.isdir(os.path.join(d, ".git")):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None
