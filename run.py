#!/usr/bin/env python3
"""Run Blender rendering and local sprite packing with one command."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

def blender_call(exe, script, *args):
    subprocess.run([exe, "--background", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python", str(script), "--", *map(str,args)], check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--demo", choices=["beacon","sentinel"])
    modes.add_argument("--job", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--blender", default=os.getenv("BLENDER") or shutil.which("blender"))
    a = p.parse_args()
    if not a.blender:
        p.error("Blender not on PATH. Use --blender PATH or set BLENDER.")
    try:
        import numpy, PIL
    except ImportError:
        p.error("Install local Python dependencies: python -m pip install -r requirements.txt")
    with tempfile.TemporaryDirectory(prefix="sprite-turntable-") as scratch:
        tmp = Path(scratch)
        if a.demo:
            out = (a.out or Path("out") / a.demo).resolve()
            model = tmp / "model.blend"
            blender_call(a.blender, ROOT / "examples/make_demo.py", model, a.demo)
            cfg = json.loads((ROOT / "examples/job.example.json").read_text(encoding="utf-8"))
            cfg.update(character=a.demo, character_glb=str(model))
            cfg["pixel_art"] = {"supersample": 2}
        else:
            path = a.job.resolve()
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
            out = (a.out or path.parent / cfg.get("output_dir","out")).resolve()
            if not cfg.get("character_glb"):
                p.error("The job must include character_glb (GLB, FBX, or BLEND).")
            cfg["character_glb"] = str((path.parent / cfg["character_glb"]).resolve())
            for key in ("override_base_color_png",):
                if cfg.get(key):
                    cfg[key] = str((path.parent / cfg[key]).resolve())
            weapon = cfg.get("weapon", {})
            if weapon.get("mesh_path"):
                weapon["mesh_path"] = str((path.parent / weapon["mesh_path"]).resolve())
            if not Path(cfg["character_glb"]).is_file():
                p.error("Character model file not found.")
        labels = [cfg.get("character", "character")]
        labels += [c.get("name", "") for c in cfg.get("motion", {}).get("clips", [])]
        if any(not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", s) for s in labels):
            p.error("Character and clip names must use letters, digits, hyphens, or underscores.")
        for key in ("source_batch_meta", "raw_frames_dir"):
            if key in cfg:
                p.error(f"{key} is an internal option not supported by this wrapper.")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            p.error("Output must be a new or empty folder; existing files will not be overwritten.")
        with tempfile.TemporaryDirectory(prefix="render-",dir=tmp) as render_dir:
            cfg["output_dir"] = render_dir
            job = tmp / "job.json"
            job.write_text(json.dumps(cfg),encoding="utf-8")
            blender_call(a.blender,ROOT / "scripts/bake.py","--job",job)
            subprocess.run([sys.executable,str(ROOT / "scripts/pixelize.py"),"--job",str(job)], check=True)
            out.mkdir(parents=True,exist_ok=True)
            for folder in ("atlas", "strips", "sheets", "previews", "qa"):
                source = Path(render_dir) / folder
                if source.is_dir():
                    shutil.copytree(source, out / folder)
            for f in Path(render_dir).iterdir():
                if f.is_file() and f.suffix in {".png",".json",".gif",".txt"}:
                    shutil.copy2(f,out / f.name)
        print(f"Sprite output: {out}")

if __name__ == "__main__":
    main()
