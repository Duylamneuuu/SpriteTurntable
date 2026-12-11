"""Verify a fully rendered demo from its exported atlases and metadata."""
import json
from pathlib import Path
import sys
from PIL import Image

root = Path(sys.argv[1])
name = sys.argv[2]
m = json.loads((root / "batch_meta.json").read_text(encoding="utf-8"))
assert len(m["directions"]) == 8, m
assert len(m["animations"]) == 1, m
frames = int(m["animations"][0]["frames"])
assert frames > 1, m
atlas_dir = root / "atlas"
for layer in ("full", "normal"):
    img = Image.open(atlas_dir / f"{name}_{layer}.png").convert("RGBA")
    data = json.loads((atlas_dir / f"{name}_{layer}.aseprite.json").read_text(encoding="utf-8"))
    entries = data["frames"]
    assert len(entries) == frames * 8, (layer, len(entries), frames)
    assert img.getchannel("A").getextrema() == (0, 255)
    for entry in (entries.values() if isinstance(entries, dict) else entries):
        box = entry["frame"]
        x, y, w, h = (box[k] for k in ("x","y","w","h"))
        assert x >= 0 and y >= 0 and x+w <= img.width and y+h <= img.height
        assert img.getchannel("A").crop((x,y,x+w,y+h)).getbbox(), (layer,box)
print(f"{name}: 8 directions x {frames} frames; both atlases and metadata valid.")