# SpriteTurntable

Offline command-line baker for **2D directional sprites** from a rigged, animated 3D character. Blender renders the directions, then Python packs and pixelizes the frames. No account, API key, or network is needed during a render.

![Original Beacon demo](docs/beacon.gif)

## Quick start

The preview was tested on Windows with Blender 5.2.3 and Python 3.13.13. Other platforms have not been verified. Install both tools. Install the Python dependencies once:

    python -m pip install -r requirements.txt
    python run.py --demo beacon

If Blender is not on PATH, add --blender "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" or set the BLENDER environment variable. Use --out for another new or empty output directory. --demo sentinel builds a second original sample.

The demo builds its own rigged sample in a temporary directory and exports an eight-direction atlas, normal map, JSON metadata, and GIF preview. Only finished files are copied to out/.

## Bake your own character

Copy examples/job.example.json beside your model and set character_glb to a rigged GLB, FBX, or BLEND. The model needs an armature and a named action matching motion.clips[].action_match. Use inputs you trust. Then run:

    python run.py --job path/to/job.json --out out/my-character

The tool does **not** create meshes, rig characters automatically, invent animation, or ship a GUI. It is an independent Blender/Python tool, not an official Miso Editor release. No commercial software or game art is included.

## License

Code and the demo generators are GPL-3.0-or-later. User-supplied assets retain their own terms. Blender, NumPy and Pillow are installed separately and retain their own licenses.