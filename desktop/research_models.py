"""Local-only installation of Quill's existing research models. Never shipped in a DMG."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def bind(directory):
    """Installed app and its isolated Bake process resolve the same instrument specs."""
    from neural.neural_take import INSTRUMENTS

    for spec in INSTRUMENTS.values():
        paths = {k: directory / spec[k].name for k in ("traj", "ckpt")}
        if all(p.is_file() for p in paths.values()):
            spec.update(paths)


def install(destination):
    from neural.neural_take import INSTRUMENTS

    paths = [s[k] for s in INSTRUMENTS.values() for k in ("ckpt", "traj")]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        for p in paths:
            if not (destination / p.name).is_file() or (destination / p.name).read_bytes() != p.read_bytes():
                raise FileExistsError(f"Existing research library differs at {p.name}. No files replaced.")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "models"
        stage.mkdir()
        for p in paths:
            copy = stage / p.name
            shutil.copyfile(p, copy)
            if hashlib.sha256(copy.read_bytes()).digest() != hashlib.sha256(p.read_bytes()).digest():
                raise IOError(f"Copy failed for {p.name}")
        os.rename(stage, destination)


def paired_model(token, stem):
    import json
    from neural.neural_take import USER_DDSP_DIR

    path = USER_DDSP_DIR / (stem + ".json")
    if path.is_file() and path.with_suffix(".pt").is_file():
        try:
            if json.loads(path.read_text()).get("capture_id") == token:
                return "ddsp:" + stem
        except (ValueError, OSError):
            pass
    return ""


def bake_worker(root, token, args):
    import json
    from neural.bake_ddsp import main

    bind(root)
    directory = Path(args[args.index("--out")+1])
    status = Path(args[args.index("--status")+1])
    name = args[args.index("--name")+1]
    if Path(name).name != name:
        raise ValueError("Invalid model name")
    # Bake privately. Only a completed, named pair becomes visible to the app.
    job = status.parent
    args[args.index("--out")+1] = str(job)
    args[args.index("--status")+1] = str(job / "progress.json")
    try:
        code = main(args)
        if code:
            return code
        meta = job / (name + ".json")
        data = json.loads(meta.read_text())
        if token != "-":
            data["capture_id"] = token
        meta.write_text(json.dumps(data))
        target = directory / (name + ".pt")
        os.link(job / target.name, target)
        try:
            os.link(meta, directory / meta.name)
        except Exception:
            target.unlink()
            raise
        status.write_text((job / "progress.json").read_text())
        return 0
    except Exception as exc:
        status.write_text(json.dumps({"state": "failed", "msg": str(exc)[:140]}))
        raise


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["install"]:
        root = Path.home() / "Library/Application Support/Quill/research"
        install(root)
        print(f"Verified local models at {root}")
    elif sys.argv[1:2] == ["bake"]:
        raise SystemExit(bake_worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4:]))
    else:
        raise SystemExit("Use python -m desktop.research_models install in the research checkout.")
