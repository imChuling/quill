"""Bind the existing file stores to a writable per-user directory for installed builds."""

from pathlib import Path


def configure(root):
    from neural import neural_take
    from ui import bridge

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    bridge.USER_TONES = root / "user_tones"
    bridge.QuillBridge.SESSION_PATH = root / "session.json"
    neural_take.USER_STYLES_DIR = root / "user_styles"
    neural_take.USER_DDSP_DIR = root / "user_ddsp"
    from desktop.research_models import bind

    bind(root / "research")
