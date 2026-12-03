"""TimbreSnapshot data contract and serialisation.

Stored as `assets/snapshots/*.npz`. Depends only on numpy and json, importable from analysis / synth / runtime.

Fields:
  f0_ref       float
  H_env        float32[60, Th]   harmonic amplitude envelope
  N_env        float32[40, Tn]   mel-band noise envelope
  attack_res   float32[2646]     60 ms @ 44.1 kHz attack residual
  partial_freqs float32[60] | None  measured partial frequencies of a quasi-harmonic source; None means strictly k·f0_ref
  vibrato      {"rate_hz","depth_cents"} | None
  meta         {name, source_file, created, sr, format_version, ...}

Tolerant loader: missing fields get defaults, unknown keys are kept as is, forward/backward compatible.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1

# framework parameters needed for rendering, all kept in meta; render restores from them
_META_DEFAULTS = {
    "name": "untitled",
    "source_file": "",
    "created": "",
    "sr": 44100,
    "format_version": FORMAT_VERSION,
    "harm_hop": 512,  # STFT hop of H_env
    "noise_nfft": 1024,  # STFT settings of N_env
    "noise_hop": 256,
}


def make_snapshot(
    f0_ref,
    H_env,
    N_env,
    attack_res,
    *,
    partial_freqs=None,
    vibrato=None,
    noise_centers_hz=None,
    name="untitled",
    source_file="",
    sr=44100,
    **meta_extra,
) -> dict:
    """Assemble a TimbreSnapshot (dict)."""
    meta = dict(_META_DEFAULTS)
    meta.update(
        {
            "name": name,
            "source_file": source_file,
            "sr": int(sr),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "format_version": FORMAT_VERSION,
        }
    )
    meta.update(meta_extra)
    return {
        "f0_ref": float(f0_ref),
        "H_env": np.asarray(H_env, dtype=np.float32),
        "N_env": np.asarray(N_env, dtype=np.float32),
        "attack_res": np.asarray(attack_res, dtype=np.float32),
        "partial_freqs": (
            None if partial_freqs is None else np.asarray(partial_freqs, dtype=np.float32)
        ),
        "vibrato": vibrato,
        "noise_centers_hz": (
            None if noise_centers_hz is None else np.asarray(noise_centers_hz, dtype=np.float32)
        ),
        "meta": meta,
    }


def save_snapshot(path, snap: dict) -> Path:
    """Serialise to .npz (lossless round trip)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_partials = snap.get("partial_freqs") is not None
    has_centers = snap.get("noise_centers_hz") is not None
    arrays = {
        "H_env": np.asarray(snap["H_env"], dtype=np.float32),
        "N_env": np.asarray(snap["N_env"], dtype=np.float32),
        "attack_res": np.asarray(snap["attack_res"], dtype=np.float32),
        "f0_ref": np.float64(snap["f0_ref"]),
        "has_partials": np.bool_(has_partials),
        "partial_freqs": (
            np.asarray(snap["partial_freqs"], dtype=np.float32)
            if has_partials
            else np.zeros(0, dtype=np.float32)
        ),
        "noise_centers_hz": (
            np.asarray(snap["noise_centers_hz"], dtype=np.float32)
            if has_centers
            else np.zeros(0, dtype=np.float32)
        ),
        "meta_json": np.array(json.dumps(snap.get("meta", {}), ensure_ascii=False)),
        "vibrato_json": np.array(json.dumps(snap.get("vibrato"))),
    }
    pm = snap.get("pitch_map")
    if pm is not None:  # optional: harmonic amplitudes sampled across pitch (see synth/instrument.py)
        arrays["pitch_map_f0"] = np.asarray(pm["f0"], dtype=np.float64)
        arrays["pitch_map_H"] = np.asarray(pm["H"], dtype=np.float32)
        arrays["pitch_map_noise"] = np.asarray(pm.get("noise", np.ones(len(pm["f0"]))), dtype=np.float32)
    np.savez(path, **arrays)
    if path.suffix != ".npz":  # np.savez appends .npz automatically
        path = path.with_suffix(".npz")
    return path


def load_snapshot(path) -> dict:
    """Deserialise from .npz into a dict; missing fields get defaults (tolerant loading)."""
    data = np.load(path, allow_pickle=False)
    keys = set(data.files)

    def get(k, default=None):
        return data[k] if k in keys else default

    meta = dict(_META_DEFAULTS)
    if "meta_json" in keys:
        try:
            meta.update(json.loads(str(data["meta_json"])))
        except Exception:
            pass

    vibrato = None
    if "vibrato_json" in keys:
        try:
            vibrato = json.loads(str(data["vibrato_json"]))
        except Exception:
            vibrato = None

    has_partials = bool(get("has_partials", np.bool_(False)))
    pf = get("partial_freqs")
    partial_freqs = (
        np.asarray(pf, dtype=np.float32) if has_partials and pf is not None and pf.size else None
    )

    centers = get("noise_centers_hz")
    noise_centers_hz = (
        np.asarray(centers, dtype=np.float32) if centers is not None and centers.size else None
    )

    snap = {
        "f0_ref": float(get("f0_ref", np.float64(440.0))),
        "H_env": np.asarray(get("H_env"), dtype=np.float32),
        "N_env": np.asarray(get("N_env", np.zeros((40, 1))), dtype=np.float32),
        "attack_res": np.asarray(get("attack_res", np.zeros(2646)), dtype=np.float32),
        "partial_freqs": partial_freqs,
        "vibrato": vibrato,
        "noise_centers_hz": noise_centers_hz,
        "meta": meta,
    }
    if "pitch_map_f0" in keys and "pitch_map_H" in keys:
        f0s = np.asarray(data["pitch_map_f0"], dtype=np.float64)
        snap["pitch_map"] = {
            "f0": f0s,
            "H": np.asarray(data["pitch_map_H"], dtype=np.float32),
            "noise": np.asarray(get("pitch_map_noise", np.ones(len(f0s))), dtype=np.float32),
        }
    return snap
