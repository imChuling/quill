#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
python_cmd="${ENGINE_PYTHON:-python3}"
runtime="${QUILL_CPYTHON:-$HOME/.local/share/uv/python/cpython-3.10.20-macos-aarch64-none}"
output="${QUILL_DIST_DIR:-$root/dist}"
mkdir -p "$output"
release="$(mktemp -d "$output/Quill-arm64.XXXXXX")"
"$python_cmd" -B "$here/bundle.py" "$release/Quill.app" "$runtime"
image_dir="$(mktemp -d "$release/.image.XXXXXX")"
mv "$release/Quill.app" "$image_dir/"
trap 'if [ -d "$image_dir/Quill.app" ]; then mv "$image_dir/Quill.app" "$release/"; fi; unlink "$image_dir/Applications" 2>/dev/null || true; rmdir "$image_dir" 2>/dev/null || true' EXIT
ln -s /Applications "$image_dir/Applications"
hdiutil create -volname Quill -srcfolder "$image_dir" -format UDZO -fs HFS+ "$release/Quill-arm64.dmg"
hdiutil verify "$release/Quill-arm64.dmg"
(cd "$release" && shasum -a 256 Quill-arm64.dmg > SHA256SUMS)
echo "$release"
