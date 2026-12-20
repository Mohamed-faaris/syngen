#!/usr/bin/env bash
set -euo pipefail

# Tested compatibility setup for the cached ARM64 Blender 3.0.1 distribution
# on Jetson Orin. BlenderProc 2.3 expects a Blender 3.1/Python 3.10 layout;
# this setup points that Python 3.10 slot at the Blender 3.0.1-compatible venv.
BLENDER_BIN="${BLENDER_BIN:-$HOME/.cache/syngen-render-benchmark/blender/3.0/usr/bin/blender}"
BLENDER_ROOT="$(dirname "$(dirname "$BLENDER_BIN")")"
VENV="${BLENDERPROC_VENV:-$HOME/.venvs/syngen-blenderproc-2.3}"
BPROC_ROOT="${BLENDERPROC_ROOT:-$HOME/.cache/syngen-render-benchmark/blenderproc-orin}"
WRAPPER="${BLENDERPROC_WRAPPER:-$HOME/.local/bin/syngen-blenderproc}"

[[ -x "$BLENDER_BIN" ]] || { echo "Blender executable not found: $BLENDER_BIN" >&2; exit 1; }
command -v python3.10 >/dev/null || { echo "python3.10 is required" >&2; exit 1; }

python3.10 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/pip" install \
  'blenderproc==2.3.0' 'pydantic>=2,<3' 'numpy==1.26.4' \
  'opencv-python-headless==4.10.0.84' 'Pillow==10.4.0' 'PyYAML==6.0.2' \
  'pycocotools>=2.0.7' 'requests==2.32.3'

mkdir -p "$BPROC_ROOT/3.1/python/bin" "$BPROC_ROOT/3.1/python/lib/python3.10" \
         "$BPROC_ROOT/custom-python-packages" "$(dirname "$WRAPPER")"
ln -sfn "$BLENDER_BIN" "$BPROC_ROOT/blender"
ln -sfn "$VENV/lib/python3.10/site-packages" \
  "$BPROC_ROOT/3.1/python/lib/python3.10/site-packages"
cat > "$BPROC_ROOT/3.1/python/bin/python3.10" <<PY
#!/usr/bin/env bash
exec "$VENV/bin/python" "\$@"
PY
chmod +x "$BPROC_ROOT/3.1/python/bin/python3.10"

# BlenderProc 2.3 setup hook: select the Python 3.10 slot explicitly.
BPROC_PACKAGE="$VENV/lib/python3.10/site-packages/blenderproc"
python3 - "$BPROC_PACKAGE" "$BPROC_ROOT" <<'PY'
from pathlib import Path
import sys
package=Path(sys.argv[1]); root=sys.argv[2]
init=package/'__init__.py'; source=init.read_text()
source=source.replace(
    '    SetupUtility.setup([])\n',
    '    SetupUtility.setup([], blender_path="'+root+'", major_version="3.1")\n',
)
source=source.replace('    from .api import writer\n','')
init.write_text(source)

# Keep the default bootstrap package list empty; SynGen provisions a compatible
# Python package set separately. HDF5 output is not used by the SynGen worker.
defaults=package/'python/utility/DefaultConfig.py'
text=defaults.read_text()
import re
text=re.sub(r'default_pip_packages\s*=\s*\[[^\]]*\]', 'default_pip_packages = []', text, count=1, flags=re.S)
defaults.write_text(text)

# RendererUtility only needs image loading from WriterUtility for this worker;
# h5py is only needed for HDF5 export, which SynGen does not call.
writer=package/'python/writer/WriterUtility.py'
writer.write_text(writer.read_text().replace('import h5py\n',''))

# Blender 3.0.1 distro build can expose an empty language enum in background mode.
initializer=package/'python/utility/Initializer.py'
text=initializer.read_text().replace(
    '        bpy.context.preferences.view.language = "en_US"\n',
    '        try:\n            bpy.context.preferences.view.language = "en_US"\n'
    '        except (TypeError, ValueError):\n            pass\n',
)
initializer.write_text(text)
PY

# Ensure custom Python packages are visible before BlenderProc imports its modules.
cat > "$VENV/lib/python3.10/site-packages/sitecustomize.py" <<PY
import sys
for path in ("$BPROC_ROOT/custom-python-packages",):
    if path not in sys.path:
        sys.path.insert(0, path)
PY

cat > "$WRAPPER" <<SH2
#!/usr/bin/env bash
set -e
BROOT="$BLENDER_ROOT"
export LD_LIBRARY_PATH="\$BROOT/lib/aarch64-linux-gnu:\$BROOT/lib:\${LD_LIBRARY_PATH:-}"
export BLENDER_SYSTEM_SCRIPTS="\$BROOT/share/blender/scripts"
export BLENDER_SYSTEM_DATAFILES="\$BROOT/share/blender/datafiles"
export SYNGEN_BPROC_ROOT="$BPROC_ROOT"
export SYNGEN_BPROC_VERSION=3.1
if [ "\${1:-}" = "run" ]; then
  shift
  exec "$VENV/bin/blenderproc" run --custom-blender-path "$BPROC_ROOT" "\$@"
fi
exec "$VENV/bin/blenderproc" "\$@"
SH2
chmod +x "$WRAPPER"

# Add the renderer dependencies to the Blender-side package path.
"$VENV/bin/python" -m pip install --target "$BPROC_ROOT/custom-python-packages" \
  'numpy==1.26.4' 'scipy==1.11.4' 'opencv-contrib-python==4.10.0.84' \
  'matplotlib==3.8.4' 'Pillow==10.4.0' 'imageio==2.34.2' 'PyYAML==6.0.2' \
  'requests==2.32.3' 'trimesh==4.4.9' 'scikit-image==0.22.0' \
  'scikit-learn==1.4.2' 'python-dateutil==2.9.0.post0' \
  'gitpython==3.1.43' 'pypng==0.20220715.0'

"$WRAPPER" --version
printf '\nSet runtime.blenderproc.blender_executable to: %s\n' "$WRAPPER"
