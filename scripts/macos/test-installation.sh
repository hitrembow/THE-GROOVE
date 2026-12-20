#!/bin/bash
# ONLY run in an ephemeral macOS CI runner, not on a customer's computer.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="$PWD/installer-output"
pkg="$(cat "$out/package-path.txt")"
{
  echo "OFFGRID Audio — The Groove 0.6.1 CI validation"
  sw_vers; uname -m
  echo "Installer payload:"
  pkgutil --payload-files "$pkg"
  echo "Installing on disposable macOS runner..."
  if ! sudo installer -pkg "$pkg" -target / -verboseR; then
    sudo tail -100 /var/log/install.log || true
    exit 1
  fi
  pkgutil --pkg-info audio.offgrid.thegroove.installer
  for path in 'VST3/The Groove.vst3' 'Components/The Groove.component'; do
    bundle="/Library/Audio/Plug-Ins/$path"
    codesign --verify --strict --verbose=2 "$bundle"
    lipo "$bundle/Contents/MacOS/The Groove" -verify_arch arm64
  done
  xcrun clang++ -std=c++17 -framework CoreFoundation scripts/macos/smoke-vst3.cpp -o "$out/smoke-vst3"
  "$out/smoke-vst3" '/Library/Audio/Plug-Ins/VST3/The Groove.vst3'
  echo "Audio Unit validation:"
  python3 - <<'PY'
import plistlib,subprocess
with open('/Library/Audio/Plug-Ins/Components/The Groove.component/Contents/Info.plist','rb') as f:
    info=plistlib.load(f)
for a in info['AudioComponents']:
    cmd=['/usr/bin/auval','-v',a['type'],a['subtype'],a['manufacturer']]
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True,timeout=150)
PY
  echo "PASS: native installation, receipt, plugin signatures, architecture, VST3 loader and AU validation."
  echo "FL Studio and Gatekeeper approval for internet-downloaded, non-notarized artifacts are not tested by this CI run."
} 2>&1 | tee "$out/VALIDACION.txt"
