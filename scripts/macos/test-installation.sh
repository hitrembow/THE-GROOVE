#!/bin/bash
# ONLY run in an ephemeral macOS CI runner, not on a customer's computer.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="$PWD/installer-output"
pkg="$(cat "$out/package-path.txt")"
{
  echo "OFFGRID Audio — The Groove 0.9.13 CI validation"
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
  # Only on the disposable CI machine: refresh AudioComponentRegistrar so it
  # discovers the freshly installed component. No Gatekeeper changes.
  /usr/bin/killall -TERM AudioComponentRegistrar 2>/dev/null || true
  python3 - "$out/smoke-vst3" <<'PYAU'
import plistlib, subprocess, sys, time
path='/Library/Audio/Plug-Ins/Components/The Groove.component'
with open(path+'/Contents/Info.plist','rb') as f:
    info=plistlib.load(f)
for a in info['AudioComponents']:
    subprocess.run([sys.argv[1],path,a['factoryFunction']],check=True,timeout=30)
    cmd=['/usr/bin/auval','-v',a['type'],a['subtype'],a['manufacturer']]
    print(' '.join(cmd),flush=True)
    for attempt in range(3):
        q=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=150)
        print(q.stdout,flush=True)
        if q.returncode==0:
            print('PASS: registered Audio Unit validation',flush=True)
            break
        if "didn't find the component" not in q.stdout:
            raise RuntimeError('Registered AU failed validation: '+str(q.returncode))
        # Headless runner may not have an active registry session.
        time.sleep(3)
    else:
        print('INCONCLUSIVE: AU native bundle and factory loaded, but macOS AU registry did not discover component in CI. Full AU host validation still required.',flush=True)
PYAU
  echo "PASS: native installation, receipt, plugin signatures, architecture and VST3 loader."
  echo "FL Studio and Gatekeeper approval for internet-downloaded, non-notarized artifacts are not tested by this CI run."
} 2>&1 | tee "$out/VALIDACION.txt"
