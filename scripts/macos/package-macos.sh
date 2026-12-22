#!/bin/bash
# Native macOS packaging. By default produce an explicitly non-notarized beta.
# To produce the trusted distribution, supply real Developer ID credentials
# in the current keychain and a preconfigured notarytool keychain profile:
# APP_SIGN_ID, INSTALLER_SIGN_ID, NOTARY_PROFILE. No credentials in this repo.
set -euo pipefail
cd "$(dirname "$0")/../.."
version=0.9.13
builddir="${1:-build}"
outdir="$PWD/installer-output"
stage="$outdir/payload"
mkdir -p "$stage/Library/Audio/Plug-Ins/"{VST3,Components} "$outdir/scripts"
vst="$(find "$builddir/TheGroove_artefacts" -type d -name 'The Groove.vst3' -print -quit)"
au="$(find "$builddir/TheGroove_artefacts" -type d -name 'The Groove.component' -print -quit)"
test -n "$vst"; test -n "$au"
ditto "$vst" "$stage/Library/Audio/Plug-Ins/VST3/The Groove.vst3"
ditto "$au" "$stage/Library/Audio/Plug-Ins/Components/The Groove.component"
release=false
if [[ -n "${APP_SIGN_ID:-}" || -n "${INSTALLER_SIGN_ID:-}" || -n "${NOTARY_PROFILE:-}" ]]; then
  : "${APP_SIGN_ID:?Need Developer ID Application certificate identity}"
  : "${INSTALLER_SIGN_ID:?Need Developer ID Installer certificate identity}"
  : "${NOTARY_PROFILE:?Need notarytool keychain profile}"
  release=true
fi
for relative in 'VST3/The Groove.vst3' 'Components/The Groove.component'; do
  bundle="$stage/Library/Audio/Plug-Ins/$relative"
  binary="$bundle/Contents/MacOS/The Groove"
  lipo "$binary" -verify_arch arm64
  version_found=$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$bundle/Contents/Info.plist")
  test "$version_found" = "$version"
  if "$release"; then
    codesign --force --timestamp --options runtime --sign "$APP_SIGN_ID" "$bundle"
  else
    codesign --force --sign - "$bundle"
  fi
  codesign --verify --strict --verbose=2 "$bundle"
done
cp scripts/macos/postinstall "$outdir/scripts/postinstall"
chmod 755 "$outdir/scripts/postinstall"
# Disable bundle relocation, so Installer uses the documented standard paths
# instead of searching for an older copy inside a DAW or a backup directory.
pkgbuild --analyze --root "$stage" "$outdir/components.plist"
python3 - "$outdir/components.plist" <<'PY'
import plistlib,sys
p=sys.argv[1]
with open(p,'rb') as f: entries=plistlib.load(f)
assert entries, 'No components were discovered'
for entry in entries:
    entry['BundleIsRelocatable']=False
    entry['BundleIsVersionChecked']=True
    entry['BundleOverwriteAction']='upgrade'
with open(p,'wb') as f: plistlib.dump(entries,f)
PY
pkgbuild --root "$stage" --component-plist "$outdir/components.plist" \
  --scripts "$outdir/scripts" --identifier audio.offgrid.thegroove.installer \
  --version "$version" --install-location / "$outdir/unsigned.pkg"
if "$release"; then
  pkg="$outdir/The_Groove_${version}_macOS_arm64_NOTARIZED.pkg"
  productsign --sign "$INSTALLER_SIGN_ID" "$outdir/unsigned.pkg" "$pkg"
  xcrun notarytool submit "$pkg" --keychain-profile "$NOTARY_PROFILE" --wait
  xcrun stapler staple "$pkg"
  xcrun stapler validate "$pkg"
  pkgutil --check-signature "$pkg"
  spctl --assess --type install --verbose=4 "$pkg"
else
  pkg="$outdir/The_Groove_${version}_macOS_arm64_BETA.pkg"
  mv "$outdir/unsigned.pkg" "$pkg"
  echo "BETA only: ad hoc plug-in signatures; installer unsigned and not notarized."
fi
shasum -a 256 "$pkg" > "$outdir/SHA256.txt"
printf '%s\n' "$pkg" > "$outdir/package-path.txt"
