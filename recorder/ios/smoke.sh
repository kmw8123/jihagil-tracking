#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
APP="$RUNNER_TEMP/sim-build/Build/Products/Debug-iphonesimulator/Jihagil.app"
test -f "$APP/PrivacyInfo.xcprivacy"
BUNDLE=$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$APP/Info.plist")
[[ "$BUNDLE" == kr.jihagil.recorder.sandbox ]] || { echo "Use the simulator sandbox ID"; exit 1; }
test -f "$APP/Assets.car"
# The build needs no Apple account. Apple silicon simulators use a local ad-hoc signature.
codesign --force --sign - "$APP"
SIM=$(xcrun simctl list devices available -j | python3 -c '
import json,sys
d=json.load(sys.stdin)["devices"]
ids=[(tuple(int(x) for x in k.split("iOS-")[1].split("-")),v["name"],v["udid"]) for k,devices in d.items() if "iOS-" in k for v in devices if v["name"].startswith("iPhone")]
if not ids: raise SystemExit("No iPhone simulator installed")
print(max(ids)[2])')
xcrun simctl bootstatus "$SIM" -b
xcrun simctl install "$SIM" "$APP"
touch "$RUNNER_TEMP/launch-start"
xcrun simctl launch "$SIM" "$BUNDLE" -RecorderSmoke
DATA=$(xcrun simctl get_app_container "$SIM" "$BUNDLE" data)
python3 check-smoke.py "$DATA/Documents" "$RUNNER_TEMP/launch-start"
xcrun simctl io "$SIM" screenshot "$RUNNER_TEMP/recorder-smoke.png"
xcrun simctl terminate "$SIM" "$BUNDLE"
