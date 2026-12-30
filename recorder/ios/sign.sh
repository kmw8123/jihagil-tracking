#!/bin/bash
# Only the manually approved default-branch TestFlight job should run this script.
set -euo pipefail
umask 077
: "${IOS_TEAM_ID:?Missing IOS_TEAM_ID}" "${IOS_BUNDLE_ID:?Missing IOS_BUNDLE_ID}"
: "${IOS_CERTIFICATE_BASE64:?Missing IOS_CERTIFICATE_BASE64}" "${IOS_CERTIFICATE_PASSWORD:?Missing IOS_CERTIFICATE_PASSWORD}"
: "${IOS_PROFILE_BASE64:?Missing IOS_PROFILE_BASE64}" "${ASC_KEY_ID:?Missing ASC_KEY_ID}"
: "${ASC_ISSUER_ID:?Missing ASC_ISSUER_ID}" "${ASC_PRIVATE_KEY_BASE64:?Missing ASC_PRIVATE_KEY_BASE64}"
[[ "$ASC_KEY_ID" =~ ^[A-Za-z0-9]+$ ]]
[[ "$IOS_BUNDLE_ID" =~ ^[A-Za-z0-9.-]+$ ]]
work=$(mktemp -d "$RUNNER_TEMP/recorder-sign.XXXXXX")
chain="$work/sign.keychain-db"
pass=$(openssl rand -hex 24)
profile=""
cleanup() {
  security delete-keychain "$chain" >/dev/null 2>&1 || true
  if [[ -n "$profile" ]]; then rm -f "$profile"; fi
  rm -rf "$work"
}
trap cleanup EXIT
printf '%s' "$IOS_CERTIFICATE_BASE64" | base64 -D > "$work/sign.p12"
printf '%s' "$IOS_PROFILE_BASE64" | base64 -D > "$work/app.mobileprovision"
mkdir "$work/private_keys"
printf '%s' "$ASC_PRIVATE_KEY_BASE64" | base64 -D > "$work/private_keys/AuthKey_$ASC_KEY_ID.p8"
security create-keychain -p "$pass" "$chain"
security set-keychain-settings -lut 3600 "$chain"
security unlock-keychain -p "$pass" "$chain"
security import "$work/sign.p12" -P "$IOS_CERTIFICATE_PASSWORD" -A -t cert -f pkcs12 -k "$chain"
security set-key-partition-list -S apple-tool:,apple: -k "$pass" "$chain" >/dev/null
security list-keychains -d user -s "$chain"
security cms -D -i "$work/app.mobileprovision" > "$work/profile.plist"
uuid=$(python3 - "$work" <<'PY'
import os,pathlib,plistlib,sys,uuid
root=pathlib.Path(sys.argv[1])
team=os.environ['IOS_TEAM_ID']
bundle=os.environ['IOS_BUNDLE_ID']
data=plistlib.loads((root/'profile.plist').read_bytes())
profile=str(uuid.UUID(data['UUID'])).upper()
assert team in data['TeamIdentifier']
assert data['Entitlements']['application-identifier'].endswith('.'+bundle)
assert not data.get('ProvisionedDevices') and not data['Entitlements'].get('get-task-allow',False)
opts=dict(method='app-store-connect',destination='export',signingStyle='manual',
    teamID=team,signingCertificate='Apple Distribution',provisioningProfiles={bundle:profile},
    manageAppVersionAndBuildNumber=False)
(root/'options.plist').write_bytes(plistlib.dumps(opts))
print(profile)
PY
)
dir="$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles"
mkdir -p "$dir"
test ! -e "$dir/$uuid.mobileprovision"
profile="$dir/$uuid.mobileprovision"
cp "$work/app.mobileprovision" "$profile"
unset IOS_CERTIFICATE_BASE64 IOS_CERTIFICATE_PASSWORD IOS_PROFILE_BASE64 ASC_PRIVATE_KEY_BASE64
xcodebuild -project Jihagil.xcodeproj -scheme Jihagil -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$work/Jihagil.xcarchive" \
  PRODUCT_BUNDLE_IDENTIFIER="$IOS_BUNDLE_ID" DEVELOPMENT_TEAM="$IOS_TEAM_ID" \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY="Apple Distribution" PROVISIONING_PROFILE_SPECIFIER="$uuid" \
  CURRENT_PROJECT_VERSION="$GITHUB_RUN_NUMBER.$GITHUB_RUN_ATTEMPT" archive
xcodebuild -exportArchive -archivePath "$work/Jihagil.xcarchive" \
  -exportOptionsPlist "$work/options.plist" -exportPath "$work/export"
cd "$work"
API_PRIVATE_KEYS_DIR="$work/private_keys" xcrun altool --upload-app --type ios \
  --file "$work/export/Jihagil.ipa" --apiKey "$ASC_KEY_ID" --apiIssuer "$ASC_ISSUER_ID"
