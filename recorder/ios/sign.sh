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
legacy_profile=""
cleanup() {
  security delete-keychain "$chain" >/dev/null 2>&1 || true
  if [[ -n "$profile" ]]; then rm -f "$profile"; fi
  if [[ -n "$legacy_profile" ]]; then rm -f "$legacy_profile"; fi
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
security import "$work/sign.p12" -P "$IOS_CERTIFICATE_PASSWORD" -T /usr/bin/codesign -f pkcs12 -k "$chain"
security set-key-partition-list -S apple-tool:,apple: -k "$pass" "$chain" >/dev/null
security list-keychains -d user -s "$chain"
security cms -D -i "$work/app.mobileprovision" > "$work/profile.plist"
security find-identity -v -p codesigning "$chain" > "$work/identities.txt"
uuid=$(python3 - "$work" <<'PY'
import datetime,hashlib,os,pathlib,plistlib,re,sys,uuid
root=pathlib.Path(sys.argv[1])
team=os.environ['IOS_TEAM_ID']
bundle=os.environ['IOS_BUNDLE_ID']
data=plistlib.loads((root/'profile.plist').read_bytes())
if str(uuid.UUID(data['UUID'])) != data['UUID'].lower():
    raise SystemExit('Invalid profile UUID')
if not data.get('Name') or '\n' in data['Name']:
    raise SystemExit('Missing or invalid provisioning profile name')
ent=data['Entitlements']
if team not in data['TeamIdentifier'] or ent.get('com.apple.developer.team-identifier') != team:
    raise SystemExit('Profile team mismatch')
if ent['application-identifier'].split('.',1)[-1] != bundle:
    raise SystemExit('Profile bundle mismatch')
if data['ExpirationDate'].replace(tzinfo=datetime.timezone.utc) <= datetime.datetime.now(datetime.timezone.utc):
    raise SystemExit('Provisioning profile expired')
if (data.get('ProvisionedDevices') or data.get('ProvisionsAllDevices') or
    ent.get('get-task-allow') or not ent.get('beta-reports-active')):
    raise SystemExit('Expected an App Store Connect distribution profile')
identities=set(re.findall(r'([A-F0-9]{40}) +"Apple Distribution:', (root/'identities.txt').read_text()))
certs={hashlib.sha1(c).hexdigest().upper() for c in data['DeveloperCertificates']}
if len(identities & certs) != 1:
    raise SystemExit('Expected exactly one valid Apple Distribution identity matching this profile')
opts=dict(method='app-store-connect',destination='export',signingStyle='manual',
    teamID=team,signingCertificate=next(iter(identities & certs)),provisioningProfiles={bundle:data['Name']},
    testFlightInternalTestingOnly=True,manageAppVersionAndBuildNumber=False)
(root/'options.plist').write_bytes(plistlib.dumps(opts))
print(data['UUID'])
PY
)
profile_name=$(/usr/libexec/PlistBuddy -c 'Print :Name' "$work/profile.plist")
dir="$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles"
legacy_dir="$HOME/Library/MobileDevice/Provisioning Profiles"
mkdir -p "$dir" "$legacy_dir"
test ! -e "$dir/$uuid.mobileprovision"
test ! -e "$legacy_dir/$uuid.mobileprovision"
profile="$dir/$uuid.mobileprovision"
legacy_profile="$legacy_dir/$uuid.mobileprovision"
cp "$work/app.mobileprovision" "$profile"
cp "$work/app.mobileprovision" "$legacy_profile"
unset IOS_CERTIFICATE_BASE64 IOS_CERTIFICATE_PASSWORD IOS_PROFILE_BASE64 ASC_PRIVATE_KEY_BASE64
xcodebuild -project Jihagil.xcodeproj -scheme Jihagil -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$work/Jihagil.xcarchive" \
  PRODUCT_BUNDLE_IDENTIFIER="$IOS_BUNDLE_ID" DEVELOPMENT_TEAM="$IOS_TEAM_ID" TARGETED_DEVICE_FAMILY=1 \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY="Apple Distribution" PROVISIONING_PROFILE_SPECIFIER="$profile_name" \
  CURRENT_PROJECT_VERSION="$GITHUB_RUN_NUMBER.$GITHUB_RUN_ATTEMPT" archive
xcodebuild -exportArchive -archivePath "$work/Jihagil.xcarchive" \
  -exportOptionsPlist "$work/options.plist" -exportPath "$work/export"
cd "$work"
shopt -s nullglob
ipas=("$work/export/"*.ipa)
if [[ ${#ipas[@]} -ne 1 ]]; then echo "Expected a single exported IPA" >&2; exit 1; fi
python3 - "${ipas[0]}" <<'PY'
import os, plistlib, re, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as ipa:
    infos = [n for n in ipa.namelist() if re.fullmatch(r'Payload/[^/]+\.app/Info\.plist', n)]
    if len(infos) != 1:
        raise SystemExit('Missing or ambiguous application bundle')
    info = plistlib.loads(ipa.read(infos[0]))
    if info['CFBundleIdentifier'] != os.environ['IOS_BUNDLE_ID'] or info.get('UIDeviceFamily') != [1]:
        raise SystemExit('Unexpected app ID or device family in exported iPhone IPA')
    print('Verified iPhone-only IPA', info['CFBundleShortVersionString'], info['CFBundleVersion'])
PY
export API_PRIVATE_KEYS_DIR="$work/private_keys"
args=(--type ios --file "${ipas[0]}" --apiKey "$ASC_KEY_ID" --apiIssuer "$ASC_ISSUER_ID")
# Some altool versions exit with status 0 even on a server-side 409.
deliver() {
  local action="$1" log="$work/$1.log"
  if ! xcrun altool "--${action}-app" "${args[@]}" >"$log" 2>&1; then
    cat "$log"
    return 1
  fi
  cat "$log"
  if grep -Eiq '(VERIFY|VALIDATION|UPLOAD) FAILED|ERROR:|STATE_ERROR|Failed to (validate|upload)|ITMS-[0-9]+: Invalid' "$log"; then
    echo "::error::App Store Connect rejected the $action step" >&2
    return 1
  fi
  if [[ "$action" == upload ]] && ! grep -Eiq 'upload(ed)? (succeeded|successful)|no errors uploading|delivery UUID|uploaded successfully' "$log"; then
    echo "::error::No upload acknowledgement. Check App Store Connect before retrying." >&2
    return 1
  fi
}
deliver validate
deliver upload
