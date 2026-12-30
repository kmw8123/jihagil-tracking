#!/bin/bash
set -euo pipefail
developer=$(python3 - <<'PY'
import pathlib,re
choices=[]
for app in pathlib.Path('/Applications').glob('Xcode_26*.app'):
    m=re.fullmatch(r'Xcode_(26(?:\.\d+)*)\.app', app.name)
    if m: choices.append((tuple(int(x) for x in m[1].split('.')), str(app)))
if not choices: raise SystemExit('A stable Xcode 26 installation is required.')
print(max(choices)[1]+'/Contents/Developer')
PY
)
export DEVELOPER_DIR="$developer"
echo "DEVELOPER_DIR=$developer" >> "$GITHUB_ENV"
xcodebuild -version
export HOMEBREW_NO_AUTO_UPDATE=1
command -v xcodegen >/dev/null || brew install xcodegen
xcodegen --version
bash prepare.sh
