#!/usr/bin/env bash
# 配布物を作る。 app/release.sh
#
#   1. 同梱 Python を組み立てる（build-backend.sh）
#   2. cargo tauri build でアプリを作る
#   3. zip にまとめる
#
# **zip にするのは手抜きではない。** 署名していないアプリは dmg でも zip でも
# 同じように Gatekeeper に止められるので、配る側・受け取る側とも zip の方が簡単。
# dmg が要るときは最後に出る 1 行を自分の端末で流せば作れる。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd -P)"
TAURI="$HERE/src-tauri"
OUT="$HERE/dist-release"
APP_NAME="Voice Notes"

VERSION="$(python3 -c "import json;print(json.load(open('$TAURI/tauri.conf.json'))['version'])")"
ARCH="$(uname -m)"

echo "▶ 同梱 Python"
"$HERE/build-backend.sh"

echo "▶ アプリを作る（数分かかります）"
( cd "$TAURI" && cargo tauri build --bundles app )

APP="$TAURI/target/release/bundle/macos/$APP_NAME.app"
[[ -d "$APP" ]] || { echo "アプリが出来ていません: $APP" >&2; exit 1; }

# 中身の確認。ここが欠けたまま配ると、相手の環境でだけ動かない。
echo "▶ 中身を確かめる"
for f in "Contents/Resources/backend/python/bin/python3" \
         "Contents/Resources/backend/record_notes.py" \
         "Contents/Resources/backend/graph.html"; do
  [[ -e "$APP/$f" ]] || { echo "   足りない: $f" >&2; exit 1; }
done
plutil -extract NSMicrophoneUsageDescription raw "$APP/Contents/Info.plist" >/dev/null \
  || { echo "   マイクの用途説明が入っていません（録音が拒否されます）" >&2; exit 1; }
echo "   OK（$(du -sh "$APP" | cut -f1)）"

mkdir -p "$OUT"
ZIP="$OUT/${APP_NAME// /-}-${VERSION}-${ARCH}.zip"
rm -f "$ZIP"
echo "▶ zip にまとめる"
# ditto を使う。普通の zip だとアプリの中の記号リンクや実行権限が壊れる。
ditto -c -k --sequesterRsrc --keepParent "$APP" "$ZIP"
cp "$HERE/INSTALL.md" "$OUT/INSTALL.md"

echo
echo "出来上がり:"
echo "  $ZIP  （$(du -h "$ZIP" | cut -f1)）"
echo "  $OUT/INSTALL.md  （受け取る人に一緒に渡してください）"
echo
echo "dmg が要るなら、ご自分の端末で:"
echo "  cd '$TAURI' && cargo tauri build --bundles dmg"
