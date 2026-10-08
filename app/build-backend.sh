#!/usr/bin/env bash
# アプリに同梱する Python 一式を作る。
#
# **なぜ .venv をそのまま入れないか：** venv は作った時のシステム Python の
# 絶対パスを内部に持っているので、別のマシンへ持っていくと動かない。
# 配布するなら、場所を選ばない Python を同梱するしかない。
#
# ここで使うのは python-build-standalone（astral 配布の再配置可能な CPython）。
# 展開してどこに置いても動き、その中へ依存をそのまま入れられる。
#
# 出来上がり：app/src-tauri/backend/
#   python/          再配置可能な CPython（依存もこの中）
#   *.py, graph.html バックエンド本体
#
# 使い方： app/build-backend.sh [--clean]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(cd "$HERE/.." && pwd -P)"
OUT="$HERE/src-tauri/backend"
CACHE="$HERE/.build-cache"

PY_VERSION="3.12.15"
PY_TAG="20261003"
case "$(uname -m)" in
  arm64)  PY_ARCH="aarch64-apple-darwin" ;;
  x86_64) PY_ARCH="x86_64-apple-darwin"  ;;
  *) echo "未対応の CPU: $(uname -m)" >&2; exit 1 ;;
esac
PY_FILE="cpython-${PY_VERSION}+${PY_TAG}-${PY_ARCH}-install_only_stripped.tar.gz"
PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PY_TAG}/${PY_FILE//+/%2B}"

[[ "${1:-}" == "--clean" ]] && rm -rf "$OUT"
mkdir -p "$CACHE" "$OUT"

# **何度でも流せるようにしておく。** 一度組み立てたあとは pip を消しているので、
# そのまま入れ直そうとすると「No module named pip」で止まる（実際に踏んだ）。
# 既に出来上がっているなら、作り直さずバックエンド本体だけ入れ替える。
ready=0
if [[ -x "$OUT/python/bin/python3" ]]; then
  if "$OUT/python/bin/python3" -c "import faster_whisper, sounddevice, numpy" 2>/dev/null; then
    ready=1
  fi
fi
if [[ $ready -eq 1 ]]; then
  echo "▶ 同梱 Python は出来ている（作り直さない）"
else
  rm -rf "$OUT/python"      # 中途半端な状態が残っていても作り直せるように

# ---- 1. 再配置可能な CPython ----
if [[ ! -f "$CACHE/$PY_FILE" ]]; then
  echo "▶ CPython ${PY_VERSION} を取得（約 25 MB）"
  curl -fL --progress-bar -o "$CACHE/$PY_FILE.part" "$PY_URL"
  mv "$CACHE/$PY_FILE.part" "$CACHE/$PY_FILE"
fi
  echo "▶ 展開"
  tar -xzf "$CACHE/$PY_FILE" -C "$OUT"          # python/ が出来る
  PY="$OUT/python/bin/python3"

# ---- 2. 依存 ----
# 開発用の .venv には配布に要らないものが入っている（MCP サーバ、PyObjC、
# pip、cryptography など）。**ここでは実際に使うものだけ**を入れ直す。
echo "▶ 依存を入れる"
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet \
  "faster-whisper>=1.0.3" \
  "sounddevice>=0.4.6" \
  "numpy>=1.26"

# ---- 3. 要らないものを落とす ----
# 配布サイズのため。消すのは **実行に使わないもの** だけ。
echo "▶ 不要なものを削る"
SP="$(cd "$OUT/python/lib/python3."*"/site-packages" && pwd -P)"
rm -rf "$SP"/pip "$SP"/pip-* "$SP"/setuptools "$SP"/setuptools-* "$SP"/pkg_resources
find "$OUT/python" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$OUT/python" -name "*.pyc" -delete 2>/dev/null || true
find "$SP" -type d -name "tests" -prune -exec rm -rf {} + 2>/dev/null || true
find "$SP" -type d -name "test" -prune -exec rm -rf {} + 2>/dev/null || true
fi

# ---- 4. バックエンド本体 ----
# ここは毎回入れ替える。.py を直したのに古いものが入ったまま、を防ぐ。
echo "▶ バックエンドを置く"
for f in record_notes.py voice_notes.py graph_build.py graph.html; do
  cp "$ROOT/$f" "$OUT/$f"
done

# ---- 5. 確認 ----
# ここで落ちるなら配布物も落ちる。黙って出来上がったことにしない。
echo "▶ 同梱した Python で読み込めるか確かめる"
( cd "$OUT" && ./python/bin/python3 -c "
import faster_whisper, sounddevice, numpy, sys
sys.path.insert(0, '.')
import voice_notes, graph_build
print('  OK', sys.version.split()[0], '/ faster-whisper', faster_whisper.__version__)
" )
echo "▶ 出来上がり: $(du -sh "$OUT" | cut -f1)  → $OUT"
