"""Re-run Layer 2/3 for specific sessions (or every session that fell back to
the built-in extractive summary).

Layer 1 (transcript.md / notes.md) is never touched. The previous summary.md is
kept as summary.md.bak-<timestamp>. Aborts when no LLM is reachable rather than
silently producing another extractive summary -- that silent fallback is what
produced unusable notes in the first place.

    python3 scripts/resummarize.py --extractive        # every affected session
    python3 scripts/resummarize.py 20260828-153801 ...  # named sessions
"""

import json
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice_notes import (  # noqa: E402
    Summarizer, _layered_summaries, _summary_body, build_entities, summary_failed,
)
from rebuild_notes import rebuild_one  # noqa: E402

BASE = Path.home() / ".local/share/voice-notes/sessions"
CONFIG = Path.home() / ".config/voice-notes/config.toml"
MARK = "Built-in extractive summary"

args = [a for a in sys.argv[1:] if not a.startswith("--")]
want_extractive = "--extractive" in sys.argv[1:]

if want_extractive:
    targets = sorted(
        d for d in BASE.iterdir()
        if d.is_dir() and (d / "summary.md").exists()
        and summary_failed(d))           # 抽取版・「摘要失败」のもの
elif args:
    targets = [BASE / a for a in args]
else:
    sys.exit(__doc__)

missing = [t.name for t in targets if not (t / "transcript.md").exists()]
if missing:
    sys.exit(f"[resum] no transcript for: {', '.join(missing)}")

cfg = tomllib.loads(CONFIG.read_text()).get("summary", {})
summarizer = Summarizer(
    backend=cfg.get("backend", "auto"),
    ollama_model=cfg.get("ollama_model", "qwen2.5:7b"),
    ollama_url=cfg.get("ollama_url", "http://127.0.0.1:11434"),
    openai_url=cfg.get("openai_url", ""),
    openai_model=cfg.get("openai_model", ""),
    openai_api_key=cfg.get("openai_api_key", "lm-studio"),
    claude_url=cfg.get("claude_url", ""),
    claude_model=cfg.get("claude_model", ""),
    claude_api_key=cfg.get("claude_api_key", ""),
)
print(f"[resum] backend={summarizer.backend} openai={summarizer.openai_url} "
      f"model={summarizer.openai_model}", flush=True)
if not summarizer.available():
    sys.exit("[resum] ABORT: no LLM reachable. Start Tailscale / the Mac Studio "
             "server (or a local ollama) first — refusing to write another "
             "extractive summary.")

stamp = time.strftime("%Y%m%d-%H%M%S")
ok = failed = 0
for i, sd in enumerate(targets, 1):
    transcript = (sd / "transcript.md").read_text()
    meta = {}
    try:
        meta = json.loads((sd / "meta.json").read_text())
    except Exception:
        pass
    language = meta.get("language") or "zh"
    title = meta.get("title") or f"Session {sd.name}"
    print(f"[{i:02}/{len(targets)}] {sd.name}: '{title}' "
          f"({len(transcript)} chars)...", flush=True)

    old = (sd / "summary.md").read_text() if (sd / "summary.md").exists() else ""
    lines = old.splitlines()
    if len(lines) >= 3 and lines[0].startswith("# ") and lines[2].startswith("_"):
        head = f"{lines[0]}\n\n{lines[2]}\n\n"
    else:
        head = f"# {title}\n\n_resummarized_\n\n"

    layer2, layer3 = _layered_summaries(summarizer, transcript)
    if not layer2:
        print("    FAILED (empty Layer 2) — keeping existing summary.md", flush=True)
        failed += 1
        continue
    if old:
        (sd / f"summary.md.bak-{stamp}").write_text(old)
    (sd / "summary.md").write_text(head + _summary_body(layer2, layer3, language) + "\n")
    # notes.md（三層ビュー）も必ず作り直す。summary.md だけ直すと、
    # 画面上は古い Layer 2/3 のままで「何も変わっていない」ように見える。
    try:
        print(f"    {rebuild_one(sd)}", flush=True)
    except Exception as e:
        print(f"    notes.md rebuild failed ({e})", flush=True)
    try:
        build_entities(sd, summarizer, force=True)
    except Exception as e:
        print(f"    entities.json failed ({e})", flush=True)
    print(f"    OK: L2 {len(layer2)} chars, L3 {len(layer3)} chars", flush=True)
    ok += 1

print(f"[resum] done: {ok} ok, {failed} failed", flush=True)
