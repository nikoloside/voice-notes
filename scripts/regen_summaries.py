"""Regenerate Layer 2/3 summaries for the N most recent sessions.

Keeps transcript.md / notes.md (raw Layer 1) untouched. Backs up summary.md to
summary.md.bak-deepseek before overwriting and skips sessions that already
have that backup (resumable). Rebuilds entities.json per session and the
shared alias table at the end. Run: .venv/bin/python scripts/regen_summaries.py [N]
"""

import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice_notes import (  # noqa: E402
    Summarizer, _layered_summaries, _summary_body,
    build_entities, build_entity_aliases,
)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
BASE = Path.home() / ".local/share/voice-notes/sessions"
CONFIG = Path.home() / ".config/voice-notes/config.toml"
BAK = "summary.md.bak-deepseek"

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
print(f"[regen] backend={summarizer.backend} openai={summarizer.openai_url} "
      f"model={summarizer.openai_model}", flush=True)
if not summarizer.available():
    sys.exit("[regen] ABORT: no LLM backend reachable — refusing to fall back "
             "to extractive summaries.")

sessions = sorted(
    (d for d in BASE.iterdir() if d.is_dir() and (d / "transcript.md").exists()),
    key=lambda d: d.name, reverse=True,
)[:N]
print(f"[regen] {len(sessions)} sessions to process", flush=True)

ok = failed = skipped = 0
for i, sd in enumerate(sessions, 1):
    if (sd / BAK).exists():
        print(f"[{i:02}/{len(sessions)}] {sd.name}: already regenerated, skip", flush=True)
        skipped += 1
        continue
    transcript = (sd / "transcript.md").read_text()
    if not transcript.strip():
        print(f"[{i:02}/{len(sessions)}] {sd.name}: empty transcript, skip", flush=True)
        skipped += 1
        continue
    meta = {}
    try:
        meta = json.loads((sd / "meta.json").read_text())
    except Exception:
        pass
    language = meta.get("language") or "zh"
    title = meta.get("title") or f"Session {sd.name}"
    print(f"[{i:02}/{len(sessions)}] {sd.name}: '{title}' lang={language} "
          f"({len(transcript)} chars)...", flush=True)

    old = (sd / "summary.md").read_text() if (sd / "summary.md").exists() else ""
    lines = old.splitlines()
    if len(lines) >= 3 and lines[0].startswith("# ") and lines[2].startswith("_"):
        head = f"{lines[0]}\n\n{lines[2]}\n\n"
    else:
        head = f"# {title}\n\n_regenerated summary_\n\n"

    layer2, layer3 = _layered_summaries(summarizer, transcript)
    if not layer2:
        print("    FAILED (empty Layer 2) — keeping existing summary.md", flush=True)
        failed += 1
        continue
    body = _summary_body(layer2, layer3, language)
    if old and not (sd / BAK).exists():
        (sd / BAK).write_text(old)
    (sd / "summary.md").write_text(head + body + "\n")
    try:
        build_entities(sd, summarizer, force=True)
    except Exception as e:
        print(f"    entities.json failed ({e})", flush=True)
    print(f"    OK: L2 {len(layer2)} chars, L3 {len(layer3)} chars", flush=True)
    ok += 1

print("[regen] rebuilding entity aliases...", flush=True)
try:
    build_entity_aliases(BASE, summarizer)
except Exception as e:
    print(f"[regen] alias rebuild failed ({e})", flush=True)
print(f"[regen] DONE: {ok} regenerated, {failed} failed, {skipped} skipped", flush=True)
