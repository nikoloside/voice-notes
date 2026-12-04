"""Give finished sessions an AI title made from their summary (the same last
step new sessions now run after summarizing).

Skips: titles renamed by hand (meta "title_manual"; older hand renames are
recognised by the indented meta.json that the rename button writes), failed
summaries, and sessions already retitled (unless --force). The old title is
kept in meta "original_title".

    python3 scripts/retitle.py --dry-run          # show what would change
    python3 scripts/retitle.py                    # every eligible session
    python3 scripts/retitle.py 20261128-192929 …  # named sessions
"""

import json
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice_notes import Summarizer, summary_failed  # noqa: E402

BASE = Path.home() / ".local/share/voice-notes/sessions"
CONFIG = Path.home() / ".config/voice-notes/config.toml"

flags = {a for a in sys.argv[1:] if a.startswith("--")}
names = [a for a in sys.argv[1:] if not a.startswith("--")]
dry, force = "--dry-run" in flags, "--force" in flags

cfg = tomllib.loads(CONFIG.read_text()).get("summary", {})
summarizer = Summarizer(**{k: cfg[k] for k in (
    "backend", "ollama_model", "ollama_url", "openai_url", "openai_model",
    "openai_api_key", "claude_url", "claude_model", "claude_api_key") if k in cfg})
if not summarizer.available():
    sys.exit("[retitle] no LLM backend reachable — nothing changed")


def one_page(summary: str) -> str:
    """The Layer 3 part of summary.md (before the Layer 2 divider)."""
    body = summary.split("\n---\n", 1)[0]
    return re.sub(r"\A# .*\n+(_.*_\n+)?", "", body)


targets = [BASE / n for n in names] if names else sorted(
    d for d in BASE.iterdir() if (d / "meta.json").exists())
changed = 0
for sd in targets:
    meta_p = sd / "meta.json"
    raw = meta_p.read_text()
    meta = json.loads(raw)
    if meta.get("status") != "done" or not (sd / "summary.md").exists() or summary_failed(sd):
        continue
    if meta.get("title_manual") or (raw.count("\n") > 1 and "title_generated" not in meta):
        if not meta.get("title_manual") and not dry:
            meta["title_manual"] = True
            meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        print(f"[retitle] {sd.name} keep (renamed by hand): {meta.get('title')}")
        continue
    if meta.get("title_generated") and not force:
        continue
    summary = (sd / "summary.md").read_text()
    try:
        title = summarizer.make_title(one_page(summary) or summary)
    except Exception as e:
        print(f"[retitle] {sd.name} FAILED: {e}")
        continue
    if not title:
        continue
    old = meta.get("title", "")
    print(f"[retitle] {sd.name}: {old[:40]!r} -> {title!r}", flush=True)
    if dry:
        continue
    meta.setdefault("original_title", old)
    meta["title"] = title
    meta["title_generated"] = True
    meta_p.write_text(json.dumps(meta, ensure_ascii=False))
    for name in ("summary.md", "notes.md"):
        p = sd / name
        if p.exists():
            lines = p.read_text().splitlines(keepends=True)
            if lines and lines[0].startswith("# "):
                first = lines[0]
                lines[0] = (first.replace(old, title, 1) if old and old in first
                            else f"# {title}\n")
                p.write_text("".join(lines))
    changed += 1
print(f"[retitle] done: {changed} retitled")
