"""Rewrite notes.md in the current layer order (3 -> 2 -> 1), reusing raw
Layer 1 segments from chunks.json and the current Layer 2/3 from summary.md.
Writes only notes.md.

    python3 scripts/rebuild_notes.py [N]        # N most recent sessions
    python3 scripts/rebuild_notes.py 20260830-031000 ...   # named sessions

rebuild_one() is also imported by resummarize.py so that re-summarizing a
session always refreshes notes.md too -- summary.md alone looks updated while
the three-layer view still shows the old text.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice_notes import _running_notes_md  # noqa: E402

BASE = Path.home() / ".local/share/voice-notes/sessions"
L2_HEADINGS = ("# 详细总结（Layer 2）", "# 全文要約（Layer 2）", "# Full summary (Layer 2)")


def split_layers(summary_md: str) -> tuple[str, str]:
    """summary.md -> (layer2, layer3); head = first 3 lines + blank."""
    lines = summary_md.splitlines()
    body = "\n".join(lines[3:]).strip() if (
        len(lines) >= 3 and lines[0].startswith("# ") and lines[2].startswith("_")
    ) else summary_md.strip()
    for heading in L2_HEADINGS:
        if heading in body:
            l3_part, l2_part = body.split(heading, 1)
            l3 = re.sub(r"\n-{3,}\s*$", "", l3_part.rstrip()).strip()
            return l2_part.strip(), l3
    return "", body


def rebuild_one(sd: Path) -> str:
    """Rewrite one session's notes.md. Returns a one-line status string."""
    try:
        meta = json.loads((sd / "meta.json").read_text())
        records = json.loads((sd / "chunks.json").read_text())
    except Exception as e:
        return f"{sd.name}: unreadable meta/chunks ({e}), skip"
    if meta.get("status") != "done":
        return f"{sd.name}: status={meta.get('status')}, skip"
    segments = []
    for record in sorted(records, key=lambda r: int(r.get("index", 0))):
        for t, text in record.get("segments", []):
            if text:
                segments.append((float(t), str(text)))
    summary = (sd / "summary.md").read_text() if (sd / "summary.md").exists() else ""
    layer2, layer3 = split_layers(summary) if summary.strip() else ("", "")
    source = meta.get("source") or ("mic + speakers" if meta.get("system_audio") else "mic")
    (sd / "notes.md").write_text(_running_notes_md(
        meta.get("title") or sd.name, segments, "done",
        duration=meta.get("duration", ""), source=source,
        llm_layer2=layer2, llm_final=layer3,
        language=meta.get("language") or "zh",
    ))
    return (f"{sd.name}: notes.md rebuilt (L3 {len(layer3)} / L2 {len(layer2)} / "
            f"L1 {len(segments)} segs)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and not args[0].isdigit():
        sessions = [BASE / a for a in args]
    else:
        n = int(args[0]) if args else 20
        sessions = sorted(
            (d for d in BASE.iterdir() if d.is_dir() and (d / "chunks.json").exists()),
            key=lambda d: d.name, reverse=True,
        )[:n]
    done = skipped = 0
    for sd in sessions:
        line = rebuild_one(sd)
        print(line)
        done, skipped = (done + 1, skipped) if "rebuilt" in line else (done, skipped + 1)
    print(f"DONE: {done} rebuilt, {skipped} skipped")
