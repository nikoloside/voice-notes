"""Rewrite notes.md for the N most recent finished sessions in the current
layer order (3 -> 2 -> 1), reusing raw Layer 1 segments from chunks.json and
the current Layer 2/3 from summary.md. Writes only notes.md.
Run: .venv/bin/python scripts/rebuild_notes.py [N]
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice_notes import _running_notes_md  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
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


done = skipped = 0
sessions = sorted(
    (d for d in BASE.iterdir() if d.is_dir() and (d / "chunks.json").exists()),
    key=lambda d: d.name, reverse=True,
)[:N]
for sd in sessions:
    try:
        meta = json.loads((sd / "meta.json").read_text())
        records = json.loads((sd / "chunks.json").read_text())
    except Exception as e:
        print(f"{sd.name}: unreadable meta/chunks ({e}), skip")
        skipped += 1
        continue
    if meta.get("status") != "done":
        print(f"{sd.name}: status={meta.get('status')}, skip")
        skipped += 1
        continue
    segments = []
    for record in sorted(records, key=lambda r: int(r.get("index", 0))):
        for t, text in record.get("segments", []):
            if text:
                segments.append((float(t), str(text)))
    summary = (sd / "summary.md").read_text() if (sd / "summary.md").exists() else ""
    layer2, layer3 = split_layers(summary) if summary.strip() else ("", "")
    source = meta.get("source") or ("mic + speakers" if meta.get("system_audio") else "mic")
    md = _running_notes_md(
        meta.get("title") or sd.name, segments, "done",
        duration=meta.get("duration", ""), source=source,
        llm_layer2=layer2, llm_final=layer3,
        language=meta.get("language") or "zh",
    )
    (sd / "notes.md").write_text(md)
    print(f"{sd.name}: notes.md rebuilt (L3 {len(layer3)} / L2 {len(layer2)} / "
          f"L1 {len(segments)} segs)")
    done += 1
print(f"DONE: {done} rebuilt, {skipped} skipped")
