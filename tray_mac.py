#!/usr/bin/env python3
"""voice-notes macOS menu-bar indicator.

One glance answers two questions:
  1. Is voice-notes recording right now?     🎙 idle · 🔴 12:34 recording ·
                                             📝 summarizing
  2. Is ANYTHING holding the microphone?     👂 shown when some other app has
                                             an active capture (that's what
                                             makes macOS duck the speakers)

Decoupled from the recorder: polls the local HTTP API (:8765) and
`pmset -g assertions`, so it can start/stop independently.

Run:  .venv/bin/python tray_mac.py         (needs `pip install rumps`)
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request

import rumps

API = "http://127.0.0.1:8765"


def api(path: str, post: bool = False):
    req = urllib.request.Request(API + path, method="POST" if post else "GET")
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read().decode())


def mic_holders() -> list[str]:
    """Names of live processes with an active audio-in capture."""
    try:
        out = subprocess.run(["pmset", "-g", "assertions"],
                             capture_output=True, text=True, timeout=4).stdout
    except Exception:
        return []
    names = []
    block: list[str] = []
    for line in out.splitlines() + [""]:
        if "AudioTap" in line or "audio-in" in line or line.startswith("\t"):
            block.append(line)
            continue
        if any("audio-in" in b for b in block):
            m = re.search(r"Created for PID: (\d+)",
                          "\n".join(block))
            if m:
                p = subprocess.run(["ps", "-p", m.group(1), "-o", "comm="],
                                   capture_output=True, text=True)
                name = p.stdout.strip().split("/")[-1]
                if name:                       # dead pid -> stale, ignore
                    names.append(name)
        block = []
    return sorted(set(names))


class Tray(rumps.App):
    def __init__(self):
        super().__init__("🎙", quit_button=None)
        self.item_state = rumps.MenuItem("状态：…")
        self.item_mic = rumps.MenuItem("麦克风：空闲")
        self.item_start = rumps.MenuItem("● 开始录音", callback=self.start_rec)
        self.item_stop = rumps.MenuItem("■ 停止录音", callback=self.stop_rec)
        self.item_open = rumps.MenuItem(
            "打开笔记页", callback=lambda _:
            subprocess.run(["open", API + "/"]))
        self.menu = [self.item_state, self.item_mic, None,
                     self.item_start, self.item_stop, self.item_open, None,
                     rumps.MenuItem("退出", callback=lambda _: rumps.quit_application())]
        self._tick = 0
        self._holders: list[str] = []
        rumps.Timer(self.refresh, 2).start()

    def refresh(self, _=None):
        # every other tick (4 s) also check system-wide mic usage
        self._tick += 1
        if self._tick % 2 == 0:
            self._holders = mic_holders()

        rec = None
        state = "空闲"
        try:
            sessions = api("/api/sessions")
            for s in sessions:
                if s.get("status") == "recording":
                    rec = s
                elif s.get("status") == "summarizing":
                    state = "整理摘要中"
        except Exception:
            state = "服务未运行"

        others = [h for h in self._holders if not h.lower().startswith("python")]
        if rec:
            self.title = f"🔴 {rec.get('duration', '')}"
            state = "录音中 " + rec.get("duration", "")
        elif state == "整理摘要中":
            self.title = "📝"
        elif others:
            self.title = "👂"        # someone ELSE is holding the mic
        else:
            self.title = "🎙"
        self.item_state.title = "状态：" + state
        self.item_mic.title = ("麦克风：" + "、".join(others) + " 占用中"
                               if others else "麦克风：空闲")

    def start_rec(self, _):
        try:
            api("/api/start", post=True)
        except Exception as e:
            rumps.notification("voice-notes", "无法开始录音", str(e))

    def stop_rec(self, _):
        try:
            api("/api/stop", post=True)
        except Exception as e:
            rumps.notification("voice-notes", "无法停止", str(e))


if __name__ == "__main__":
    Tray().run()
