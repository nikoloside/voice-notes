# Recording both sides (mic + speakers) / 同时录下你和对方

voice-notes can mix **your mic** and **what your Mac is playing** (a call,
a meeting, a video) into one recording — something Voice Memos cannot do.
With both sources captured separately, live recordings also get automatic
**Me / Them** speaker labels per segment.

## One-time macOS setup

1. Install the loopback driver:

   ```bash
   brew install blackhole-2ch
   ```

2. Open **Audio MIDI Setup** (Applications → Utilities) and click **+** →
   **Create Multi-Output Device**. Check BOTH:
   - your real output (MacBook Speakers *or* your headphones), and
   - **BlackHole 2ch**.

3. Select that Multi-Output Device as the system **output** (Control Center
   → Sound). Do this *especially* when wearing headphones — otherwise the
   far side of a call never reaches BlackHole and only your mic is recorded.

4. Record with voice-notes as usual (`capture_system = true` in
   `~/.config/voice-notes/config.toml`, the default). The session header
   shows `mic + speakers` when the loopback is live.

Caveat: with a Multi-Output Device, the volume keys can't change the volume
(pick the device again or adjust per-app). Switch the output back to your
speakers/headphones when you're done recording.

---

## 中文速记

1. `brew install blackhole-2ch`
2. 「音频 MIDI 设置」→ **+** → **创建多输出设备**，同时勾选
   **你的耳机（或扬声器）** 和 **BlackHole 2ch**
3. 控制中心 → 声音 → 输出选这个多输出设备（戴耳机时尤其要切，
   否则对方的声音进不了录音）
4. 正常用 voice-notes 录音即可；会话标注 `mic + speakers` 说明双路已生效，
   转录会自动标注 **我 / 对方**

注意：多输出设备下音量键无效，录完把输出切回耳机/扬声器即可。
