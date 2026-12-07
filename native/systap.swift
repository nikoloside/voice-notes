// systap — stream what the Mac is playing (any output: speakers, Bluetooth
// earphones…) to stdout as raw float32 mono, using a Core Audio process tap
// (macOS 14.2+). No BlackHole / Multi-Output Device needed, and the output
// device is left alone. Output is always 16 kHz (Bluetooth earphones switch
// between 16k call mode and 48k; we follow the device rate and resample).
// stderr: "rate 16000", then "device <name>" (again whenever it changes).
// Build: swiftc -O -o systap systap.swift
import AudioToolbox
import CoreAudio
import Foundation

func fail(_ msg: String, _ err: OSStatus = 0) -> Never {
    FileHandle.standardError.write("systap: \(msg) (\(err))\n".data(using: .utf8)!)
    exit(1)
}

func prop<T>(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector, _ initial: T) -> T {
    var addr = AudioObjectPropertyAddress(mSelector: sel, mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var v = initial
    var size = UInt32(MemoryLayout<T>.size)
    let err = AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &v)
    if err != noErr { fail("get property \(sel)", err) }
    return v
}

let outDev: AudioObjectID = prop(AudioObjectID(kAudioObjectSystemObject),
                                 kAudioHardwarePropertyDefaultSystemOutputDevice, AudioObjectID(0))
let outUID: CFString = prop(outDev, kAudioDevicePropertyDeviceUID, "" as CFString)
let outName: CFString = prop(outDev, kAudioObjectPropertyName, "" as CFString)
let OUT_RATE = 16000.0

let desc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
desc.uuid = UUID()
desc.muteBehavior = .unmuted
desc.isPrivate = true
var tapID = AudioObjectID(kAudioObjectUnknown)
var err = AudioHardwareCreateProcessTap(desc, &tapID)
if err != noErr { fail("create tap (allow System Audio Recording in Privacy settings)", err) }

let fmt: AudioStreamBasicDescription = prop(tapID, kAudioTapPropertyFormat, AudioStreamBasicDescription())

let agg: [String: Any] = [
    kAudioAggregateDeviceNameKey: "voice-notes-systap",
    kAudioAggregateDeviceUIDKey: UUID().uuidString,
    kAudioAggregateDeviceMainSubDeviceKey: outUID as String,
    kAudioAggregateDeviceIsPrivateKey: true,
    kAudioAggregateDeviceIsStackedKey: false,
    kAudioAggregateDeviceTapAutoStartKey: true,
    kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outUID as String]],
    kAudioAggregateDeviceTapListKey: [[kAudioSubTapDriftCompensationKey: true,
                                       kAudioSubTapUIDKey: desc.uuid.uuidString]],
]
var aggID = AudioObjectID(kAudioObjectUnknown)
err = AudioHardwareCreateAggregateDevice(agg as CFDictionary, &aggID)
if err != noErr { AudioHardwareDestroyProcessTap(tapID); fail("create aggregate device", err) }

func cleanup() {
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
}

var curRate: Float64 = prop(aggID, kAudioDevicePropertyNominalSampleRate, Float64(0))
if curRate <= 0 { curRate = fmt.mSampleRate }
if ProcessInfo.processInfo.environment["SYSTAP_DEBUG"] != nil {
    FileHandle.standardError.write("fmt rate=\(fmt.mSampleRate) ch=\(fmt.mChannelsPerFrame) flags=\(fmt.mFormatFlags) agg=\(curRate)\n".data(using: .utf8)!)
}
FileHandle.standardError.write("rate \(Int(OUT_RATE))\ndevice \(outName)\t\(Int(curRate))\n".data(using: .utf8)!)
var rateAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                          mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
AudioObjectAddPropertyListenerBlock(aggID, &rateAddr, nil) { _, _ in
    let r: Float64 = prop(aggID, kAudioDevicePropertyNominalSampleRate, Float64(0))
    if r > 0 { curRate = r }
}
// default output changed (earphones connected / removed) → exit; the caller restarts us
var outAddr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultSystemOutputDevice,
                                         mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &outAddr, nil) { _, _ in
    FileHandle.standardError.write("output-changed\n".data(using: .utf8)!)
    cleanup(); exit(3)
}
let out = FileHandle.standardOutput
let chans = Int(max(1, fmt.mChannelsPerFrame))
let q = DispatchQueue(label: "systap")
var procID: AudioDeviceIOProcID?
var phase = 0.0
var dbg = ProcessInfo.processInfo.environment["SYSTAP_DEBUG"] != nil ? 3 : 0
err = AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, q) { _, inData, _, _, _ in
    let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inData))
    if dbg > 0 {
        dbg -= 1
        var line = "cb bufs=\(abl.count)"
        for b in abl { line += " ch=\(b.mNumberChannels) bytes=\(b.mDataByteSize)" }
        FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
    }
    guard let b = abl.first, let p = b.mData else { return }
    let n = Int(b.mDataByteSize) / MemoryLayout<Float32>.size
    let src = p.assumingMemoryBound(to: Float32.self)
    // interleaved → mono (non-interleaved tap gives one buffer per channel; use the first)
    let ch = abl.count == 1 ? chans : 1
    let frames = n / ch
    var mono = [Float32](repeating: 0, count: frames)
    for i in 0..<frames {
        var s: Float32 = 0
        for c in 0..<ch { s += src[i * ch + c] }
        mono[i] = s / Float32(ch)
    }
    // resample to 16 kHz (linear; carry the fractional position across blocks)
    let step = curRate / OUT_RATE
    var res = [Float32]()
    res.reserveCapacity(Int(Double(frames) / step) + 2)
    var pos = phase
    while pos < Double(frames - 1) {
        let k = Int(pos), f = Float32(pos - Double(k))
        res.append(mono[k] * (1 - f) + mono[k + 1] * f)
        pos += step
    }
    phase = pos - Double(frames)
    if phase < 0 { phase = 0 }
    res.withUnsafeBufferPointer { bp in
        do { try out.write(contentsOf: Data(buffer: bp)) } catch { cleanup(); exit(0) }   // reader went away
    }
}
if err != noErr { cleanup(); fail("create IO proc", err) }
err = AudioDeviceStart(aggID, procID)
if err != noErr { cleanup(); fail("start", err) }

signal(SIGPIPE, SIG_IGN)
for s in [SIGINT, SIGTERM] {
    signal(s, SIG_IGN)
    let src = DispatchSource.makeSignalSource(signal: s, queue: .main)
    src.setEventHandler { AudioDeviceStop(aggID, procID); cleanup(); exit(0) }
    src.resume()
    _ = Unmanaged.passRetained(src)
}
dispatchMain()
