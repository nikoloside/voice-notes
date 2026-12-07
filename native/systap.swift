// systap — stream what the Mac is playing (any output: speakers, Bluetooth
// earphones…) to stdout as raw float32 mono, using a Core Audio process tap
// (macOS 14.2+). No BlackHole / Multi-Output Device needed, and the output
// device is left alone. First line on stderr: "rate <Hz>".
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

FileHandle.standardError.write("rate \(Int(fmt.mSampleRate))\n".data(using: .utf8)!)
let out = FileHandle.standardOutput
let chans = Int(max(1, fmt.mChannelsPerFrame))
let q = DispatchQueue(label: "systap")
var procID: AudioDeviceIOProcID?
err = AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, q) { _, inData, _, _, _ in
    let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inData))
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
    mono.withUnsafeBufferPointer { bp in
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
