import AppKit
import AVFoundation
import CoreMedia
import Foundation
import ScreenCaptureKit

// Known music / media bundle prefixes & names to prioritize in the UI
let MUSIC_APP_HINTS: [String] = [
    "com.tencent.QQMusicMac",
    "com.netease.163music",
    "com.apple.Music",
    "com.spotify.client",
    "com.kugou",
    "com.kuwo",
    "tv.danmaku",
    "com.google.Chrome",
    "com.apple.Safari",
    "company.thebrowser.Browser",
    "com.microsoft.edgemac",
]

struct AppEntry: Codable {
    let name: String
    let bundleId: String
    let pid: Int32
    let isMusicApp: Bool
}

func isLikelyMusicApp(bundleId: String, name: String) -> Bool {
    let lowerB = bundleId.lowercased()
    let lowerN = name.lowercased()
    for hint in MUSIC_APP_HINTS {
        if lowerB.contains(hint.lowercased()) {
            return true
        }
    }
    return lowerN.contains("music") || lowerN.contains("音乐") || lowerN.contains("网易云")
        || lowerN.contains("qq") || lowerN.contains("spotify") || lowerN.contains("bilibili")
}

func listRunningApps() {
    let apps = NSWorkspace.shared.runningApplications
        .filter { $0.activationPolicy == .regular }
        .compactMap { app -> AppEntry? in
            guard let name = app.localizedName, let bid = app.bundleIdentifier else { return nil }
            return AppEntry(
                name: name,
                bundleId: bid,
                pid: app.processIdentifier,
                isMusicApp: isLikelyMusicApp(bundleId: bid, name: name)
            )
        }
        .sorted { a, b in
            if a.isMusicApp != b.isMusicApp { return a.isMusicApp }
            return a.name.localizedCaseInsensitiveCompare(b.name) == .orderedAscending
        }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted]
    if let data = try? encoder.encode(apps), let str = String(data: data, encoding: .utf8) {
        print(str)
    } else {
        print("[]")
    }
}

final class AudioStreamWriter: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let outputURL: URL
    private let writeQueue = DispatchQueue(label: "strumcraft.audio.write")
    private var audioFile: AVAudioFile?
    private var startTime: Date?
    private var lastReportTime: Date = .distantPast
    private(set) var framesWritten: Int64 = 0
    private(set) var sampleRate: Double = 44100.0
    private var stopped = false

    init(outputURL: URL) {
        self.outputURL = outputURL
        super.init()
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio, sampleBuffer.isValid else { return }
        guard let pcmBuffer = makePCMBuffer(from: sampleBuffer) else { return }

        writeQueue.sync {
            if self.stopped { return }
            if self.audioFile == nil {
                self.sampleRate = pcmBuffer.format.sampleRate
                let settings: [String: Any] = [
                    AVFormatIDKey: kAudioFormatLinearPCM,
                    AVSampleRateKey: pcmBuffer.format.sampleRate,
                    AVNumberOfChannelsKey: pcmBuffer.format.channelCount,
                    AVLinearPCMBitDepthKey: 16,
                    AVLinearPCMIsFloatKey: false,
                    AVLinearPCMIsBigEndianKey: false,
                    AVLinearPCMIsNonInterleaved: false,
                ]
                do {
                    if FileManager.default.fileExists(atPath: self.outputURL.path) {
                        try FileManager.default.removeItem(at: self.outputURL)
                    }
                    self.audioFile = try AVAudioFile(
                        forWriting: self.outputURL,
                        settings: settings,
                        commonFormat: pcmBuffer.format.commonFormat,
                        interleaved: pcmBuffer.format.isInterleaved
                    )
                    self.startTime = Date()
                    self.emitJSON(["status": "recording", "seconds": 0.0, "level": 0.0])
                } catch {
                    self.emitJSON(["error": "FILE_OPEN_FAILED", "message": error.localizedDescription])
                    return
                }
            }

            do {
                try self.audioFile?.write(from: pcmBuffer)
                self.framesWritten += Int64(pcmBuffer.frameLength)
            } catch {
                return
            }

            let now = Date()
            if now.timeIntervalSince(self.lastReportTime) >= 0.15 {
                self.lastReportTime = now
                let elapsed = Double(self.framesWritten) / max(1.0, self.sampleRate)
                let rms = self.computeRMS(pcmBuffer)
                self.emitJSON([
                    "status": "recording",
                    "seconds": (elapsed * 100).rounded() / 100,
                    "level": (rms * 1000).rounded() / 1000,
                ])
            }
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        emitJSON(["error": "STREAM_STOPPED", "message": error.localizedDescription])
    }

    func finishWriting() -> Double {
        return writeQueue.sync {
            self.stopped = true
            self.audioFile = nil
            return Double(self.framesWritten) / max(1.0, self.sampleRate)
        }
    }

    private func computeRMS(_ buffer: AVAudioPCMBuffer) -> Double {
        guard let chData = buffer.floatChannelData else { return 0.0 }
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return 0.0 }
        let ptr = chData[0]
        var sumSq: Double = 0.0
        let step = max(1, frames / 256)
        var count = 0
        var i = 0
        while i < frames {
            let v = Double(ptr[i])
            sumSq += v * v
            count += 1
            i += step
        }
        return min(1.0, sqrt(sumSq / Double(max(1, count))) * 2.5)
    }

    private func makePCMBuffer(from sampleBuffer: CMSampleBuffer) -> AVAudioPCMBuffer? {
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return nil
        }
        var asbd = asbdPtr.pointee
        guard let format = AVAudioFormat(streamDescription: &asbd) else { return nil }
        let numSamples = CMSampleBufferGetNumSamples(sampleBuffer)
        guard numSamples > 0,
              let pcmBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(numSamples)) else {
            return nil
        }
        pcmBuffer.frameLength = AVAudioFrameCount(numSamples)

        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(numSamples),
            into: pcmBuffer.mutableAudioBufferList
        )
        return status == noErr ? pcmBuffer : nil
    }

    private func emitJSON(_ obj: [String: Any]) {
        if let data = try? JSONSerialization.data(withJSONObject: obj),
           let s = String(data: data, encoding: .utf8) {
            print(s)
            fflush(stdout)
        }
    }
}

func emitErrorAndExit(_ code: String, _ message: String, exitCode: Int32 = 1) -> Never {
    let obj: [String: Any] = ["error": code, "message": message]
    if let data = try? JSONSerialization.data(withJSONObject: obj),
       let s = String(data: data, encoding: .utf8) {
        fputs(s + "\n", stderr)
    }
    exit(exitCode)
}

@main
struct StrumCraftAudioCapture {
    static func main() async {
        let args = CommandLine.arguments
        if args.contains("--list-apps") {
            listRunningApps()
            return
        }

        var outputPath: String?
        var bundleId: String?
        var maxSeconds: Double = 360.0

        var i = 1
        while i < args.count {
            switch args[i] {
            case "--output":
                if i + 1 < args.count { outputPath = args[i + 1]; i += 1 }
            case "--bundle-id":
                if i + 1 < args.count { bundleId = args[i + 1]; i += 1 }
            case "--max-seconds":
                if i + 1 < args.count, let v = Double(args[i + 1]) { maxSeconds = v; i += 1 }
            default:
                break
            }
            i += 1
        }

        guard let outStr = outputPath, !outStr.isEmpty else {
            emitErrorAndExit("INVALID_ARGS", "Usage: sc_audio_capture --list-apps | --output <wav> [--bundle-id <id>]")
        }

        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        } catch {
            emitErrorAndExit(
                "PERMISSION_DENIED",
                "请在 macOS「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」中勾选终端或 Python 后重试。原始错误：\(error.localizedDescription)",
                exitCode: 2
            )
        }

        guard let display = content.displays.first else {
            emitErrorAndExit("NO_DISPLAY", "未找到可用的显示设备用于 ScreenCaptureKit 音频采集。")
        }

        let filter: SCContentFilter
        if let bid = bundleId, !bid.isEmpty, bid.lowercased() != "all" {
            // Match both the main app and any audio/renderer helper subprocesses sharing the bundle prefix
            let matchedApps = content.applications.filter {
                $0.bundleIdentifier == bid || $0.bundleIdentifier.hasPrefix(bid + ".")
            }
            if !matchedApps.isEmpty {
                filter = SCContentFilter(display: display, including: matchedApps, exceptingWindows: [])
            } else {
                emitErrorAndExit("APP_NOT_FOUND", "未找到正在运行的目标应用（\(bid)），请先打开该音乐软件。")
            }
        } else {
            filter = SCContentFilter(display: display, excludingApplications: [], exceptingWindows: [])
        }

        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = 44100
        config.channelCount = 2
        // Minimal video footprint required by SCStream
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let outURL = URL(fileURLWithPath: outStr)
        let writer = AudioStreamWriter(outputURL: outURL)
        let stream = SCStream(filter: filter, configuration: config, delegate: writer)
        let sampleQueue = DispatchQueue(label: "strumcraft.sc.samples")

        do {
            try stream.addStreamOutput(writer, type: .audio, sampleHandlerQueue: sampleQueue)
            try await stream.startCapture()
        } catch {
            emitErrorAndExit(
                "CAPTURE_START_FAILED",
                "无法启动系统音频采集（请检查系统「屏幕与系统音频录制」权限）：\(error.localizedDescription)",
                exitCode: 2
            )
        }

        // Wait until SIGINT, SIGTERM, or maxSeconds
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        final class OnceLatch: @unchecked Sendable {
            private let lock = NSLock()
            private var done = false
            func fire(_ block: () -> Void) {
                lock.lock()
                defer { lock.unlock() }
                if !done {
                    done = true
                    block()
                }
            }
        }

        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let latch = OnceLatch()
            let finish: @Sendable () -> Void = {
                latch.fire { continuation.resume() }
            }

            let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
            sigInt.setEventHandler {
                sigInt.cancel()
                finish()
            }
            sigInt.resume()

            let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
            sigTerm.setEventHandler {
                sigTerm.cancel()
                finish()
            }
            sigTerm.resume()

            DispatchQueue.main.asyncAfter(deadline: .now() + maxSeconds) {
                sigInt.cancel()
                sigTerm.cancel()
                finish()
            }
        }

        try? await stream.stopCapture()
        let recordedSec = writer.finishWriting()
        let summary: [String: Any] = [
            "status": "stopped",
            "output": outStr,
            "seconds": (recordedSec * 100).rounded() / 100,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: summary),
           let s = String(data: data, encoding: .utf8) {
            print(s)
            fflush(stdout)
        }
    }
}
