import CoreMedia
import Foundation
import VideoToolbox

/// Hardware H.265 encoder for the semantic-keyframe capture channel.
///
/// VideoToolbox runs on the Apple Silicon media engine, so encoding a 1280 px
/// frame costs very little CPU. The encoder is synchronous on the caller's
/// (capture) queue: ScreenCaptureKit already caps the rate, and RealTime +
/// no frame reordering keeps latency under one frame.
///
/// Output is Annex-B HEVC: a keyframe carries SPS/PPS + IDR; a delta carries
/// only the changed macroblocks, referencing the previous keyframe. The brain
/// decodes both into JPEG, plans only on keyframes.
public final class H265Encoder {
    /// One encoded access unit, ready for the wire.
    public struct EncodedFrame: Sendable {
        public var data: Data
        public var isKeyframe: Bool
        public init(data: Data, isKeyframe: Bool) {
            self.data = data
            self.isKeyframe = isKeyframe
        }
    }

    public struct Options: Sendable {
        public var width: Int
        public var height: Int
        public var keyInterval: Int
        public var bitrate: Int  // bits per second
        public init(width: Int, height: Int, keyInterval: Int = 8, bitrate: Int = 1_500_000) {
            self.width = width
            self.height = height
            self.keyInterval = max(1, keyInterval)
            self.bitrate = bitrate
        }
    }

    private var session: VTCompressionSession?
    private let options: Options
    private let resultLock = NSLock()
    private let emitted = DispatchSemaphore(value: 0)
    private var pending: EncodedFrame?
    private var lastError: String?

    public init(options: Options) {
        self.options = options
    }

    deinit {
        if let s = session { VTCompressionSessionInvalidate(s) }
    }

    /// Create the compression session. Safe to call repeatedly.
    public func start() -> Bool {
        guard session == nil else { return true }
        var s: VTCompressionSession?
        let status = VTCompressionSessionCreate(
            allocator: nil,
            width: Int32(options.width),
            height: Int32(options.height),
            codecType: kCMVideoCodecType_HEVC,
            encoderSpecification: nil,
            imageBufferAttributes: nil,
            compressedDataAllocator: nil,
            outputCallback: nil,
            refcon: nil,
            compressionSessionOut: &s
        )
        guard status == noErr, let s else {
            lastError = "VTCompressionSessionCreate failed: \(status)"
            return false
        }
        session = s
        configure(s)
        return true
    }

    private func configure(_ s: VTCompressionSession) {
        // Real-time, no reordering: a frame in produces a sample out, now.
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_MaxKeyFrameInterval,
                             value: options.keyInterval as CFNumber)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AverageBitRate,
                             value: options.bitrate as CFNumber)
        // 8-bit Main profile matches the 32BGRA pixels ScreenCaptureKit sends.
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_ProfileLevel,
                             value: kVTProfileLevel_HEVC_Main_AutoLevel)
        VTCompressionSessionPrepareToEncodeFrames(s)
    }

    /// Force the next frame to be an IDR (a semantic keyframe). Used on the
    /// first frame, after a resize/display switch and on the key cadence.
    public func requestKeyframe() {
        pendingForceKey = true
    }

    private var pendingForceKey = false

    /// Encode one pixel buffer and wait for its access unit. Returns nil on
    /// any failure so the caller can fall back to the JPEG channel.
    public func encode(_ pixelBuffer: CVPixelBuffer, pts: CMTime) -> EncodedFrame? {
        guard let s = session else { return nil }
        resultLock.lock(); pending = nil; resultLock.unlock()
        let forceKey = pendingForceKey
        pendingForceKey = false
        let props: CFDictionary? = forceKey
            ? [kVTEncodeFrameOptionKey_ForceKeyFrame as String: true] as CFDictionary
            : nil
        let status = VTCompressionSessionEncodeFrame(
            s,
            imageBuffer: pixelBuffer,
            presentationTimeStamp: pts,
            duration: .invalid,
            frameProperties: props,
            infoFlagsOut: nil
        ) { status, _, sampleBuffer in
            defer { self.emitted.signal() }
            guard status == noErr, let sample = sampleBuffer,
                  let data = Self.annexBData(sample) else { return }
            let frame = EncodedFrame(data: data, isKeyframe: Self.isKeyframe(sample))
            self.resultLock.lock()
            self.pending = frame
            self.resultLock.unlock()
        }
        guard status == noErr else {
            lastError = "VTCompressionSessionEncodeFrame failed: \(status)"
            return nil
        }
        guard emitted.wait(timeout: .now() + 0.5) == .success else {
            lastError = "VTCompressionSessionEncodeFrame timed out"
            return nil
        }
        resultLock.lock(); let out = pending; pending = nil; resultLock.unlock()
        return out
    }

    public func flush() {
        guard let s = session else { return }
        VTCompressionSessionCompleteFrames(s, untilPresentationTimeStamp: .positiveInfinity)
    }

    /// Throw away the current session (e.g. after a resolution change).
    public func reset() {
        if let s = session { VTCompressionSessionInvalidate(s) }
        session = nil
        pendingForceKey = false
        _ = start()
    }

    public var diagnostics: String { lastError ?? "ok" }

    // MARK: - sample buffer helpers

    private static func isKeyframe(_ sample: CMSampleBuffer) -> Bool {
        guard let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false),
              let dict = (attachments as? [CFDictionary])?.first else { return false }
        // A sample without kCMSampleAttachmentKey_NotSync is a sync (key) frame.
        return (dict as NSDictionary)[kCMSampleAttachmentKey_NotSync as String] == nil
    }

    /// AVCC -> Annex-B: insert start codes and prepend HEVC parameter sets on
    /// keyframes. This is what PyAV / ffmpeg expects from an elementary stream.
    private static func annexBData(_ sample: CMSampleBuffer) -> Data? {
        let startCode: [UInt8] = [0x00, 0x00, 0x00, 0x01]
        var out = Data()
        let isKey = isKeyframe(sample)

        if let desc = CMSampleBufferGetFormatDescription(sample), isKey {
            var count = 0
            var nalLength: Int32 = 0
            guard CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                desc, parameterSetIndex: 0, parameterSetPointerOut: nil, parameterSetSizeOut: nil,
                parameterSetCountOut: &count, nalUnitHeaderLengthOut: &nalLength
            ) == noErr else { return nil }
            for i in 0..<count {
                var pointer: UnsafePointer<UInt8>?
                var size = 0
                guard CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                    desc, parameterSetIndex: i, parameterSetPointerOut: &pointer,
                    parameterSetSizeOut: &size, parameterSetCountOut: nil,
                    nalUnitHeaderLengthOut: nil
                ) == noErr, let p = pointer else { continue }
                out.append(contentsOf: startCode)
                out.append(Data(bytes: p, count: size))
            }
        }

        guard let block = CMSampleBufferGetDataBuffer(sample) else { return nil }
        var length: Int = 0
        var pointer: UnsafeMutablePointer<CChar>?
        guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil,
                                          totalLengthOut: &length, dataPointerOut: &pointer) == noErr,
              let p = pointer else { return nil }
        let bytes = UnsafeRawPointer(p).assumingMemoryBound(to: UInt8.self)
        let raw = Data(bytes: bytes, count: length)

        var offset = 0
        while offset + 4 <= raw.count {
            var nalLen: UInt32 = 0
            for i in 0..<4 { nalLen = (nalLen << 8) | UInt32(raw[offset + i]) }
            offset += 4
            let n = Int(nalLen)
            guard n > 0, offset + n <= raw.count else { break }
            out.append(contentsOf: startCode)
            out.append(raw.subdata(in: offset..<(offset + n)))
            offset += n
        }
        return out.isEmpty ? nil : out
    }
}
