import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Wire compatibility tests for the semantic-keyframe channel. They run with
/// no screen capture, no microphone and no posted input.
@Suite struct SemanticFrameTests {
    /// `frame_codec.CROP_HEADER` on the brain is `struct.Struct(">iiii")`.
    @Test func cropPayloadMatchesPythonHeader() {
        let payload = ScreenCapturer.encodeCrop(rect: [3, 4, 5, 6], jpeg: Data([0xff, 0xd8]))
        let bytes = [UInt8](payload)
        #expect(bytes.count == 18)
        #expect(Array(bytes[0..<16]) == [0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6])
        #expect(Array(bytes[16...]) == [0xff, 0xd8])
    }

    @Test func cropRectClampsToTheFrameAndRejectsHeartbeats() throws {
        let c = ScreenCapturer(options: CaptureOptions(), clock: SessionClock()) { _ in }
        #expect(c.cropRect([-5, -5, 100, 100], width: 64, height: 48) == [0, 0, 64, 48])
        #expect(c.cropRect([10, 10, 20, 20], width: 64, height: 48) == [10, 10, 20, 20])
        #expect(c.cropRect([], width: 64, height: 48) == nil)
    }

    @Test func metadataCarriesRoleAndCadence() {
        let display = DisplayGeometry(id: 3, x: 0, y: 0, widthPt: 320, heightPt: 240, scale: 1)
        let f = CapturedFrame(jpeg: Data([0xff, 0xd8]), seq: 9, ts: 1, width: 320, height: 240,
                              display: display, changedRect: [1, 2, 3, 4], role: .delta,
                              mediaKind: .jpegCrop, payload: Data([0]), keyInterval: 8)
        #expect(f.meta.frame_role == "delta")
        #expect(f.meta.key_interval == 8)
        #expect(f.wirePayload == Data([0]))
        #expect(f.mediaKind == .jpegCrop)
    }

    @Test func legacyFrameIsAKeyframe() {
        let display = DisplayGeometry(id: 3, x: 0, y: 0, widthPt: 320, heightPt: 240, scale: 1)
        let f = CapturedFrame(jpeg: Data([0xff, 0xd8]), seq: 1, ts: 1, width: 320, height: 240, display: display)
        #expect(f.meta.frame_role == "key")
        #expect(f.meta.key_interval == 1)
        #expect(f.mediaKind == .jpeg)
        #expect(f.wirePayload == f.jpeg)
    }
}
