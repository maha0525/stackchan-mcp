#include "vad_gate.h"

#include <gtest/gtest.h>

namespace {

std::vector<int16_t> MakeTaggedFrame(int16_t tag) {
    return std::vector<int16_t>(4, tag);
}

} // namespace

TEST(WakeModeTest, RoundTripAndRejectInvalid) {
    WakeMode mode = WakeMode::kOff;
    EXPECT_TRUE(ParseWakeMode("wakenet", &mode));
    EXPECT_EQ(mode, WakeMode::kWakeNet);
    EXPECT_STREQ(WakeModeToString(mode), "wakenet");

    EXPECT_TRUE(ParseWakeMode("vad_gate", &mode));
    EXPECT_EQ(mode, WakeMode::kVadGate);
    EXPECT_STREQ(WakeModeToString(mode), "vad_gate");

    EXPECT_TRUE(ParseWakeMode("off", &mode));
    EXPECT_EQ(mode, WakeMode::kOff);
    EXPECT_STREQ(WakeModeToString(mode), "off");

    EXPECT_FALSE(ParseWakeMode("invalid", &mode));
    EXPECT_FALSE(ParseWakeMode("", &mode));
    EXPECT_FALSE(ParseWakeMode("vad_gate", nullptr));
}

TEST(VadGateTest, SilenceEmitsZeroFramesAndBoundsPreRoll) {
    VadGateConfig cfg;
    cfg.pre_roll_frames = 10;
    VadGate gate(cfg);

    for (int i = 0; i < 30; ++i) {
        auto out = gate.FeedFrame(MakeTaggedFrame(static_cast<int16_t>(i)), false);
        EXPECT_FALSE(out.emit_start);
        EXPECT_FALSE(out.emit_stop);
        EXPECT_TRUE(out.frames.empty());
    }
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);
    EXPECT_EQ(gate.pre_roll_size(), 10u);
}

TEST(VadGateTest, RejectsShortTransientBelowMinSpeech) {
    VadGateConfig cfg;
    cfg.pre_roll_frames = 6;
    cfg.min_speech_frames = 3;
    VadGate gate(cfg);

    // 2 speech frames (120 ms) followed by silence must NOT trigger capture.
    auto out1 = gate.FeedFrame(MakeTaggedFrame(1), true);
    auto out2 = gate.FeedFrame(MakeTaggedFrame(2), true);
    auto out3 = gate.FeedFrame(MakeTaggedFrame(3), false);

    EXPECT_FALSE(out1.emit_start);
    EXPECT_FALSE(out2.emit_start);
    EXPECT_FALSE(out3.emit_start);
    EXPECT_TRUE(out1.frames.empty());
    EXPECT_TRUE(out2.frames.empty());
    EXPECT_TRUE(out3.frames.empty());
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);
}

TEST(VadGateTest, EmitsPreRollOnDebounceAndStopsAfterSilenceTimeout) {
    VadGateConfig cfg;
    cfg.pre_roll_frames = 5;
    cfg.min_speech_frames = 3;
    cfg.silence_timeout_frames = 4;
    cfg.max_capture_frames = 50;
    VadGate gate(cfg);

    // Feed 6 silent frames: tags 0..5. Ring keeps 1..5, then speech adds 6,7,8 -> ring keeps 4,5,6,7,8.
    for (int i = 0; i < 6; ++i) {
        gate.FeedFrame(MakeTaggedFrame(static_cast<int16_t>(i)), false);
    }
    auto p1 = gate.FeedFrame(MakeTaggedFrame(6), true);
    auto p2 = gate.FeedFrame(MakeTaggedFrame(7), true);
    EXPECT_FALSE(p1.emit_start);
    EXPECT_FALSE(p2.emit_start);
    EXPECT_EQ(gate.state(), VadGateState::kSpeechPending);

    auto start_out = gate.FeedFrame(MakeTaggedFrame(8), true);
    ASSERT_TRUE(start_out.emit_start);
    EXPECT_FALSE(start_out.emit_stop);
    ASSERT_EQ(start_out.frames.size(), 5u);
    EXPECT_EQ(start_out.frames[0][0], 4);
    EXPECT_EQ(start_out.frames[1][0], 5);
    EXPECT_EQ(start_out.frames[2][0], 6);
    EXPECT_EQ(start_out.frames[3][0], 7);
    EXPECT_EQ(start_out.frames[4][0], 8);
    EXPECT_TRUE(gate.IsCapturing());

    // Brief pause (3 silent frames < 4) then resumed speech must NOT split clip.
    for (int i = 9; i < 12; ++i) {
        auto mid = gate.FeedFrame(MakeTaggedFrame(static_cast<int16_t>(i)), false);
        EXPECT_FALSE(mid.emit_stop);
        ASSERT_EQ(mid.frames.size(), 1u);
        EXPECT_EQ(mid.frames[0][0], i);
    }
    auto resume = gate.FeedFrame(MakeTaggedFrame(12), true);
    EXPECT_FALSE(resume.emit_stop);
    EXPECT_TRUE(gate.IsCapturing());

    // Now 4 consecutive silent frames end the utterance cleanly.
    for (int i = 0; i < 3; ++i) {
        auto s = gate.FeedFrame(MakeTaggedFrame(static_cast<int16_t>(20 + i)), false);
        EXPECT_FALSE(s.emit_stop);
    }
    auto end_out = gate.FeedFrame(MakeTaggedFrame(23), false);
    EXPECT_TRUE(end_out.emit_stop);
    EXPECT_FALSE(end_out.capped);
    ASSERT_EQ(end_out.frames.size(), 1u);
    EXPECT_EQ(end_out.frames[0][0], 23);
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);
    EXPECT_EQ(gate.pre_roll_size(), 0u);
}

TEST(VadGateTest, MaxCaptureCapEntersWaitSilenceUntilQuiet) {
    VadGateConfig cfg;
    cfg.pre_roll_frames = 3;
    cfg.min_speech_frames = 2;
    cfg.silence_timeout_frames = 10;
    cfg.max_capture_frames = 5;
    VadGate gate(cfg);

    gate.FeedFrame(MakeTaggedFrame(0), false);
    gate.FeedFrame(MakeTaggedFrame(1), true);
    auto start_out = gate.FeedFrame(MakeTaggedFrame(2), true);
    ASSERT_TRUE(start_out.emit_start);
    ASSERT_EQ(start_out.frames.size(), 3u); // tags 0, 1, 2 (captured = 3)

    auto f4 = gate.FeedFrame(MakeTaggedFrame(3), true); // captured = 4
    EXPECT_FALSE(f4.emit_stop);

    auto f5 = gate.FeedFrame(MakeTaggedFrame(4), true); // captured = 5 -> capped!
    EXPECT_TRUE(f5.emit_stop);
    EXPECT_TRUE(f5.capped);
    EXPECT_EQ(gate.state(), VadGateState::kWaitSilence);

    // Continuous speech must NOT re-trigger while in kWaitSilence.
    for (int i = 0; i < 10; ++i) {
        auto ignored = gate.FeedFrame(MakeTaggedFrame(100), true);
        EXPECT_FALSE(ignored.emit_start);
        EXPECT_TRUE(ignored.frames.empty());
    }
    EXPECT_EQ(gate.state(), VadGateState::kWaitSilence);

    // A silent frame exits kWaitSilence back to kIdleStandby.
    auto quiet = gate.FeedFrame(MakeTaggedFrame(200), false);
    EXPECT_FALSE(quiet.emit_start);
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);

    // Subsequent speech can now trigger normally.
    gate.FeedFrame(MakeTaggedFrame(201), true);
    auto next = gate.FeedFrame(MakeTaggedFrame(202), true);
    EXPECT_TRUE(next.emit_start);
}

TEST(VadGateTest, SuppressedTriggerDuringGuardOrDisconnect) {
    VadGateConfig cfg;
    cfg.pre_roll_frames = 4;
    cfg.min_speech_frames = 2;
    VadGate gate(cfg);

    for (int i = 0; i < 5; ++i) {
        auto out = gate.FeedFrame(MakeTaggedFrame(static_cast<int16_t>(i)), true, false);
        EXPECT_FALSE(out.emit_start);
        EXPECT_TRUE(out.frames.empty());
    }
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);

    // Triggering blocked mid-pending resets to idle.
    gate.FeedFrame(MakeTaggedFrame(10), true, true);
    EXPECT_EQ(gate.state(), VadGateState::kSpeechPending);
    auto cancelled = gate.FeedFrame(MakeTaggedFrame(11), true, false);
    EXPECT_FALSE(cancelled.emit_start);
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);
}

TEST(VadGateTest, ResetClearsPreRollAndCapturingState) {
    VadGateConfig cfg;
    cfg.pre_roll_frames = 4;
    cfg.min_speech_frames = 2;
    VadGate gate(cfg);

    gate.FeedFrame(MakeTaggedFrame(1), true);
    auto started = gate.FeedFrame(MakeTaggedFrame(2), true);
    ASSERT_TRUE(started.emit_start);
    EXPECT_TRUE(gate.IsCapturing());

    gate.Reset();
    EXPECT_EQ(gate.state(), VadGateState::kIdleStandby);
    EXPECT_EQ(gate.pre_roll_size(), 0u);
    EXPECT_FALSE(gate.IsCapturing());
}

TEST(VadGateTest, TimingConversionClampsAndAppliesDynamically) {
    EXPECT_EQ(ClampVadSilenceTimeoutMs(100), kVadGateMinSilenceTimeoutMs);
    EXPECT_EQ(ClampVadSilenceTimeoutMs(900), 900);
    EXPECT_EQ(ClampVadSilenceTimeoutMs(9999), kVadGateMaxSilenceTimeoutMs);

    EXPECT_EQ(ClampVadMaxCaptureMs(1000), kVadGateMinMaxCaptureMs);
    EXPECT_EQ(ClampVadMaxCaptureMs(15000), 15000);
    EXPECT_EQ(ClampVadMaxCaptureMs(999999), kVadGateMaxMaxCaptureMs);

    EXPECT_EQ(VadSilenceTimeoutMsToFrames(300), 5u);
    EXPECT_EQ(VadSilenceTimeoutMsToFrames(900), 15u);
    EXPECT_EQ(VadSilenceTimeoutMsToFrames(3000), 50u);

    EXPECT_EQ(VadMaxCaptureMsToFrames(5000), 83u);
    EXPECT_EQ(VadMaxCaptureMsToFrames(15000), 250u);
    EXPECT_EQ(VadMaxCaptureMsToFrames(60000), 1000u);

    VadGateConfig cfg;
    cfg.pre_roll_frames = 4;
    cfg.min_speech_frames = 2;
    cfg.silence_timeout_frames = 10;
    cfg.max_capture_frames = 50;
    VadGate gate(cfg);

    // Dynamically shorten silence timeout to 2 frames and max cap to 8 frames
    gate.SetTimingFrames(2, 8);
    EXPECT_EQ(gate.config().silence_timeout_frames, 2u);
    EXPECT_EQ(gate.config().max_capture_frames, 8u);

    gate.FeedFrame(MakeTaggedFrame(1), true);
    auto started = gate.FeedFrame(MakeTaggedFrame(2), true);
    ASSERT_TRUE(started.emit_start);

    auto s1 = gate.FeedFrame(MakeTaggedFrame(3), false);
    EXPECT_FALSE(s1.emit_stop);
    auto s2 = gate.FeedFrame(MakeTaggedFrame(4), false);
    EXPECT_TRUE(s2.emit_stop);
    EXPECT_FALSE(s2.capped);
}
