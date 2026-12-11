#include "led_indicator.h"

#include <gtest/gtest.h>

#include <cstdint>

namespace {

constexpr uint16_t kFront4Mask = (1u << 0) | (1u << 1) | (1u << 6) | (1u << 7);

uint16_t ReadRgb565(const LedRenderResult& res, size_t idx) {
    return static_cast<uint16_t>(res.rgb565[idx * 2]) |
           (static_cast<uint16_t>(res.rgb565[idx * 2 + 1]) << 8);
}

uint16_t ExpectedRgb565(uint8_t r, uint8_t g, uint8_t b) {
    uint8_t pair[2];
    PackRgb565Rounded(r, g, b, pair);
    return static_cast<uint16_t>(pair[0]) | (static_cast<uint16_t>(pair[1]) << 8);
}

void UnpackRgb565(uint16_t v, uint8_t* r, uint8_t* g, uint8_t* b) {
    *r = static_cast<uint8_t>(((v >> 11) & 0x1F) * 8);
    *g = static_cast<uint8_t>(((v >> 5) & 0x3F) * 4);
    *b = static_cast<uint8_t>((v & 0x1F) * 8);
}

}  // namespace

TEST(LedIndicatorTest, PatternRoundTripAndRejectInvalid) {
    IndicatorPattern p = IndicatorPattern::kOff;
    EXPECT_TRUE(ParseIndicatorPattern("off", &p));
    EXPECT_EQ(p, IndicatorPattern::kOff);
    EXPECT_STREQ(IndicatorPatternToString(p), "off");

    EXPECT_TRUE(ParseIndicatorPattern("solid", &p));
    EXPECT_EQ(p, IndicatorPattern::kSolid);
    EXPECT_TRUE(ParseIndicatorPattern("blink", &p));
    EXPECT_EQ(p, IndicatorPattern::kBlink);
    EXPECT_TRUE(ParseIndicatorPattern("breathe", &p));
    EXPECT_EQ(p, IndicatorPattern::kBreathe);
    EXPECT_TRUE(ParseIndicatorPattern("blink_then_breathe", &p));
    EXPECT_EQ(p, IndicatorPattern::kBlinkThenBreathe);

    EXPECT_FALSE(ParseIndicatorPattern("rainbow", &p));
    EXPECT_FALSE(ParseIndicatorPattern("", &p));
}

TEST(LedIndicatorTest, LegacyDisabledModePreservesAll12LedsAndPulse) {
    LedIndicatorEngine eng;
    EXPECT_FALSE(eng.GetConfig().enabled);

    eng.SetBaseAll(20, 40, 60);
    // Local device hooks must be no-op on rendering when disabled.
    eng.SetLocalVadSensing(true, false);
    eng.SetLocalListening(true);
    eng.SetLocalSpeaking(true);
    auto r0 = eng.Render(100);
    EXPECT_FALSE(r0.needs_timer);
    for (size_t i = 0; i < kLedIndicatorCount; ++i) {
        EXPECT_EQ(ReadRgb565(r0, i), ExpectedRgb565(20, 40, 60));
    }

    // Clear local states so legacy pulse isn't guarded out.
    eng.SetLocalSpeaking(false);
    eng.SetLocalListening(false);
    eng.SetLocalVadSensing(false, false);

    EXPECT_TRUE(eng.StartLegacyPulse(0, 32, 48, 400, 1000));
    auto r1 = eng.Render(1100);
    EXPECT_TRUE(r1.needs_timer);
    EXPECT_EQ(r1.next_delay_ms, 300u);
    for (size_t i = 0; i < kLedIndicatorCount; ++i) {
        EXPECT_EQ(ReadRgb565(r1, i), ExpectedRgb565(0, 32, 48));
    }

    // Legacy base update cancels pulse immediately.
    eng.SetBaseLed(3, 100, 0, 0);
    EXPECT_FALSE(eng.HasActiveOverlay());
    auto r2 = eng.Render(1150);
    EXPECT_FALSE(r2.needs_timer);
    EXPECT_EQ(ReadRgb565(r2, 3), ExpectedRgb565(100, 0, 0));
    EXPECT_EQ(ReadRgb565(r2, 0), ExpectedRgb565(20, 40, 60));
}

TEST(LedIndicatorTest, DedicatedZoneSeparatesBaseAndStatusPixels) {
    LedIndicatorEngine eng;
    eng.SetConfig(true, kFront4Mask);
    eng.SetBaseAll(120, 80, 40);

    // Idle: front 4 are OFF, remaining 8 show base-layer color.
    auto idle = eng.Render(100);
    EXPECT_FALSE(idle.needs_timer);
    for (size_t i = 0; i < kLedIndicatorCount; ++i) {
        if (kFront4Mask & (1u << i)) {
            EXPECT_EQ(ReadRgb565(idle, i), 0u) << "index " << i;
        } else {
            EXPECT_EQ(ReadRgb565(idle, i), ExpectedRgb565(120, 80, 40)) << "index " << i;
        }
    }

    // VAD sensing lights dim white only on front 4.
    eng.SetLocalVadSensing(true, false);
    auto vad = eng.Render(200);
    EXPECT_FALSE(vad.needs_timer);
    EXPECT_EQ(ReadRgb565(vad, 0),
              ExpectedRgb565(kLedColorVadSensing.r, kLedColorVadSensing.g, kLedColorVadSensing.b));
    EXPECT_EQ(ReadRgb565(vad, 2), ExpectedRgb565(120, 80, 40));

    // Mid-utterance probe hit -> Cyan solid on front 4.
    IndicatorOverlaySpec probe_hit;
    probe_hit.pattern = IndicatorPattern::kSolid;
    probe_hit.r = 0;
    probe_hit.g = 48;
    probe_hit.b = 64;
    probe_hit.ttl_ms = 65000;
    probe_hit.auto_clear_on_vad_abort = true;
    EXPECT_TRUE(eng.SetOverlay(probe_hit, 1500));

    // Base-layer updates while status is active must NOT cancel status.
    eng.SetBaseAll(10, 20, 120);
    EXPECT_TRUE(eng.HasActiveOverlay());
    auto confirmed = eng.Render(1600);
    EXPECT_EQ(ReadRgb565(confirmed, 0), ExpectedRgb565(0, 48, 64));
    EXPECT_EQ(ReadRgb565(confirmed, 2), ExpectedRgb565(10, 20, 120));

    // Turning dedicated mode off clears status overlay and restores all 12 base pixels.
    eng.SetConfig(false, kFront4Mask);
    auto disabled = eng.Render(1700);
    EXPECT_FALSE(disabled.needs_timer);
    EXPECT_EQ(ReadRgb565(disabled, 0), ExpectedRgb565(10, 20, 120));
}

TEST(LedIndicatorTest, SpeakingClearsThinkingSoAmberNeverResurfacesAfterTts) {
    LedIndicatorEngine eng;
    eng.SetConfig(true, kFront4Mask);

    // Sent ack -> 2x Cyan blink then Amber breathe.
    IndicatorOverlaySpec sent;
    sent.pattern = IndicatorPattern::kBlinkThenBreathe;
    sent.r = 0;
    sent.g = 48;
    sent.b = 64;
    sent.next_r = 64;
    sent.next_g = 40;
    sent.next_b = 0;
    sent.blink_count = 2;
    sent.blink_on_ms = 80;
    sent.blink_off_ms = 80;
    sent.breathe_period_ms = 1600;
    sent.ttl_ms = 90000;
    EXPECT_TRUE(eng.SetOverlay(sent, 1000));

    // Phase 1: blink 1 ON at t=1010, OFF at t=1090, blink 2 ON at t=1170, OFF at t=1250.
    EXPECT_EQ(ReadRgb565(eng.Render(1010), 0), ExpectedRgb565(0, 48, 64));
    EXPECT_EQ(ReadRgb565(eng.Render(1090), 0), 0u);
    EXPECT_EQ(ReadRgb565(eng.Render(1170), 0), ExpectedRgb565(0, 48, 64));
    EXPECT_EQ(ReadRgb565(eng.Render(1250), 0), 0u);

    // Phase 2: Amber breathing starts at t=1320 (2 * 160ms = 320ms).
    auto b_peak = eng.Render(1320 + 800);  // half period -> peak
    EXPECT_EQ(ReadRgb565(b_peak, 0), ExpectedRgb565(64, 40, 0));

    // TTS Speaking begins -> green solid AND clears Thinking overlay!
    eng.SetLocalSpeaking(true);
    EXPECT_FALSE(eng.HasActiveOverlay());
    auto spk = eng.Render(3000);
    EXPECT_FALSE(spk.needs_timer);
    EXPECT_EQ(ReadRgb565(spk, 0),
              ExpectedRgb565(kLedColorSpeaking.r, kLedColorSpeaking.g, kLedColorSpeaking.b));

    // Late stale Thinking overlay arriving during Speaking is rejected.
    EXPECT_FALSE(eng.SetOverlay(sent, 3100));

    // TTS Speaking ends -> Idle OFF (Amber MUST NOT resurface!).
    eng.SetLocalSpeaking(false);
    auto after_tts = eng.Render(4000);
    EXPECT_FALSE(after_tts.needs_timer);
    EXPECT_EQ(ReadRgb565(after_tts, 0), 0u);
}

TEST(LedIndicatorTest, StaleProbeHitRejectedAfterVadStopOrAbort) {
    LedIndicatorEngine eng;
    eng.SetConfig(true, kFront4Mask);

    IndicatorOverlaySpec probe_hit;
    probe_hit.pattern = IndicatorPattern::kSolid;
    probe_hit.r = 0;
    probe_hit.g = 48;
    probe_hit.b = 64;
    probe_hit.ttl_ms = 65000;
    probe_hit.auto_clear_on_vad_abort = true;

    // Not currently VAD capturing -> rejected!
    EXPECT_FALSE(eng.SetOverlay(probe_hit, 1000));
    EXPECT_FALSE(eng.HasActiveOverlay());

    // Start VAD sensing -> accepted!
    eng.SetLocalVadSensing(true, false);
    EXPECT_TRUE(eng.SetOverlay(probe_hit, 1100));
    EXPECT_TRUE(eng.HasActiveOverlay());

    // Normal VAD stop (aborted=false): keeps Cyan confirmed until final arrives!
    eng.SetLocalVadSensing(false, false);
    EXPECT_TRUE(eng.HasActiveOverlay());
    EXPECT_EQ(ReadRgb565(eng.Render(1200), 0), ExpectedRgb565(0, 48, 64));

    // Aborted VAD capture clears Cyan confirmed immediately!
    eng.SetLocalVadSensing(true, false);
    EXPECT_TRUE(eng.SetOverlay(probe_hit, 1300));
    eng.SetLocalVadSensing(false, true);
    EXPECT_FALSE(eng.HasActiveOverlay());
    EXPECT_EQ(ReadRgb565(eng.Render(1400), 0), 0u);
}

TEST(LedIndicatorTest, AmberBreathingNeverShiftsToPureGreenInRgb565) {
    LedIndicatorEngine eng;
    eng.SetConfig(true, kFront4Mask);

    IndicatorOverlaySpec amber;
    amber.pattern = IndicatorPattern::kBreathe;
    amber.r = 64;
    amber.g = 40;
    amber.b = 0;
    amber.breathe_period_ms = 1600;
    amber.ttl_ms = 10000;
    EXPECT_TRUE(eng.SetOverlay(amber, 0));

    for (uint64_t t = 0; t < 1600; t += 16) {
        auto frame = eng.Render(t);
        uint16_t px = ReadRgb565(frame, 0);
        uint8_t r = 0, g = 0, b = 0;
        UnpackRgb565(px, &r, &g, &b);
        EXPECT_GT(r, 0) << "Red collapsed to 0 at t=" << t;
        EXPECT_GT(r, g) << "Amber lost red dominance at t=" << t
                        << " rgb=(" << int(r) << "," << int(g) << "," << int(b) << ")";
        EXPECT_EQ(b, 0) << "Blue leaked at t=" << t;
    }

    // Expires cleanly at TTL.
    auto expired = eng.Render(10000);
    EXPECT_FALSE(expired.needs_timer);
    EXPECT_EQ(ReadRgb565(expired, 0), 0u);
}

TEST(LedIndicatorTest, ManualListeningClearsThinkingAndUnifiesCyan) {
    LedIndicatorEngine eng;
    eng.SetConfig(true, kFront4Mask);

    IndicatorOverlaySpec thinking;
    thinking.pattern = IndicatorPattern::kBreathe;
    thinking.r = 64;
    thinking.g = 40;
    thinking.b = 0;
    thinking.ttl_ms = 60000;
    EXPECT_TRUE(eng.SetOverlay(thinking, 100));
    EXPECT_TRUE(eng.HasActiveOverlay());

    // User touches LCD -> manual listening Cyan AND clears prior Thinking.
    eng.SetLocalListening(true);
    EXPECT_FALSE(eng.HasActiveOverlay());
    EXPECT_EQ(ReadRgb565(eng.Render(200), 0),
              ExpectedRgb565(kLedColorListening.r, kLedColorListening.g, kLedColorListening.b));

    // Legacy pulse when dedicated zone is enabled only targets status_mask.
    eng.SetLocalListening(false);
    eng.SetBaseAll(100, 0, 100);
    EXPECT_TRUE(eng.StartLegacyPulse(0, 32, 48, 400, 300));
    auto pulsed = eng.Render(350);
    EXPECT_EQ(ReadRgb565(pulsed, 0), ExpectedRgb565(0, 32, 48));
    EXPECT_EQ(ReadRgb565(pulsed, 2), ExpectedRgb565(100, 0, 100));
}
