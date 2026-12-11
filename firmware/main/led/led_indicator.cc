#include "led_indicator.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr double kPi = 3.14159265358979323846;
// Floor keeps warm colors (e.g. amber) well above RGB565 red quantization zero.
constexpr double kBreatheMinScale = 0.22;

template <typename T>
T ClampVal(T v, T lo, T hi) {
    return std::max(lo, std::min(hi, v));
}

void FillMask(uint8_t out_rgb565[kLedIndicatorBufBytes], uint16_t mask,
              uint8_t r, uint8_t g, uint8_t b) {
    uint8_t pair[2];
    PackRgb565Rounded(r, g, b, pair);
    for (size_t i = 0; i < kLedIndicatorCount; ++i) {
        if (mask & (static_cast<uint16_t>(1u) << i)) {
            out_rgb565[i * 2 + 0] = pair[0];
            out_rgb565[i * 2 + 1] = pair[1];
        }
    }
}

LedRgb ScaleColor(uint8_t r, uint8_t g, uint8_t b, double scale) {
    auto scale_chan = [scale](uint8_t c) -> uint8_t {
        double v = std::round(static_cast<double>(c) * scale);
        if (v < 0.0) return 0;
        if (v > 255.0) return 255;
        return static_cast<uint8_t>(v);
    };
    return LedRgb{scale_chan(r), scale_chan(g), scale_chan(b)};
}

LedRgb EvaluateBreathe(uint8_t r, uint8_t g, uint8_t b,
                       uint64_t phase_ms, uint16_t period_ms) {
    uint32_t period = period_ms > 0 ? period_ms : 1600;
    double t = static_cast<double>(phase_ms % period) / static_cast<double>(period);
    // Start near trough, rise smoothly to peak at half-period, return to trough.
    double wave = 0.5 * (1.0 - std::cos(2.0 * kPi * t));
    double scale = kBreatheMinScale + (1.0 - kBreatheMinScale) * wave;
    return ScaleColor(r, g, b, scale);
}

}  // namespace

const char* IndicatorPatternToString(IndicatorPattern pattern) {
    switch (pattern) {
        case IndicatorPattern::kOff:
            return "off";
        case IndicatorPattern::kSolid:
            return "solid";
        case IndicatorPattern::kBlink:
            return "blink";
        case IndicatorPattern::kBreathe:
            return "breathe";
        case IndicatorPattern::kBlinkThenBreathe:
            return "blink_then_breathe";
    }
    return "off";
}

bool ParseIndicatorPattern(const std::string& str, IndicatorPattern* out) {
    if (out == nullptr) {
        return false;
    }
    if (str == "off") {
        *out = IndicatorPattern::kOff;
        return true;
    }
    if (str == "solid") {
        *out = IndicatorPattern::kSolid;
        return true;
    }
    if (str == "blink") {
        *out = IndicatorPattern::kBlink;
        return true;
    }
    if (str == "breathe") {
        *out = IndicatorPattern::kBreathe;
        return true;
    }
    if (str == "blink_then_breathe") {
        *out = IndicatorPattern::kBlinkThenBreathe;
        return true;
    }
    return false;
}

void PackRgb565Rounded(uint8_t r, uint8_t g, uint8_t b, uint8_t out[2]) {
    uint16_t r5 = static_cast<uint16_t>(std::min<int>(31, (static_cast<int>(r) + 4) / 8));
    uint16_t g6 = static_cast<uint16_t>(std::min<int>(63, (static_cast<int>(g) + 2) / 4));
    uint16_t b5 = static_cast<uint16_t>(std::min<int>(31, (static_cast<int>(b) + 4) / 8));
    uint16_t v = static_cast<uint16_t>((r5 << 11) | (g6 << 5) | b5);
    out[0] = static_cast<uint8_t>(v & 0xFF);
    out[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

void LedIndicatorEngine::SetConfig(bool enabled, uint16_t mask) {
    uint16_t sanitized = static_cast<uint16_t>(mask & kLedIndicatorFullMask);
    if (sanitized == 0) {
        sanitized = kLedIndicatorFullMask;
    }
    bool was_enabled = config_.enabled;
    config_.enabled = enabled;
    config_.status_mask = sanitized;
    if (was_enabled && !enabled) {
        // Turning off dedicated indicator mode stops any active status overlay
        // so all 12 LEDs cleanly return to base_rgb565_.
        overlay_active_ = false;
    }
}

uint16_t LedIndicatorEngine::EffectiveOverlayMask() const {
    uint16_t m = static_cast<uint16_t>(overlay_.mask & kLedIndicatorFullMask);
    if (m != 0) {
        return m;
    }
    return config_.enabled ? config_.status_mask : kLedIndicatorFullMask;
}

void LedIndicatorEngine::OnBaseLayerMutated() {
    if (!overlay_active_) {
        return;
    }
    if (!config_.enabled) {
        // Legacy behaviour: any direct base LED write supersedes an active pulse/overlay.
        overlay_active_ = false;
        return;
    }
    // When dedicated status zone is enabled, base-layer updates must NEVER
    // cancel an overlay confined to status_mask. Cancel only if the overlay
    // was targeting non-status pixels.
    uint16_t eff = EffectiveOverlayMask();
    if ((eff & static_cast<uint16_t>(~config_.status_mask & kLedIndicatorFullMask)) != 0) {
        overlay_active_ = false;
    }
}

void LedIndicatorEngine::SetBaseLed(int index, uint8_t r, uint8_t g, uint8_t b) {
    if (index >= 0 && static_cast<size_t>(index) < kLedIndicatorCount) {
        PackRgb565Rounded(r, g, b, &base_rgb565_[index * 2]);
    }
    OnBaseLayerMutated();
}

void LedIndicatorEngine::SetBaseAll(uint8_t r, uint8_t g, uint8_t b) {
    FillMask(base_rgb565_, kLedIndicatorFullMask, r, g, b);
    OnBaseLayerMutated();
}

void LedIndicatorEngine::SetBaseManyRgb565(const uint8_t* rgb565_buf, size_t byte_len) {
    if (rgb565_buf != nullptr && byte_len > 0) {
        size_t copy_len = std::min(byte_len, sizeof(base_rgb565_));
        std::memcpy(base_rgb565_, rgb565_buf, copy_len);
    }
    OnBaseLayerMutated();
}

void LedIndicatorEngine::ClearBase() {
    std::memset(base_rgb565_, 0, sizeof(base_rgb565_));
    OnBaseLayerMutated();
}

void LedIndicatorEngine::SetLocalSpeaking(bool speaking) {
    local_speaking_ = speaking;
    if (speaking && overlay_active_ && overlay_.auto_clear_on_speaking) {
        overlay_active_ = false;
    }
}

void LedIndicatorEngine::SetLocalListening(bool listening) {
    local_listening_ = listening;
    if (listening && overlay_active_ && overlay_.auto_clear_on_listening) {
        overlay_active_ = false;
    }
}

void LedIndicatorEngine::SetLocalVadSensing(bool capturing, bool aborted) {
    local_vad_sensing_ = capturing;
    if (aborted && overlay_active_ && overlay_.auto_clear_on_vad_abort) {
        overlay_active_ = false;
    }
}

bool LedIndicatorEngine::SetOverlay(const IndicatorOverlaySpec& spec, uint64_t now_ms) {
    if (spec.pattern == IndicatorPattern::kOff) {
        overlay_active_ = false;
        return true;
    }
    if (spec.auto_clear_on_vad_abort && !local_vad_sensing_) {
        // Stale mid-utterance probe hit arrived after VAD gate already stopped/aborted.
        return false;
    }
    if (spec.auto_clear_on_speaking && local_speaking_) {
        // Stale thinking/sent overlay arrived after TTS speaking already began.
        return false;
    }
    if (spec.auto_clear_on_listening && local_listening_) {
        // Stale overlay arrived while explicit manual listening is active.
        return false;
    }

    IndicatorOverlaySpec clamped = spec;
    clamped.blink_count = ClampVal(spec.blink_count, kLedIndicatorMinBlinkCount, kLedIndicatorMaxBlinkCount);
    clamped.blink_on_ms = ClampVal(spec.blink_on_ms, kLedIndicatorMinBlinkMs, kLedIndicatorMaxBlinkMs);
    clamped.blink_off_ms = ClampVal(spec.blink_off_ms, kLedIndicatorMinBlinkMs, kLedIndicatorMaxBlinkMs);
    clamped.breathe_period_ms = ClampVal(
        spec.breathe_period_ms, kLedIndicatorMinBreathePeriodMs, kLedIndicatorMaxBreathePeriodMs);
    clamped.ttl_ms = ClampVal(spec.ttl_ms, kLedIndicatorMinTtlMs, kLedIndicatorMaxTtlMs);
    clamped.mask = static_cast<uint16_t>(spec.mask & kLedIndicatorFullMask);

    overlay_ = clamped;
    overlay_started_ms_ = now_ms;
    overlay_active_ = true;
    return true;
}

void LedIndicatorEngine::ClearOverlay() {
    overlay_active_ = false;
}

bool LedIndicatorEngine::StartLegacyPulse(uint8_t r, uint8_t g, uint8_t b,
                                          uint32_t duration_ms, uint64_t now_ms) {
    IndicatorOverlaySpec spec;
    spec.pattern = IndicatorPattern::kSolid;
    spec.r = r;
    spec.g = g;
    spec.b = b;
    spec.ttl_ms = ClampVal<uint32_t>(duration_ms, 100, 3000);
    spec.mask = config_.enabled ? config_.status_mask : kLedIndicatorFullMask;
    spec.auto_clear_on_speaking = true;
    spec.auto_clear_on_listening = true;
    spec.auto_clear_on_vad_abort = false;
    return SetOverlay(spec, now_ms);
}

LedRenderResult LedIndicatorEngine::Render(uint64_t now_ms) {
    LedRenderResult res;
    std::memcpy(res.rgb565, base_rgb565_, sizeof(res.rgb565));

    // Expire active overlay if TTL or finite blink duration has elapsed.
    uint64_t elapsed = 0;
    if (overlay_active_) {
        elapsed = (now_ms >= overlay_started_ms_) ? (now_ms - overlay_started_ms_) : 0;
        if (elapsed >= overlay_.ttl_ms) {
            overlay_active_ = false;
        } else if (overlay_.pattern == IndicatorPattern::kBlink) {
            uint64_t cycle_ms = static_cast<uint64_t>(overlay_.blink_on_ms) + overlay_.blink_off_ms;
            uint64_t total_blink_ms = cycle_ms * overlay_.blink_count;
            if (elapsed >= total_blink_ms) {
                overlay_active_ = false;
            }
        }
    }

    // Reserve dedicated status zone (defaults to OFF when idle).
    if (config_.enabled) {
        FillMask(res.rgb565, config_.status_mask, 0, 0, 0);
    }

    // Priority 1: Local Speaking (only when dedicated indicator mode is enabled).
    if (config_.enabled && local_speaking_) {
        FillMask(res.rgb565, config_.status_mask,
                 kLedColorSpeaking.r, kLedColorSpeaking.g, kLedColorSpeaking.b);
        return res;
    }

    // Priority 2: Local Listening (only when dedicated indicator mode is enabled).
    if (config_.enabled && local_listening_) {
        FillMask(res.rgb565, config_.status_mask,
                 kLedColorListening.r, kLedColorListening.g, kLedColorListening.b);
        return res;
    }

    // Priority 3: Active Host Overlay (works in both enabled and legacy pulse modes).
    if (overlay_active_) {
        uint16_t mask = EffectiveOverlayMask();
        uint64_t remaining_ttl = overlay_.ttl_ms - elapsed;
        switch (overlay_.pattern) {
            case IndicatorPattern::kSolid: {
                FillMask(res.rgb565, mask, overlay_.r, overlay_.g, overlay_.b);
                res.needs_timer = true;
                res.next_delay_ms = static_cast<uint32_t>(
                    std::max<uint64_t>(1, remaining_ttl));
                return res;
            }
            case IndicatorPattern::kBlink: {
                uint64_t cycle_ms = static_cast<uint64_t>(overlay_.blink_on_ms) + overlay_.blink_off_ms;
                uint64_t total_blink_ms = cycle_ms * overlay_.blink_count;
                uint64_t in_cycle = elapsed % cycle_ms;
                if (in_cycle < overlay_.blink_on_ms) {
                    FillMask(res.rgb565, mask, overlay_.r, overlay_.g, overlay_.b);
                } else {
                    FillMask(res.rgb565, mask, 0, 0, 0);
                }
                uint64_t remaining_blink = total_blink_ms - elapsed;
                uint64_t rem = std::min(remaining_ttl, remaining_blink);
                res.needs_timer = true;
                res.next_delay_ms = static_cast<uint32_t>(
                    std::max<uint64_t>(1, std::min<uint64_t>(kLedIndicatorAnimTickMs, rem)));
                return res;
            }
            case IndicatorPattern::kBreathe: {
                LedRgb c = EvaluateBreathe(overlay_.r, overlay_.g, overlay_.b,
                                           elapsed, overlay_.breathe_period_ms);
                FillMask(res.rgb565, mask, c.r, c.g, c.b);
                res.needs_timer = true;
                res.next_delay_ms = static_cast<uint32_t>(
                    std::max<uint64_t>(1, std::min<uint64_t>(kLedIndicatorAnimTickMs, remaining_ttl)));
                return res;
            }
            case IndicatorPattern::kBlinkThenBreathe: {
                uint64_t cycle_ms = static_cast<uint64_t>(overlay_.blink_on_ms) + overlay_.blink_off_ms;
                uint64_t total_blink_ms = cycle_ms * overlay_.blink_count;
                if (elapsed < total_blink_ms) {
                    uint64_t in_cycle = elapsed % cycle_ms;
                    if (in_cycle < overlay_.blink_on_ms) {
                        FillMask(res.rgb565, mask, overlay_.r, overlay_.g, overlay_.b);
                    } else {
                        FillMask(res.rgb565, mask, 0, 0, 0);
                    }
                } else {
                    uint64_t breathe_elapsed = elapsed - total_blink_ms;
                    LedRgb c = EvaluateBreathe(overlay_.next_r, overlay_.next_g, overlay_.next_b,
                                               breathe_elapsed, overlay_.breathe_period_ms);
                    FillMask(res.rgb565, mask, c.r, c.g, c.b);
                }
                res.needs_timer = true;
                res.next_delay_ms = static_cast<uint32_t>(
                    std::max<uint64_t>(1, std::min<uint64_t>(kLedIndicatorAnimTickMs, remaining_ttl)));
                return res;
            }
            case IndicatorPattern::kOff:
                break;
        }
    }

    // Priority 4: Local VAD Sensing (only when dedicated indicator mode is enabled).
    if (config_.enabled && local_vad_sensing_) {
        FillMask(res.rgb565, config_.status_mask,
                 kLedColorVadSensing.r, kLedColorVadSensing.g, kLedColorVadSensing.b);
        return res;
    }

    return res;
}
