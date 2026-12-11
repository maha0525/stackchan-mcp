#ifndef STACKCHAN_LED_INDICATOR_H
#define STACKCHAN_LED_INDICATOR_H

#include <cstddef>
#include <cstdint>
#include <string>

static constexpr size_t kLedIndicatorCount = 12;
static constexpr size_t kLedIndicatorBufBytes = kLedIndicatorCount * 2;
static constexpr uint16_t kLedIndicatorFullMask = 0x0FFF;

static constexpr uint32_t kLedIndicatorMinTtlMs = 100;
static constexpr uint32_t kLedIndicatorMaxTtlMs = 120000;
static constexpr uint32_t kLedIndicatorDefaultTtlMs = 60000;
static constexpr uint32_t kLedIndicatorAnimTickMs = 33;

static constexpr uint8_t kLedIndicatorMinBlinkCount = 1;
static constexpr uint8_t kLedIndicatorMaxBlinkCount = 10;
static constexpr uint16_t kLedIndicatorMinBlinkMs = 40;
static constexpr uint16_t kLedIndicatorMaxBlinkMs = 1000;
static constexpr uint16_t kLedIndicatorMinBreathePeriodMs = 400;
static constexpr uint16_t kLedIndicatorMaxBreathePeriodMs = 5000;

struct LedRgb {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
};

// Built-in local state colors used when dedicated status indicator mode is enabled.
static constexpr LedRgb kLedColorVadSensing{10, 10, 12};   // dim white
static constexpr LedRgb kLedColorListening{0, 48, 64};     // cyan
static constexpr LedRgb kLedColorSpeaking{0, 48, 20};      // gentle green

enum class IndicatorPattern : uint8_t {
    kOff = 0,
    kSolid = 1,
    kBlink = 2,
    kBreathe = 3,
    kBlinkThenBreathe = 4,
};

const char* IndicatorPatternToString(IndicatorPattern pattern);
bool ParseIndicatorPattern(const std::string& str, IndicatorPattern* out);

// Pack RGB888 to little-endian RGB565 with rounding so low-brightness warm
// colors (e.g. amber breathing troughs) preserve hue instead of truncating red to 0.
void PackRgb565Rounded(uint8_t r, uint8_t g, uint8_t b, uint8_t out[2]);

struct LedIndicatorConfig {
    bool enabled = false;
    uint16_t status_mask = kLedIndicatorFullMask;
};

struct IndicatorOverlaySpec {
    IndicatorPattern pattern = IndicatorPattern::kOff;
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t next_r = 0;
    uint8_t next_g = 0;
    uint8_t next_b = 0;
    uint8_t blink_count = 2;
    uint16_t blink_on_ms = 80;
    uint16_t blink_off_ms = 80;
    uint16_t breathe_period_ms = 1600;
    uint32_t ttl_ms = kLedIndicatorDefaultTtlMs;
    // 0 means use config.status_mask (or kLedIndicatorFullMask when disabled).
    uint16_t mask = 0;
    bool auto_clear_on_speaking = true;
    bool auto_clear_on_listening = true;
    bool auto_clear_on_vad_abort = false;
};

struct LedRenderResult {
    uint8_t rgb565[kLedIndicatorBufBytes] = {0};
    bool needs_timer = false;
    uint32_t next_delay_ms = 0;
};

// Pure C++ compositing and animation state machine for the 12-LED base strip.
//
// Layer model:
//   - Base layer: 12 RGB565 pixels controlled by set_color / set_all / set_many / clear.
//   - Status zone (when config_.enabled): pixels selected by config_.status_mask are
//     reserved for status indication (OFF when idle, never leaked from base layer).
//   - Priority on status pixels:
//       1. Local Speaking (green)
//       2. Local Listening (cyan)
//       3. Active Host Overlay (solid / blink / breathe / blink_then_breathe)
//       4. Local VAD Sensing (dim white)
//       5. Reserved OFF (when config_.enabled) or Base layer (when !config_.enabled)
class LedIndicatorEngine {
public:
    LedIndicatorEngine() = default;

    void SetConfig(bool enabled, uint16_t mask);
    LedIndicatorConfig GetConfig() const { return config_; }

    // Base-layer updates (from MCP self.led.set_color/set_all/set_many/clear).
    void SetBaseLed(int index, uint8_t r, uint8_t g, uint8_t b);
    void SetBaseAll(uint8_t r, uint8_t g, uint8_t b);
    void SetBaseManyRgb565(const uint8_t* rgb565_buf, size_t byte_len);
    void ClearBase();

    // Firmware-local state hooks (driven on MainTask).
    void SetLocalSpeaking(bool speaking);
    void SetLocalListening(bool listening);
    void SetLocalVadSensing(bool capturing, bool aborted);

    bool IsLocalSpeaking() const { return local_speaking_; }
    bool IsLocalListening() const { return local_listening_; }
    bool IsLocalVadSensing() const { return local_vad_sensing_; }
    bool HasActiveOverlay() const { return overlay_active_; }

    // Host/MCP overlay control. Returns false if rejected by stale-state guards
    // (e.g., auto_clear_on_vad_abort set while not currently VAD capturing, or
    // auto_clear_on_speaking while already speaking).
    bool SetOverlay(const IndicatorOverlaySpec& spec, uint64_t now_ms);
    void ClearOverlay();

    // Legacy self.led.pulse helper: when dedicated zone is enabled, pulses only
    // status_mask so non-status base LEDs are preserved; otherwise pulses all 12.
    bool StartLegacyPulse(uint8_t r, uint8_t g, uint8_t b, uint32_t duration_ms, uint64_t now_ms);

    // Compute final 24-byte RGB565 frame at now_ms and next timer schedule.
    LedRenderResult Render(uint64_t now_ms);

private:
    uint16_t EffectiveOverlayMask() const;
    void OnBaseLayerMutated();

    LedIndicatorConfig config_{};
    uint8_t base_rgb565_[kLedIndicatorBufBytes] = {0};

    bool local_speaking_ = false;
    bool local_listening_ = false;
    bool local_vad_sensing_ = false;

    bool overlay_active_ = false;
    IndicatorOverlaySpec overlay_{};
    uint64_t overlay_started_ms_ = 0;
};

#endif  // STACKCHAN_LED_INDICATOR_H
