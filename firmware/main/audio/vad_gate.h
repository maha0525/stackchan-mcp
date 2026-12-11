#ifndef VAD_GATE_H
#define VAD_GATE_H

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

enum class WakeMode {
    kWakeNet,
    kVadGate,
    kOff,
};

const char* WakeModeToString(WakeMode mode);
bool ParseWakeMode(const std::string& raw, WakeMode* out);

constexpr int kVadGateFrameDurationMs = 60;
constexpr int kVadGateDefaultSilenceTimeoutMs = 900;
constexpr int kVadGateMinSilenceTimeoutMs = 300;
constexpr int kVadGateMaxSilenceTimeoutMs = 3000;
constexpr int kVadGateDefaultMaxCaptureMs = 15000;
constexpr int kVadGateMinMaxCaptureMs = 5000;
constexpr int kVadGateMaxMaxCaptureMs = 60000;

int ClampVadSilenceTimeoutMs(int ms);
int ClampVadMaxCaptureMs(int ms);
size_t VadSilenceTimeoutMsToFrames(int ms);
size_t VadMaxCaptureMsToFrames(int ms);

struct VadGateConfig {
    // 60 ms per frame:
    //   18 frames = 1,080 ms pre-roll (absorbs AFE vad_delay + vad_min_speech +
    //               debounce with >600 ms headroom so quiet wake words are never clipped)
    //    2 frames = 120 ms speech debounce (on top of AFE vad_min_speech_ms)
    //   15 frames = 900 ms trailing silence end (runtime configurable: 300..3000 ms)
    //  250 frames = 15,000 ms safety cap (runtime configurable: 5000..60000 ms)
    size_t pre_roll_frames = 18;
    size_t min_speech_frames = 2;
    size_t silence_timeout_frames = 15;
    size_t max_capture_frames = 250;
};

enum class VadGateState {
    kIdleStandby,
    kSpeechPending,
    kCapturing,
    kWaitSilence,
};

struct VadGateOutput {
    bool emit_start = false;
    std::vector<std::vector<int16_t>> frames;
    bool emit_stop = false;
    bool capped = false;
};

// Pure C++ state machine for local VAD-gated capture (no ESP-IDF dependencies).
// Buffers pre-roll PCM frames silently while idle so zero Opus encoding and
// zero Wi-Fi transmission occur during silence.
class VadGate {
public:
    explicit VadGate(VadGateConfig config = {});

    void Reset();
    void EnterWaitSilence();
    void SetTimingFrames(size_t silence_timeout_frames, size_t max_capture_frames);

    VadGateOutput FeedFrame(std::vector<int16_t>&& pcm,
                            bool is_speech,
                            bool allow_trigger = true);

    VadGateState state() const { return state_; }
    bool IsCapturing() const { return state_ == VadGateState::kCapturing; }
    size_t pre_roll_size() const { return pre_roll_.size(); }
    const VadGateConfig& config() const { return config_; }

private:
    void PushPreRoll(std::vector<int16_t>&& pcm);

    VadGateConfig config_;
    VadGateState state_ = VadGateState::kIdleStandby;
    std::deque<std::vector<int16_t>> pre_roll_;
    size_t speech_run_ = 0;
    size_t silence_run_ = 0;
    size_t captured_frames_ = 0;
};

#endif // VAD_GATE_H
