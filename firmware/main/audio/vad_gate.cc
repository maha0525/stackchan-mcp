#include "vad_gate.h"

#include <utility>

const char* WakeModeToString(WakeMode mode) {
    switch (mode) {
        case WakeMode::kWakeNet:
            return "wakenet";
        case WakeMode::kVadGate:
            return "vad_gate";
        case WakeMode::kOff:
            return "off";
    }
    return "wakenet";
}

bool ParseWakeMode(const std::string& raw, WakeMode* out) {
    if (out == nullptr) {
        return false;
    }
    if (raw == "wakenet") {
        *out = WakeMode::kWakeNet;
        return true;
    }
    if (raw == "vad_gate") {
        *out = WakeMode::kVadGate;
        return true;
    }
    if (raw == "off") {
        *out = WakeMode::kOff;
        return true;
    }
    return false;
}

int ClampVadSilenceTimeoutMs(int ms) {
    if (ms < kVadGateMinSilenceTimeoutMs) {
        return kVadGateMinSilenceTimeoutMs;
    }
    if (ms > kVadGateMaxSilenceTimeoutMs) {
        return kVadGateMaxSilenceTimeoutMs;
    }
    return ms;
}

int ClampVadMaxCaptureMs(int ms) {
    if (ms < kVadGateMinMaxCaptureMs) {
        return kVadGateMinMaxCaptureMs;
    }
    if (ms > kVadGateMaxMaxCaptureMs) {
        return kVadGateMaxMaxCaptureMs;
    }
    return ms;
}

size_t VadSilenceTimeoutMsToFrames(int ms) {
    int clamped = ClampVadSilenceTimeoutMs(ms);
    int frames = (clamped + kVadGateFrameDurationMs / 2) / kVadGateFrameDurationMs;
    if (frames < 1) {
        frames = 1;
    }
    return static_cast<size_t>(frames);
}

size_t VadMaxCaptureMsToFrames(int ms) {
    int clamped = ClampVadMaxCaptureMs(ms);
    int frames = (clamped + kVadGateFrameDurationMs / 2) / kVadGateFrameDurationMs;
    if (frames < 1) {
        frames = 1;
    }
    return static_cast<size_t>(frames);
}

VadGate::VadGate(VadGateConfig config) : config_(config) {
    if (config_.min_speech_frames == 0) {
        config_.min_speech_frames = 1;
    }
    if (config_.pre_roll_frames < config_.min_speech_frames) {
        config_.pre_roll_frames = config_.min_speech_frames;
    }
    if (config_.silence_timeout_frames == 0) {
        config_.silence_timeout_frames = 1;
    }
    if (config_.max_capture_frames < config_.min_speech_frames) {
        config_.max_capture_frames = config_.min_speech_frames;
    }
}

void VadGate::Reset() {
    state_ = VadGateState::kIdleStandby;
    pre_roll_.clear();
    speech_run_ = 0;
    silence_run_ = 0;
    captured_frames_ = 0;
}

void VadGate::EnterWaitSilence() {
    state_ = VadGateState::kWaitSilence;
    pre_roll_.clear();
    speech_run_ = 0;
    silence_run_ = 0;
    captured_frames_ = 0;
}

void VadGate::SetTimingFrames(size_t silence_timeout_frames, size_t max_capture_frames) {
    if (silence_timeout_frames == 0) {
        silence_timeout_frames = 1;
    }
    if (max_capture_frames < config_.pre_roll_frames) {
        max_capture_frames = config_.pre_roll_frames;
    }
    config_.silence_timeout_frames = silence_timeout_frames;
    config_.max_capture_frames = max_capture_frames;
}

void VadGate::PushPreRoll(std::vector<int16_t>&& pcm) {
    pre_roll_.push_back(std::move(pcm));
    while (pre_roll_.size() > config_.pre_roll_frames) {
        pre_roll_.pop_front();
    }
}

VadGateOutput VadGate::FeedFrame(std::vector<int16_t>&& pcm,
                                 bool is_speech,
                                 bool allow_trigger) {
    VadGateOutput out;

    if (state_ == VadGateState::kWaitSilence) {
        if (!is_speech) {
            state_ = VadGateState::kIdleStandby;
            PushPreRoll(std::move(pcm));
        }
        return out;
    }

    if (state_ == VadGateState::kIdleStandby) {
        PushPreRoll(std::move(pcm));
        if (is_speech && allow_trigger) {
            speech_run_ = 1;
            if (speech_run_ >= config_.min_speech_frames) {
                state_ = VadGateState::kCapturing;
                out.emit_start = true;
                out.frames.reserve(pre_roll_.size());
                while (!pre_roll_.empty()) {
                    out.frames.push_back(std::move(pre_roll_.front()));
                    pre_roll_.pop_front();
                }
                captured_frames_ = out.frames.size();
                silence_run_ = 0;
                if (captured_frames_ >= config_.max_capture_frames) {
                    out.emit_stop = true;
                    out.capped = true;
                    EnterWaitSilence();
                }
            } else {
                state_ = VadGateState::kSpeechPending;
            }
        }
        return out;
    }

    if (state_ == VadGateState::kSpeechPending) {
        PushPreRoll(std::move(pcm));
        if (!is_speech || !allow_trigger) {
            speech_run_ = 0;
            state_ = VadGateState::kIdleStandby;
            return out;
        }
        speech_run_++;
        if (speech_run_ >= config_.min_speech_frames) {
            state_ = VadGateState::kCapturing;
            out.emit_start = true;
            out.frames.reserve(pre_roll_.size());
            while (!pre_roll_.empty()) {
                out.frames.push_back(std::move(pre_roll_.front()));
                pre_roll_.pop_front();
            }
            captured_frames_ = out.frames.size();
            silence_run_ = 0;
            if (captured_frames_ >= config_.max_capture_frames) {
                out.emit_stop = true;
                out.capped = true;
                EnterWaitSilence();
            }
        }
        return out;
    }

    // kCapturing
    out.frames.push_back(std::move(pcm));
    captured_frames_++;
    if (is_speech) {
        silence_run_ = 0;
    } else {
        silence_run_++;
    }

    if (silence_run_ >= config_.silence_timeout_frames) {
        out.emit_stop = true;
        Reset();
    } else if (captured_frames_ >= config_.max_capture_frames) {
        out.emit_stop = true;
        out.capped = true;
        if (is_speech) {
            EnterWaitSilence();
        } else {
            Reset();
        }
    }

    return out;
}
