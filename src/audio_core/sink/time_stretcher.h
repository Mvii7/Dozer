// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <vector>

#include "common/common_types.h"

namespace AudioCore::Sink {

/// Streaming pitch-preserving time stretch (WSOLA): plays a stream longer without changing its
/// pitch. Used when the guest supplies less audio than real time consumes (a capped frame rate).
/// Grains of Window frames overlap by half; each is taken from where its waveform best continues
/// the previous one, close to the nominal position, which moves by Hop / ratio per grain.
class TimeStretcher {
public:
    explicit TimeStretcher(u32 channels_) : channels{channels_} {
        window.resize(Window);
        for (std::size_t i = 0; i < Window; ++i) {
            window[i] = 0.5f - 0.5f * std::cos(2.0f * std::numbers::pi_v<f32> * i / Window);
        }
        Reset();
    }

    bool Active() const {
        return active;
    }

    void Reset() {
        input.clear();
        mono.clear();
        tail.assign(Hop * channels, 0.0f);
        started = false;
        active = false;
        analysis_pos = 0.0;
        previous_start = 0;
    }

    /// Adds input frames (interleaved s16) and returns the stretched frames that are ready.
    /// ratio is output length / input length (>= 1).
    std::vector<s16> Process(std::span<const s16> in, double ratio) {
        active = true;
        const std::size_t frames = in.size() / channels;
        for (std::size_t i = 0; i < frames; ++i) {
            f32 sum = 0.0f;
            for (u32 c = 0; c < channels; ++c) {
                const f32 v = in[i * channels + c];
                input.push_back(v);
                sum += v;
            }
            mono.push_back(sum / static_cast<f32>(channels));
        }

        std::vector<f32> out;
        const double analysis_hop = Hop / ratio;
        while (true) {
            if (!started) {
                if (mono.size() < Window) {
                    break;
                }
                // The first grain is copied as it is, so engaging does not dip the sound.
                out.insert(out.end(), input.begin(), input.begin() + Hop * channels);
                SetTail(0);
                previous_start = 0;
                analysis_pos = analysis_hop;
                started = true;
                continue;
            }
            const auto nominal = static_cast<std::ptrdiff_t>(std::llround(analysis_pos));
            if (static_cast<std::size_t>(nominal + Tolerance) + Window > mono.size()) {
                break;
            }
            const std::size_t start = BestStart(nominal);
            for (std::size_t i = 0; i < Hop; ++i) {
                for (u32 c = 0; c < channels; ++c) {
                    out.push_back(tail[i * channels + c] +
                                  input[(start + i) * channels + c] * window[i]);
                }
            }
            SetTail(start);
            previous_start = start;
            analysis_pos += analysis_hop;
            Trim();
        }
        return ToS16(out);
    }

    /// Leaves stretching: returns the rest of the input as it is, which continues the output
    /// without a seam, and resets.
    std::vector<s16> Flush() {
        std::vector<f32> out;
        if (started) {
            const std::size_t from = (previous_start + Hop) * channels;
            if (from < input.size()) {
                out.assign(input.begin() + from, input.end());
            }
        } else {
            out = input;
        }
        Reset();
        return ToS16(out);
    }

private:
    static constexpr std::size_t Window = 1024;
    static constexpr std::size_t Hop = Window / 2;
    static constexpr std::ptrdiff_t Tolerance = 256;

    void SetTail(std::size_t start) {
        for (std::size_t i = 0; i < Hop; ++i) {
            for (u32 c = 0; c < channels; ++c) {
                tail[i * channels + c] =
                    input[(start + Hop + i) * channels + c] * window[Hop + i];
            }
        }
    }

    /// The start near nominal whose first Hop frames best match the natural continuation of the
    /// previous grain.
    std::size_t BestStart(std::ptrdiff_t nominal) const {
        const std::size_t target = previous_start + Hop;
        const std::ptrdiff_t lo = (std::max<std::ptrdiff_t>)(0, nominal - Tolerance);
        const std::ptrdiff_t hi = nominal + Tolerance;
        f32 best_score = -1.0e30f;
        std::size_t best = static_cast<std::size_t>(nominal);
        for (std::ptrdiff_t cand = lo; cand <= hi; cand += 2) {
            f32 dot = 0.0f;
            f32 energy = 1.0f;
            for (std::size_t i = 0; i < Hop; i += 2) {
                const f32 v = mono[cand + i];
                dot += v * mono[target + i];
                energy += v * v;
            }
            const f32 score = dot / std::sqrt(energy);
            if (score > best_score) {
                best_score = score;
                best = static_cast<std::size_t>(cand);
            }
        }
        return best;
    }

    /// Drops input that no later grain or match can read.
    void Trim() {
        const auto keep_from = (std::min)(
            static_cast<std::ptrdiff_t>(previous_start + Hop),
            static_cast<std::ptrdiff_t>(std::llround(analysis_pos)) - Tolerance);
        if (keep_from <= 0) {
            return;
        }
        const auto drop = static_cast<std::size_t>(keep_from);
        input.erase(input.begin(), input.begin() + drop * channels);
        mono.erase(mono.begin(), mono.begin() + drop);
        previous_start -= drop;
        analysis_pos -= static_cast<double>(drop);
    }

    static std::vector<s16> ToS16(const std::vector<f32>& in) {
        std::vector<s16> out(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            out[i] = static_cast<s16>(std::clamp(in[i], -32768.0f, 32767.0f));
        }
        return out;
    }

    u32 channels;
    std::vector<f32> window;
    std::vector<f32> input;
    std::vector<f32> mono;
    std::vector<f32> tail;
    bool started{};
    bool active{};
    double analysis_pos{};
    std::size_t previous_start{};
};

} // namespace AudioCore::Sink
