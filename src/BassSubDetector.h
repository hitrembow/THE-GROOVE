#pragma once

#include "GrooveEngine.h"
#include "../research/bass_beta/AcousticFeatures.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace groove {

struct BassSubRegion {
    int begin = 0;
    int end = 0;
    bool experimental = false;
};

inline double safePitchFallScore(double currentFrequency, double previousFrequency) {
    if (!std::isfinite(currentFrequency) || !std::isfinite(previousFrequency) ||
        currentFrequency <= 0.0 || previousFrequency <= 0.0)
        return 0.0;
    const double ratio = currentFrequency / previousFrequency;
    if (!std::isfinite(ratio) || ratio <= 0.0) return 0.0;
    const double semitones = 1200.0 * std::log2(ratio);
    if (!std::isfinite(semitones)) return 0.0;
    return std::clamp(-semitones / 100.0, 0.0, 1.0);
}

inline void muteBassSubRegions(Audio& audio, const std::vector<BassSubRegion>& regions,
                               size_t sourceFrames, double sampleRate) {
    if (audio.empty() || sourceFrames == 0 || !std::isfinite(sampleRate) || sampleRate <= 0.0)
        return;
    const size_t outputFrames = audio.front().size();
    if (outputFrames == 0 ||
        std::any_of(audio.begin(), audio.end(), [outputFrames](const auto& channel) {
            return channel.size() != outputFrames;
        }))
        return;

    std::vector<float> gain(outputFrames, 1.f);
    for (const auto& region : regions) {
        if (region.begin < 0 || region.end <= region.begin ||
            static_cast<size_t>(region.end) > sourceFrames)
            continue;
        const auto scale = static_cast<double>(outputFrames) / static_cast<double>(sourceFrames);
        const size_t begin = std::min(outputFrames, static_cast<size_t>(std::llround(region.begin * scale)));
        const size_t end = std::min(outputFrames, static_cast<size_t>(std::llround(region.end * scale)));
        if (end <= begin) continue;
        const size_t fade = std::min(static_cast<size_t>(std::llround(sampleRate * .01)),
                                     (end - begin) / 2);
        for (size_t frame = begin; frame < end; ++frame) {
            double regionGain = 0.0;
            if (fade > 0 && frame - begin < fade) {
                const double t = static_cast<double>(frame - begin) / static_cast<double>(fade);
                regionGain = .5 + .5 * std::cos(bassbeta::pi * t);
            } else if (fade > 0 && end - frame <= fade) {
                const double t = static_cast<double>(fade - (end - frame)) / static_cast<double>(fade);
                regionGain = .5 - .5 * std::cos(bassbeta::pi * t);
            }
            gain[frame] = std::min(gain[frame], static_cast<float>(regionGain));
        }
    }
    for (auto& channel : audio)
        for (size_t frame = 0; frame < outputFrames; ++frame)
            channel[frame] *= gain[frame];
}

inline std::vector<BassSubRegion> detectBassSubRegions(const Audio& audio, double sampleRate,
                                                        bool experimental) {
    if (audio.empty() || audio.front().empty() || !std::isfinite(sampleRate) ||
        sampleRate <= 0.0 || sampleRate > 768000.0)
        return {};
    const size_t frames = audio.front().size();
    for (const auto& channel : audio)
        if (channel.size() != frames) return {};

    std::vector<double> mono(frames);
    for (size_t i = 0; i < frames; ++i) {
        double sample = 0.0;
        for (const auto& channel : audio) {
            if (!std::isfinite(channel[i])) return {};
            sample += channel[i];
        }
        mono[i] = sample / static_cast<double>(audio.size());
    }

    const auto features = bassbeta::extract(mono, static_cast<int>(std::lround(sampleRate)));
    const int count = static_cast<int>(features.windows.size());
    if (count == 0) return {};

    auto clamp01 = [](double value) { return std::clamp(value, 0.0, 1.0); };
    const auto windowCount = static_cast<size_t>(count);
    std::vector<double> base(windowCount, 0.0), transient(windowCount, 0.0),
        proximity(windowCount, 0.0), score(windowCount, 0.0);
    std::vector<bool> stableCandidate(windowCount, false), attackFreeCandidate(windowCount, false),
        betaCandidate(windowCount, false);
    int stableCount = 0, attackFreeCount = 0, consecutive = 0, attackFreeConsecutive = 0;
    int maxConsecutive = 0, maxAttackFreeConsecutive = 0;

    for (int i = 0; i < count; ++i) {
        const auto& window = features.windows[size_t(i)];
        const double center = i * .05 + .1;
        double attackDistance = 10.0;
        bool awayFromAttack = true;
        for (double attack : features.attacks) {
            attackDistance = std::min(attackDistance, std::abs(center - attack));
            if (center >= attack - .025 && center < attack + .075) awayFromAttack = false;
        }
        const auto& previous = features.windows[size_t(std::max(0, i - 1))];
        const bool candidate = window.active && window.yin && window.ac >= .6 &&
            window.agree < 100 && window.low >= .55 && window.decay < 9 && !window.sweep;
        stableCandidate[size_t(i)] = candidate;
        attackFreeCandidate[size_t(i)] = candidate && awayFromAttack;
        stableCount += stableCandidate[size_t(i)] ? 1 : 0;
        consecutive = stableCandidate[size_t(i)] ? consecutive + 1 : 0;
        maxConsecutive = std::max(maxConsecutive, consecutive);
        attackFreeCount += attackFreeCandidate[size_t(i)] ? 1 : 0;
        attackFreeConsecutive = attackFreeCandidate[size_t(i)] ? attackFreeConsecutive + 1 : 0;
        maxAttackFreeConsecutive = std::max(maxAttackFreeConsecutive, attackFreeConsecutive);

        base[size_t(i)] = (.30 * clamp01(window.ac) + .20 * window.yin +
            .20 * std::exp(-window.agree / 200) + .15 * clamp01(window.low) +
            .15 * clamp01(1 - std::max(0.0, window.decay) / 18)) * window.active;
        transient[size_t(i)] = clamp01((window.decay - previous.decay) / 5) *
            clamp01((window.ac - previous.ac) / .1) *
            safePitchFallScore(window.f, previous.f);
        proximity[size_t(i)] = std::exp(-attackDistance / .08);
    }

    const bool stable = (static_cast<double>(stableCount) / count >= .15 && maxConsecutive >= 3) ||
        (features.attacks.size() >= 3 && static_cast<double>(attackFreeCount) / count >= .025 &&
         maxAttackFreeConsecutive >= 2);
    if (!stable) std::fill(stableCandidate.begin(), stableCandidate.end(), false);
    for (int i = 0; i < count; ++i) {
        const int left = std::max(0, i - 2), right = std::min(count, i + 3);
        const double local = std::accumulate(base.begin() + left, base.begin() + right, 0.0) /
            (right - left);
        score[size_t(i)] = features.windows[size_t(i)].active ?
            clamp01(.65 * base[size_t(i)] + .35 * local - .18 * transient[size_t(i)] -
                    .12 * proximity[size_t(i)]) : 0.0;
        betaCandidate[size_t(i)] = score[size_t(i)] >= .68;
    }

    const auto& mask = experimental ? betaCandidate : stableCandidate;
    const int minimumWindows = experimental ? 2 : 1;
    std::vector<BassSubRegion> regions;
    int first = -1, windows = 0;
    double lastEnd = -1.0;
    auto finish = [&] {
        if (first < 0 || windows < minimumWindows) return;
        const int begin = std::clamp(int(std::lround(first * .05 * sampleRate)), 0, int(frames));
        const int end = std::clamp(int(std::lround(lastEnd * sampleRate)), 0, int(frames));
        if (end > begin) regions.push_back({begin, end, experimental});
    };
    for (int i = 0; i < count; ++i) {
        if (!mask[size_t(i)]) continue;
        const double time = i * .05;
        if (first >= 0 && time > lastEnd + 1e-8) {
            finish();
            first = -1;
            windows = 0;
        }
        if (first < 0) first = i;
        lastEnd = std::min(features.duration, time + .2);
        ++windows;
    }
    finish();
    return regions;
}

} // namespace groove
