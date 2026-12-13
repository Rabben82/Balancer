#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cmath>
#include "AudioAnalyzer.h"
#include "ProfileManager.h"

class MatchProcessor
{
private:
    // Allocation-free biquad. Coefficients and filter state live in fixed storage.
    class Biquad
    {
    public:
        void reset() noexcept
        {
            z1 = 0.0f;
            z2 = 0.0f;
        }

        float processSample(float input) noexcept
        {
            const float output = b0 * input + z1;
            z1 = b1 * input - a1 * output + z2;
            z2 = b2 * input - a2 * output;
            return output;
        }

        float getMagnitudeDb(float omega) const noexcept
        {
            const float cosine = std::cos(omega);
            const float sine = std::sin(omega);
            const float cosine2 = std::cos(2.0f * omega);
            const float sine2 = std::sin(2.0f * omega);
            const float nr = b0 + b1 * cosine + b2 * cosine2;
            const float ni = -b1 * sine - b2 * sine2;
            const float dr = 1.0f + a1 * cosine + a2 * cosine2;
            const float di = -a1 * sine - a2 * sine2;
            const float np = nr * nr + ni * ni;
            const float dp = dr * dr + di * di;
            return 10.0f * std::log10(juce::jmax(1.0e-20f, np / juce::jmax(1.0e-20f, dp)));
        }

        void setPeak(float cosine, float sine, float q, float gainDb) noexcept
        {
            const double a = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
            const double alpha = static_cast<double>(sine) / (2.0 * static_cast<double>(q));

            setNormalized(1.0 + alpha * a, -2.0 * cosine, 1.0 - alpha * a,
                          1.0 + alpha / a, -2.0 * cosine, 1.0 - alpha / a);
        }

        void setLowShelf(float cosine, float sine, float slope, float gainDb) noexcept
        {
            const double a = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
            const double alpha = 0.5 * sine * std::sqrt(
                (a + 1.0 / a) * (1.0 / static_cast<double>(slope) - 1.0) + 2.0);
            const double beta = 2.0 * std::sqrt(a) * alpha;

            setNormalized(
                a * ((a + 1.0) - (a - 1.0) * cosine + beta),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cosine),
                a * ((a + 1.0) - (a - 1.0) * cosine - beta),
                (a + 1.0) + (a - 1.0) * cosine + beta,
                -2.0 * ((a - 1.0) + (a + 1.0) * cosine),
                (a + 1.0) + (a - 1.0) * cosine - beta);
        }

        void setBandPass(float cosine, float sine, float q) noexcept
        {
            const double alpha = static_cast<double>(sine) / (2.0 * static_cast<double>(q));
            const double denominator = 1.0 + alpha;
            setNormalized(alpha, 0.0, -alpha, denominator, -2.0 * cosine, 1.0 - alpha);
        }

        void setHighShelf(float cosine, float sine, float slope, float gainDb) noexcept
        {
            const double a = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
            const double alpha = 0.5 * sine * std::sqrt(
                (a + 1.0 / a) * (1.0 / static_cast<double>(slope) - 1.0) + 2.0);
            const double beta = 2.0 * std::sqrt(a) * alpha;

            setNormalized(
                a * ((a + 1.0) + (a - 1.0) * cosine + beta),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cosine),
                a * ((a + 1.0) + (a - 1.0) * cosine - beta),
                (a + 1.0) - (a - 1.0) * cosine + beta,
                2.0 * ((a - 1.0) - (a + 1.0) * cosine),
                (a + 1.0) - (a - 1.0) * cosine - beta);
        }

    private:
        void setNormalized(double newB0, double newB1, double newB2,
                           double newA0, double newA1, double newA2) noexcept
        {
            if (std::abs(newA0) < 1.0e-12)
                return;

            const double inverseA0 = 1.0 / newA0;
            b0 = static_cast<float>(newB0 * inverseA0);
            b1 = static_cast<float>(newB1 * inverseA0);
            b2 = static_cast<float>(newB2 * inverseA0);
            a1 = static_cast<float>(newA1 * inverseA0);
            a2 = static_cast<float>(newA2 * inverseA0);
        }

        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
        float a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;
    };

public:
    static constexpr int numBands = AudioAnalyzer::numBands;

    float getStereoLowCorrectionDb() const noexcept { return diagnosticLowCorrectionDb.load(std::memory_order_relaxed); }
    float getStereoHighCorrectionDb() const noexcept { return diagnosticHighCorrectionDb.load(std::memory_order_relaxed); }
    bool hasLearnedStereoProfile() const noexcept { return diagnosticLearnedProfileValid.load(std::memory_order_relaxed); }
    float getMeasuredLowSideDeltaDb() const noexcept { return diagnosticMeasuredLowDeltaDb.load(std::memory_order_relaxed); }
    float getMeasuredHighSideDeltaDb() const noexcept { return diagnosticMeasuredHighDeltaDb.load(std::memory_order_relaxed); }
    bool hasMeasurableSideSignal() const noexcept { return diagnosticHasSideSignal.load(std::memory_order_relaxed); }
    float getMeasuredLowBandDeltaDb() const noexcept { return diagnosticLowBandDeltaDb.load(std::memory_order_relaxed); }
    float getMeasuredHighBandDeltaDb() const noexcept { return diagnosticHighBandDeltaDb.load(std::memory_order_relaxed); }
    bool hasMeasuredLowBandSignal() const noexcept { return diagnosticHasLowBandSignal.load(std::memory_order_relaxed); }
    bool hasMeasuredHighBandSignal() const noexcept { return diagnosticHasHighBandSignal.load(std::memory_order_relaxed); }

    void prepare(double newSampleRate, int /*maxBlockSize*/, int /*numChannels*/)
    {
        sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            centerFreqs[idx] = AudioAnalyzer::getBandCenterFrequency(b);
            const float safeFreq = juce::jlimit(10.0f, static_cast<float>(sampleRate * 0.45),
                                                centerFreqs[idx]);
            const double omega = 2.0 * juce::MathConstants<double>::pi * safeFreq / sampleRate;
            bandCosOmega[idx] = static_cast<float>(std::cos(omega));
            bandSinOmega[idx] = static_cast<float>(std::sin(omega));
            targetMidGainDb[idx] = smoothedMidGainDb[idx] = 0.0f;
            targetSideGainDb[idx] = smoothedSideGainDb[idx] = 0.0f;
        }

        const auto makeOmega = [this](double frequency, float& cosine, float& sine)
        {
            const double safeFrequency = juce::jlimit(10.0, sampleRate * 0.45, frequency);
            const double omega = 2.0 * juce::MathConstants<double>::pi * safeFrequency / sampleRate;
            cosine = static_cast<float>(std::cos(omega));
            sine = static_cast<float>(std::sin(omega));
        };

        // Side matching uses the same 32 logarithmic analysis bands as Learn.
        // This lets the processor reproduce the learned width contour instead of
        // approximating it with only two broad shelves.

        // Analysis-only band-pass filters around 110 Hz and 8 kHz.
        float lowMonitorCos = 0.0f, lowMonitorSin = 0.0f;
        float highMonitorCos = 0.0f, highMonitorSin = 0.0f;
        makeOmega(110.0, lowMonitorCos, lowMonitorSin);
        makeOmega(8000.0, highMonitorCos, highMonitorSin);
        lowBandInputMonitor.setBandPass(lowMonitorCos, lowMonitorSin, 0.65f);
        lowBandOutputMonitor.setBandPass(lowMonitorCos, lowMonitorSin, 0.65f);
        highBandInputMonitor.setBandPass(highMonitorCos, highMonitorSin, 0.65f);
        highBandOutputMonitor.setBandPass(highMonitorCos, highMonitorSin, 0.65f);
        makeOmega(650.0, tiltLowCosOmega, tiltLowSinOmega);
        makeOmega(1500.0, tiltHighCosOmega, tiltHighSinOmega);

        smoothedTiltDb.reset(sampleRate, 0.025);
        smoothedTiltDb.setCurrentAndTargetValue(0.0f);
        coeffSmoothingAlpha = 0.18f;
        reset();
        updateAllFilters(true);
    }

    void reset()
    {
        for (auto& filter : midFilters)
            filter.reset();
        for (auto& filter : sideFilters)
            filter.reset();
        lowBandInputMonitor.reset();
        lowBandOutputMonitor.reset();
        highBandInputMonitor.reset();
        highBandOutputMonitor.reset();
        tiltLowMid.reset();
        tiltHighMid.reset();
        tiltLowSide.reset();
        tiltHighSide.reset();

        smoothedMidGainDb.fill(0.0f);
        targetSideGainDb.fill(0.0f);
        smoothedSideGainDb.fill(0.0f);
        samplesUntilUpdate = 0;
        currentTiltDb = 0.0f;
        diagnosticMeasuredLowDeltaDb.store(0.0f, std::memory_order_relaxed);
        diagnosticMeasuredHighDeltaDb.store(0.0f, std::memory_order_relaxed);
        diagnosticHasSideSignal.store(false, std::memory_order_relaxed);
        diagnosticLowBandDeltaDb.store(0.0f, std::memory_order_relaxed);
        diagnosticHighBandDeltaDb.store(0.0f, std::memory_order_relaxed);
        smoothedLowBandRatio = 1.0f;
        smoothedHighBandRatio = 1.0f;
        diagnosticHasLowBandSignal.store(false, std::memory_order_relaxed);
        diagnosticHasHighBandSignal.store(false, std::memory_order_relaxed);
    }

    void process(juce::AudioBuffer<float>& buffer,
                 const AudioAnalyzer::SpectralProfile& learnedProfile,
                 const ProfileManager::ReferenceProfile& targetProfile,
                 float matchAmountPct,
                 float stereoMatchPct,
                 float tiltDb)
    {
        const int numChannels = buffer.getNumChannels();
        const int numSamples = buffer.getNumSamples();
        if (numChannels == 0 || numSamples == 0)
            return;

        const float matchScale = juce::jlimit(0.0f, 1.0f, matchAmountPct * 0.01f);
        const float stereoScale = juce::jlimit(0.0f, 1.0f, stereoMatchPct * 0.01f);

        // Calculate an independent Side correction for every learned frequency band.
        // The learned and target curves are both Side/Mid ratios, so absolute input
        // level does not affect the stereo-width comparison.
        std::array<float, numBands> rawSideCorrectionDb{};
        float lowCorrectionSum = 0.0f;
        float highCorrectionSum = 0.0f;
        int lowCorrectionCount = 0;
        int highCorrectionCount = 0;

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            float targetMid = 0.0f;
            float sideCorrection = 0.0f;

            if (learnedProfile.isValid)
            {
                if (matchScale > 0.0001f)
                {
                    const float tonalDifference =
                        targetProfile.targetMidDb[idx] - learnedProfile.midDb[idx];
                    targetMid = juce::jlimit(-9.0f, 9.0f, tonalDifference * 0.75f) * matchScale;
                }

                const float learnedWidthDb = juce::jlimit(
                    -120.0f, 6.0f, learnedProfile.sideDb[idx] - learnedProfile.midDb[idx]);
                const float targetWidthDb = juce::jlimit(
                    -36.0f, 6.0f, targetProfile.targetSideDb[idx] - targetProfile.targetMidDb[idx]);
                const float widthDifferenceDb = juce::jlimit(
                    -24.0f, 18.0f, targetWidthDb - learnedWidthDb);

                // A mono band has no Side information to amplify. Keep reductions,
                // but never manufacture width by boosting a near-silent Side band.
                constexpr float minimumSideForBoostDb = -75.0f;
                const bool canBoostSide = learnedWidthDb > minimumSideForBoostDb;
                if (canBoostSide || widthDifferenceDb < 0.0f)
                    sideCorrection = juce::jlimit(-18.0f, 12.0f, widthDifferenceDb * 0.65f);
            }

            targetMidGainDb[idx] = targetMid;
            rawSideCorrectionDb[idx] = sideCorrection;
        }

        // A light three-band smoothing prevents abrupt changes between adjacent
        // logarithmic bands while retaining deliberate low-mid width transitions.
        for (int b = 0; b < numBands; ++b)
        {
            const int previous = juce::jmax(0, b - 1);
            const int next = juce::jmin(numBands - 1, b + 1);
            const float smoothedCorrection =
                0.25f * rawSideCorrectionDb[static_cast<size_t>(previous)]
                + 0.50f * rawSideCorrectionDb[static_cast<size_t>(b)]
                + 0.25f * rawSideCorrectionDb[static_cast<size_t>(next)];

            targetSideGainDb[static_cast<size_t>(b)] = smoothedCorrection * stereoScale;

            if (b < numBands / 2)
            {
                lowCorrectionSum += targetSideGainDb[static_cast<size_t>(b)];
                ++lowCorrectionCount;
            }
            else
            {
                highCorrectionSum += targetSideGainDb[static_cast<size_t>(b)];
                ++highCorrectionCount;
            }
        }

        diagnosticLowCorrectionDb.store(
            lowCorrectionCount > 0 ? lowCorrectionSum / static_cast<float>(lowCorrectionCount) : 0.0f,
            std::memory_order_relaxed);
        diagnosticHighCorrectionDb.store(
            highCorrectionCount > 0 ? highCorrectionSum / static_cast<float>(highCorrectionCount) : 0.0f,
            std::memory_order_relaxed);
        diagnosticLearnedProfileValid.store(learnedProfile.isValid, std::memory_order_relaxed);

        // Atomic diagnostic snapshot for safe UI reads from the audio thread.
        diagnosticLowCorrectionDb.store(targetSideLowGainDb, std::memory_order_relaxed);
        diagnosticHighCorrectionDb.store(targetSideHighGainDb, std::memory_order_relaxed);
        diagnosticLearnedProfileValid.store(learnedProfile.isValid, std::memory_order_relaxed);

        smoothedTiltDb.setTargetValue(juce::jlimit(-6.0f, 6.0f, tiltDb));

        float* left = buffer.getWritePointer(0);
        float* right = numChannels > 1 ? buffer.getWritePointer(1) : nullptr;

        double sideInputPower = 0.0;
        double sideAfterLowPower = 0.0;
        double sideAfterHighPower = 0.0;
        double lowBandInputPower = 0.0;
        double lowBandOutputPower = 0.0;
        double highBandInputPower = 0.0;
        double highBandOutputPower = 0.0;

        for (int i = 0; i < numSamples; ++i)
        {
            if (--samplesUntilUpdate <= 0)
            {
                samplesUntilUpdate = 64;
                updateAllFilters(false);
            }

            const float l = left[i];
            const float r = right != nullptr ? right[i] : l;
            float mid = 0.5f * (l + r);
            float side = right != nullptr ? 0.5f * (l - r) : 0.0f;

            for (int b = 0; b < numBands; ++b)
            {
                const auto idx = static_cast<size_t>(b);
                // Run even at 0 dB so filter state never becomes stale while bypassed.
                mid = midFilters[idx].processSample(mid);
            }

            if (right != nullptr)
            {
                sideInputPower += static_cast<double>(side) * side;
                const float lowBandInput = lowBandInputMonitor.processSample(side);
                const float highBandInput = highBandInputMonitor.processSample(side);
                lowBandInputPower += static_cast<double>(lowBandInput) * lowBandInput;
                highBandInputPower += static_cast<double>(highBandInput) * highBandInput;

                for (auto& filter : sideFilters)
                    side = filter.processSample(side);
                sideAfterLowPower += static_cast<double>(side) * side;
                sideAfterHighPower += static_cast<double>(side) * side;

                const float lowBandOutput = lowBandOutputMonitor.processSample(side);
                const float highBandOutput = highBandOutputMonitor.processSample(side);
                lowBandOutputPower += static_cast<double>(lowBandOutput) * lowBandOutput;
                highBandOutputPower += static_cast<double>(highBandOutput) * highBandOutput;
            }

            if (std::abs(currentTiltDb) > 0.02f)
            {
                mid = tiltHighMid.processSample(tiltLowMid.processSample(mid));
                if (right != nullptr)
                    side = tiltHighSide.processSample(tiltLowSide.processSample(side));
            }

            if (right != nullptr)
            {
                left[i] = mid + side;
                right[i] = mid - side;
            }
            else
            {
                left[i] = mid;
            }
        }

        // Compare matching frequency bands before and after the full shelf chain.
        if (right != nullptr && lowBandInputPower > 1.0e-12)
        {
            const double ratio = juce::jmax(1.0e-12, lowBandOutputPower) / lowBandInputPower;
            smoothedLowBandRatio += 0.12f * (static_cast<float>(ratio) - smoothedLowBandRatio);
            const float deltaDb = 10.0f * std::log10(juce::jmax(1.0e-12f, smoothedLowBandRatio));
            diagnosticLowBandDeltaDb.store(juce::jlimit(-60.0f, 24.0f, deltaDb), std::memory_order_relaxed);
            diagnosticHasLowBandSignal.store(true, std::memory_order_relaxed);
        }
        else diagnosticHasLowBandSignal.store(false, std::memory_order_relaxed);

        if (right != nullptr && highBandInputPower > 1.0e-12)
        {
            const double ratio = juce::jmax(1.0e-12, highBandOutputPower) / highBandInputPower;
            smoothedHighBandRatio += 0.12f * (static_cast<float>(ratio) - smoothedHighBandRatio);
            const float deltaDb = 10.0f * std::log10(juce::jmax(1.0e-12f, smoothedHighBandRatio));
            diagnosticHighBandDeltaDb.store(juce::jlimit(-60.0f, 24.0f, deltaDb), std::memory_order_relaxed);
            diagnosticHasHighBandSignal.store(true, std::memory_order_relaxed);
        }
        else diagnosticHasHighBandSignal.store(false, std::memory_order_relaxed);

        // Existing broadband Side RMS measurements are kept as secondary diagnostics.
        if (right != nullptr && sideInputPower > 1.0e-12)
        {
            const double lowRatio = juce::jmax(1.0e-12, sideAfterLowPower) / sideInputPower;
            const double highRatio = juce::jmax(1.0e-12, sideAfterHighPower) /
                                     juce::jmax(1.0e-12, sideAfterLowPower);
            const float lowDeltaDb = static_cast<float>(10.0 * std::log10(lowRatio));
            const float highDeltaDb = static_cast<float>(10.0 * std::log10(highRatio));
            diagnosticMeasuredLowDeltaDb.store(juce::jlimit(-60.0f, 24.0f, lowDeltaDb),
                                                std::memory_order_relaxed);
            diagnosticMeasuredHighDeltaDb.store(juce::jlimit(-60.0f, 24.0f, highDeltaDb),
                                                 std::memory_order_relaxed);
            diagnosticHasSideSignal.store(true, std::memory_order_relaxed);
        }
        else
        {
            diagnosticHasSideSignal.store(false, std::memory_order_relaxed);
        }
    }

private:
    void updateAllFilters(bool immediate) noexcept
    {
        constexpr float bandQ = 3.6f;

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            if (immediate)
                smoothedMidGainDb[idx] = targetMidGainDb[idx];
            else
                smoothedMidGainDb[idx] += coeffSmoothingAlpha *
                    (targetMidGainDb[idx] - smoothedMidGainDb[idx]);

            // Always refresh coefficients, including the return to 0 dB.
            midFilters[idx].setPeak(bandCosOmega[idx], bandSinOmega[idx],
                                    bandQ, smoothedMidGainDb[idx]);
        }

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            if (immediate)
                smoothedSideGainDb[idx] = targetSideGainDb[idx];
            else
                smoothedSideGainDb[idx] += coeffSmoothingAlpha *
                    (targetSideGainDb[idx] - smoothedSideGainDb[idx]);

            // Side filters use the same centers/Q as the Mid matching bank.
            sideFilters[idx].setPeak(
                bandCosOmega[idx], bandSinOmega[idx], 3.6f, smoothedSideGainDb[idx]);
        }

        currentTiltDb = immediate ? smoothedTiltDb.getTargetValue() : smoothedTiltDb.skip(64);
        const float halfTilt = currentTiltDb * 0.5f;
        tiltLowMid.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
        tiltHighMid.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
        tiltLowSide.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
        tiltHighSide.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
    }

    double sampleRate = 44100.0;
    int samplesUntilUpdate = 0;
    float coeffSmoothingAlpha = 0.18f;
    float currentTiltDb = 0.0f;

    std::array<float, numBands> centerFreqs{};
    std::array<float, numBands> bandCosOmega{};
    std::array<float, numBands> bandSinOmega{};
    // Side correction is a per-band curve learned from the reference.

    float tiltLowCosOmega = 0.0f, tiltLowSinOmega = 0.0f;
    float tiltHighCosOmega = 0.0f, tiltHighSinOmega = 0.0f;

    std::atomic<float> diagnosticLowCorrectionDb{ 0.0f };
    std::atomic<float> diagnosticHighCorrectionDb{ 0.0f };
    std::atomic<bool> diagnosticLearnedProfileValid{ false };
    std::atomic<float> diagnosticMeasuredLowDeltaDb{ 0.0f };
    std::atomic<float> diagnosticMeasuredHighDeltaDb{ 0.0f };
    std::atomic<bool> diagnosticHasSideSignal{ false };
    std::atomic<float> diagnosticLowBandDeltaDb{ 0.0f };
    std::atomic<float> diagnosticHighBandDeltaDb{ 0.0f };
    std::atomic<bool> diagnosticHasLowBandSignal{ false };
    std::atomic<bool> diagnosticHasHighBandSignal{ false };
    float smoothedLowBandRatio = 1.0f;
    float smoothedHighBandRatio = 1.0f;

    std::array<float, numBands> targetMidGainDb{};
    std::array<float, numBands> smoothedMidGainDb{};
    std::array<float, numBands> targetSideGainDb{};
    std::array<float, numBands> smoothedSideGainDb{};

    std::array<Biquad, numBands> midFilters;
    std::array<Biquad, numBands> sideFilters;
    Biquad lowBandInputMonitor;
    Biquad lowBandOutputMonitor;
    Biquad highBandInputMonitor;
    Biquad highBandOutputMonitor;
    Biquad tiltLowMid;
    Biquad tiltHighMid;
    Biquad tiltLowSide;
    Biquad tiltHighSide;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedTiltDb;
};
