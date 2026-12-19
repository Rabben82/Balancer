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

    // Keep the continuously running diagnostic FFT lightweight. The actual
    // Learn/profile analysis retains its higher 32768-sample resolution.
    static constexpr int diagnosticFftOrder = 12; // 4096 samples
    static constexpr int diagnosticFftSize = 1 << diagnosticFftOrder;
    static constexpr int diagnosticHopSize = diagnosticFftSize / 2;
    static constexpr int diagnosticNumBins = diagnosticFftSize / 2;

    float getMatchAmountPct() const noexcept { return diagnosticMatchAmountPct.load(std::memory_order_relaxed); }
    float getMatchEqLrResponseDifferenceDb() const noexcept { return diagnosticMatchEqLrResponseDifferenceDb.load(std::memory_order_relaxed); }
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
    bool hasActualSpectrumDiagnostics() const noexcept { return diagnosticActualSpectrumReady.load(std::memory_order_relaxed); }
    void copyActualSpectrumDiagnostics(std::array<float, numBands>& inputDb, std::array<float, numBands>& outputDb) const noexcept
    {
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            inputDb[index] = diagnosticActualInputShapeDb[index].load(std::memory_order_relaxed);
            outputDb[index] = diagnosticActualOutputShapeDb[index].load(std::memory_order_relaxed);
        }
    }

    void copyMatchEqDiagnostics(std::array<float, numBands>& sourceDb,
                                std::array<float, numBands>& referenceDb,
                                std::array<float, numBands>& differenceDb,
                                std::array<float, numBands>& requestedDb,
                                std::array<float, numBands>& appliedDb) const noexcept
    {
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            sourceDb[index] = diagnosticSourceStereoDb[index].load(std::memory_order_relaxed);
            referenceDb[index] = diagnosticReferenceStereoDb[index].load(std::memory_order_relaxed);
            differenceDb[index] = diagnosticDifferenceStereoDb[index].load(std::memory_order_relaxed);
            requestedDb[index] = diagnosticRequestedStereoGainDb[index].load(std::memory_order_relaxed);
            appliedDb[index] = diagnosticAppliedStereoResponseDb[index].load(std::memory_order_relaxed);
        }
    }

    static constexpr int numDiagnosticBands = 3;

    void copyMidSideSignalDiagnostics(std::array<float, numDiagnosticBands>& midInputDb,
                                      std::array<float, numDiagnosticBands>& midOutputDb,
                                      std::array<float, numDiagnosticBands>& sideInputDb,
                                      std::array<float, numDiagnosticBands>& sideOutputDb) const noexcept
    {
        for (int band = 0; band < numDiagnosticBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            midInputDb[index] = diagnosticMidInputDb[index].load(std::memory_order_relaxed);
            midOutputDb[index] = diagnosticMidOutputDb[index].load(std::memory_order_relaxed);
            sideInputDb[index] = diagnosticSideInputDb[index].load(std::memory_order_relaxed);
            sideOutputDb[index] = diagnosticSideOutputDb[index].load(std::memory_order_relaxed);
        }
    }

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
            targetStereoGainDb[idx] = smoothedStereoGainDb[idx] = 0.0f;
            diagnosticRequestedStereoGainDb[idx].store(0.0f, std::memory_order_relaxed);
            diagnosticAppliedStereoResponseDb[idx].store(0.0f, std::memory_order_relaxed);
        }

        const double diagnosticBinWidth = sampleRate / static_cast<double>(diagnosticFftSize);
        for (int k = 1; k < diagnosticNumBins; ++k)
        {
            const float frequency = static_cast<float>(k * diagnosticBinWidth);
            int bestBand = 0;
            float bestDistance = std::abs(std::log2(juce::jmax(1.0f, frequency) / AudioAnalyzer::getBandCenterFrequency(0)));
            for (int band = 1; band < numBands; ++band)
            {
                const float distance = std::abs(std::log2(juce::jmax(1.0f, frequency) / AudioAnalyzer::getBandCenterFrequency(band)));
                if (distance < bestDistance) { bestDistance = distance; bestBand = band; }
            }
            diagnosticBinToBand[static_cast<size_t>(k)] = bestBand;
        }

        const auto makeOmega = [this](double frequency, float& cosine, float& sine)
        {
            const double safeFrequency = juce::jlimit(10.0, sampleRate * 0.45, frequency);
            const double omega = 2.0 * juce::MathConstants<double>::pi * safeFrequency / sampleRate;
            cosine = static_cast<float>(std::cos(omega));
            sine = static_cast<float>(std::sin(omega));
        };

        // Broad, overlapping shelves provide a stable and clearly audible
        // low/high frequency width contour without cascading 32 narrow Side EQs.
        makeOmega(280.0, sideLowCosOmega, sideLowSinOmega);
        makeOmega(5200.0, sideHighCosOmega, sideHighSinOmega);

        // Precompute the actual +1 dB shelf response at every analysis-band center.
        // The fit below therefore accounts for the overlap between the two shelves.
        Biquad unitLowShelf;
        Biquad unitHighShelf;
        unitLowShelf.setLowShelf(sideLowCosOmega, sideLowSinOmega, 0.707f, 1.0f);
        unitHighShelf.setHighShelf(sideHighCosOmega, sideHighSinOmega, 0.707f, 1.0f);
        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            const double safeFrequency = juce::jlimit(
                10.0, sampleRate * 0.45, static_cast<double>(centerFreqs[idx]));
            const double omega = 2.0 * juce::MathConstants<double>::pi *
                safeFrequency / sampleRate;
            lowShelfBasisDb[idx] = unitLowShelf.getMagnitudeDb(static_cast<float>(omega));
            highShelfBasisDb[idx] = unitHighShelf.getMagnitudeDb(static_cast<float>(omega));
        }

        // Analysis-only band-pass filters around 110 Hz and 8 kHz.
        float lowMonitorCos = 0.0f, lowMonitorSin = 0.0f;
        float highMonitorCos = 0.0f, highMonitorSin = 0.0f;
        makeOmega(110.0, lowMonitorCos, lowMonitorSin);
        makeOmega(8000.0, highMonitorCos, highMonitorSin);
        lowBandInputMonitor.setBandPass(lowMonitorCos, lowMonitorSin, 0.65f);
        lowBandOutputMonitor.setBandPass(lowMonitorCos, lowMonitorSin, 0.65f);
        highBandInputMonitor.setBandPass(highMonitorCos, highMonitorSin, 0.65f);
        highBandOutputMonitor.setBandPass(highMonitorCos, highMonitorSin, 0.65f);

        // Independent monitor filters measure the real Mid/Side signal before
        // and after the matching EQ, without changing the audio path.
        constexpr std::array<double, numDiagnosticBands> diagnosticFrequencies{
            110.0, 1000.0, 8000.0
        };
        for (int band = 0; band < numDiagnosticBands; ++band)
        {
            float monitorCos = 0.0f, monitorSin = 0.0f;
            makeOmega(diagnosticFrequencies[static_cast<size_t>(band)], monitorCos, monitorSin);
            midBandInputMonitors[static_cast<size_t>(band)].setBandPass(monitorCos, monitorSin, 0.65f);
            midBandOutputMonitors[static_cast<size_t>(band)].setBandPass(monitorCos, monitorSin, 0.65f);
            sideBandInputMonitors[static_cast<size_t>(band)].setBandPass(monitorCos, monitorSin, 0.65f);
            sideBandOutputMonitors[static_cast<size_t>(band)].setBandPass(monitorCos, monitorSin, 0.65f);
        }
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
        for (auto& filter : leftMatchFilters) filter.reset();
        for (auto& filter : rightMatchFilters) filter.reset();

        sideLowShelf.reset();
        sideHighShelf.reset();
        lowBandInputMonitor.reset();
        lowBandOutputMonitor.reset();
        highBandInputMonitor.reset();
        highBandOutputMonitor.reset();
        for (int band = 0; band < numDiagnosticBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            midBandInputMonitors[index].reset();
            midBandOutputMonitors[index].reset();
            sideBandInputMonitors[index].reset();
            sideBandOutputMonitors[index].reset();
        }
        tiltLowMid.reset();
        tiltHighMid.reset();
        tiltLowSide.reset();
        tiltHighSide.reset();

        smoothedStereoGainDb.fill(0.0f);
        for (auto& value : diagnosticSourceStereoDb)
            value.store(0.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticReferenceStereoDb)
            value.store(0.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticDifferenceStereoDb)
            value.store(0.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticRequestedStereoGainDb)
            value.store(0.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticAppliedStereoResponseDb)
            value.store(0.0f, std::memory_order_relaxed);
        smoothedSideLowGainDb = smoothedSideHighGainDb = 0.0f;
        targetSideLowGainDb = targetSideHighGainDb = 0.0f;
        samplesUntilUpdate = 0;
        trackSolveCountdownSamples = 0;
        diagnosticUpdateCounter = 0;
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
        for (auto& value : diagnosticMidInputDb) value.store(-120.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticMidOutputDb) value.store(-120.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticSideInputDb) value.store(-120.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticSideOutputDb) value.store(-120.0f, std::memory_order_relaxed);
        for (auto& value : smoothedMidInputPower) value = 0.0f;
        for (auto& value : smoothedMidOutputPower) value = 0.0f;
        for (auto& value : smoothedSideInputPower) value = 0.0f;
        for (auto& value : smoothedSideOutputPower) value = 0.0f;
        diagnosticPowerInitialized = false;
        diagnosticInputMidRing.fill(0.0f); diagnosticInputSideRing.fill(0.0f);
        diagnosticOutputMidRing.fill(0.0f); diagnosticOutputSideRing.fill(0.0f);
        diagnosticInputMidFftData.fill(0.0f); diagnosticInputSideFftData.fill(0.0f);
        diagnosticOutputMidFftData.fill(0.0f); diagnosticOutputSideFftData.fill(0.0f);
        diagnosticWritePosition = diagnosticSamplesSinceHop = diagnosticCollectedSamples = 0;
        diagnosticSpectrumInitialized = false;
        diagnosticActualSpectrumReady.store(false, std::memory_order_relaxed);
        smoothedActualInputPower.fill(0.0); smoothedActualOutputPower.fill(0.0);
        for (auto& value : diagnosticActualInputShapeDb) value.store(0.0f, std::memory_order_relaxed);
        for (auto& value : diagnosticActualOutputShapeDb) value.store(0.0f, std::memory_order_relaxed);
    }

    void process(juce::AudioBuffer<float>& buffer,
                 const AudioAnalyzer::SpectralProfile& learnedProfile,
                 const ProfileManager::ReferenceProfile& targetProfile,
                 float matchAmountPct,
                 float stereoMatchPct,
                 float tiltDb,
                 bool isMasterMode)
    {
        const int numChannels = buffer.getNumChannels();
        const int numSamples = buffer.getNumSamples();
        if (numChannels == 0 || numSamples == 0)
            return;

        diagnosticMatchAmountPct.store(matchAmountPct, std::memory_order_relaxed);
        const float matchScale = juce::jlimit(0.0f, 1.0f, matchAmountPct * 0.01f);
        // Track and Master use the same established square-root response:
        // 25% -> 50%, 50% -> 70.7%, 75% -> 86.6%, 100% -> 100%.
        const float stereoInput = juce::jlimit(0.0f, 1.0f, stereoMatchPct * 0.01f);
        const float stereoScale = std::sqrt(stereoInput);

        // Track Match uses a response-aware correction loop. The desired curve
        // is calculated from the learned/reference difference, then each filter
        // is adjusted only by the response that is still missing at its band.
        // This prevents overlapping filters from repeatedly pushing a band
        // beyond its target.
        std::array<float, numBands> desiredTrackResponseDb{};
        std::array<bool, numBands> trackBandHasSignal{};

        // Least-squares fit of the complete learned width-difference curve
        // to the actual low/high shelf response curves.
        double sumLowLow = 0.0;
        double sumLowHigh = 0.0;
        double sumHighHigh = 0.0;
        double sumLowTarget = 0.0;
        double sumHighTarget = 0.0;

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            float targetStereo = 0.0f;

            const float sourceStereoDb = learnedProfile.isValid
                ? learnedProfile.stereoDb[idx] : 0.0f;
            const float referenceStereoDb = learnedProfile.isValid
                ? targetProfile.targetStereoDb[idx] : 0.0f;
            const float tonalDifference = referenceStereoDb - sourceStereoDb;

            diagnosticSourceStereoDb[idx].store(sourceStereoDb, std::memory_order_relaxed);
            diagnosticReferenceStereoDb[idx].store(referenceStereoDb, std::memory_order_relaxed);
            diagnosticDifferenceStereoDb[idx].store(tonalDifference, std::memory_order_relaxed);

            if (learnedProfile.isValid)
            {
                if (matchScale > 0.0001f)
                {

                    // Adaptive matching: ignore small differences that are unlikely
                    // to be musically meaningful, then fade correction in smoothly.
                    const float meaningfulDifference = applyMatchTolerance(tonalDifference);

                    if (isMasterMode)
                    {
                        // Keep the established Master response unchanged.
                        constexpr float masterCorrectionLimitDb = 6.75f;
                        targetStereo = juce::jlimit(-masterCorrectionLimitDb, masterCorrectionLimitDb,
                            meaningfulDifference * 0.75f) * matchScale;
                    }
                    else
                    {
                        // Profiles are mean-normalized. A band more than 60 dB
                        // below the profile mean has no useful source energy;
                        // do not create bass/treble there to chase the reference.
                        constexpr float minimumSourceShapeDb = -60.0f;
                        const bool hasSourceSignal = sourceStereoDb > minimumSourceShapeDb;
                        trackBandHasSignal[idx] = hasSourceSignal;

                        if (hasSourceSignal)
                        {
                            constexpr float trackCorrectionLimitDb = 15.0f;
                            desiredTrackResponseDb[idx] = juce::jlimit(
                                -trackCorrectionLimitDb, trackCorrectionLimitDb,
                                meaningfulDifference) * matchScale;
                        }
                    }
                }

                // Compare the frequency-dependent Side/Mid ratio, not the
                // absolute Side level. The common Mid normalization cancels out.
                const float learnedWidthDb = juce::jlimit(-120.0f, 18.0f, learnedProfile.widthDb[idx]);
                const float targetWidthDb = juce::jlimit(-60.0f, 18.0f, targetProfile.targetWidthDb[idx]);
                const float widthDifferenceDb = juce::jlimit(
                    -24.0f, 18.0f, targetWidthDb - learnedWidthDb);

                // Do not boost an effectively absent Side signal: EQ cannot
                // create genuine stereo information from a mono band.
                // Reductions remain valid and can make an already-wide band narrower.
                constexpr float minimumSideForBoostDb = -75.0f;
                const bool canBoostSide = learnedWidthDb > minimumSideForBoostDb;
                const bool includeWidthCorrection = canBoostSide || widthDifferenceDb < 0.0f;

                if (includeWidthCorrection)
                {
                    // Fit this band to both shelf response curves. This avoids
                    // treating the two overlapping shelves as independent bands.
                    const double lowBasis = lowShelfBasisDb[idx];
                    const double highBasis = highShelfBasisDb[idx];
                    sumLowLow += lowBasis * lowBasis;
                    sumLowHigh += lowBasis * highBasis;
                    sumHighHigh += highBasis * highBasis;
                    sumLowTarget += lowBasis * widthDifferenceDb;
                    sumHighTarget += highBasis * widthDifferenceDb;
                }
            }

            targetStereoGainDb[idx] = isMasterMode ? targetStereo : 0.0f;
            if (isMasterMode)
                diagnosticRequestedStereoGainDb[idx].store(targetStereo, std::memory_order_relaxed);
        }

        if (learnedProfile.isValid && !isMasterMode && matchScale > 0.0001f)
        {
            // Jointly optimize all Track EQ filters. Each filter contributes to
            // every analysis-band center, so solve the complete response rather
            // than adjusting each filter from only its own center frequency.
            if (trackSolveCountdownSamples <= 0)
            {
                trackSolveCountdownSamples = 2048; // Re-solve about every 43 ms at 48 kHz.

                constexpr double finiteDifferenceDb = 0.25;
                constexpr double regularization = 0.08;
                constexpr float maxGainStepDb = 0.75f;
                constexpr float trackCorrectionLimitDb = 15.0f;
                constexpr float responseLockToleranceDb = 0.25f;

                std::array<double, numBands> currentResponse{};
                std::array<double, numBands> desiredResponse{};
                std::array<double, numBands> residual{};
                std::array<std::array<double, numBands>, numBands> jacobian{};
                std::array<std::array<double, numBands>, numBands> normalMatrix{};
                std::array<double, numBands> normalVector{};
                std::array<double, numBands> gainDelta{};

                // The profile shapes are mean-normalized across all bands.
                // Apply the same normalization to the requested and actual
                // complete EQ response before comparing them.
                double currentSum = 0.0;
                double desiredSum = 0.0;
                for (int band = 0; band < numBands; ++band)
                {
                    const auto i = static_cast<size_t>(band);
                    double response = 0.0;
                    for (int filterBand = 0; filterBand < numBands; ++filterBand)
                        response += leftMatchFilters[static_cast<size_t>(filterBand)].getMagnitudeDb(
                            static_cast<float>(2.0 * juce::MathConstants<double>::pi *
                                juce::jlimit(10.0, sampleRate * 0.45,
                                    static_cast<double>(centerFreqs[i])) / sampleRate));

                    currentResponse[i] = response;
                    desiredResponse[i] = desiredTrackResponseDb[i];
                    currentSum += response;
                    desiredSum += desiredResponse[i];
                }

                const double currentMean = currentSum / numBands;
                const double desiredMean = desiredSum / numBands;
                for (int band = 0; band < numBands; ++band)
                {
                    const auto i = static_cast<size_t>(band);
                    const double currentShape = currentResponse[i] - currentMean;
                    const double desiredShape = desiredResponse[i] - desiredMean;
                    const double difference = desiredShape - currentShape;

                    // A band already inside the lock window remains a constraint
                    // in the joint solve, preventing neighboring filters from
                    // casually pushing it away from its target.
                    residual[i] = std::abs(difference) <= responseLockToleranceDb
                        ? 0.0 : difference;
                }

                // Build the Jacobian: how much each filter changes every band.
                // Silent source bands are not allowed to become independent
                // boost filters, but their existing neighboring-filter overlap
                // is still reflected in the normalized response.
                for (int filterBand = 0; filterBand < numBands; ++filterBand)
                {
                    const auto j = static_cast<size_t>(filterBand);
                    if (!trackBandHasSignal[j])
                        continue;

                    Biquad perturbedFilter = leftMatchFilters[j];
                    perturbedFilter.setPeak(
                        bandCosOmega[j], bandSinOmega[j], 3.6f,
                        smoothedStereoGainDb[j] + static_cast<float>(finiteDifferenceDb));

                    double derivativeSum = 0.0;
                    for (int band = 0; band < numBands; ++band)
                    {
                        const auto i = static_cast<size_t>(band);
                        const double safeFrequency = juce::jlimit(
                            10.0, sampleRate * 0.45, static_cast<double>(centerFreqs[i]));
                        const float omega = static_cast<float>(
                            2.0 * juce::MathConstants<double>::pi * safeFrequency / sampleRate);
                        const double originalMagnitude = leftMatchFilters[j].getMagnitudeDb(omega);
                        const double changedMagnitude = perturbedFilter.getMagnitudeDb(omega);
                        const double derivative = (changedMagnitude - originalMagnitude) / finiteDifferenceDb;
                        jacobian[i][j] = derivative;
                        derivativeSum += derivative;
                    }

                    // Normalize the derivative exactly like the complete
                    // response, because the displayed/profile shapes are
                    // mean-normalized rather than absolute EQ curves.
                    const double derivativeMean = derivativeSum / numBands;
                    for (int band = 0; band < numBands; ++band)
                        jacobian[static_cast<size_t>(band)][j] -= derivativeMean;
                }

                // Form damped normal equations: (J'J + lambda I) * delta = J' * residual.
                // All active source bands participate, including already-locked
                // bands whose residual is zero, so the solver protects them.
                for (int row = 0; row < numBands; ++row)
                {
                    const auto i = static_cast<size_t>(row);
                    if (!trackBandHasSignal[i])
                        continue;

                    for (int column = 0; column < numBands; ++column)
                    {
                        const auto j = static_cast<size_t>(column);
                        if (!trackBandHasSignal[j])
                            continue;

                        normalVector[j] += jacobian[i][j] * residual[i];
                        for (int other = 0; other < numBands; ++other)
                        {
                            const auto k = static_cast<size_t>(other);
                            if (trackBandHasSignal[k])
                                normalMatrix[j][k] += jacobian[i][j] * jacobian[i][k];
                        }
                    }
                }

                for (int band = 0; band < numBands; ++band)
                {
                    const auto i = static_cast<size_t>(band);
                    if (trackBandHasSignal[i])
                        normalMatrix[i][i] += regularization;
                    else
                        normalMatrix[i][i] = 1.0;
                }

                // Gaussian elimination with partial pivoting. The small fixed
                // 32x32 system uses stack storage only; no audio-thread allocation.
                bool solveSucceeded = true;
                for (int pivot = 0; pivot < numBands; ++pivot)
                {
                    int bestRow = pivot;
                    double bestMagnitude = std::abs(normalMatrix[static_cast<size_t>(pivot)][static_cast<size_t>(pivot)]);
                    for (int row = pivot + 1; row < numBands; ++row)
                    {
                        const double candidate = std::abs(
                            normalMatrix[static_cast<size_t>(row)][static_cast<size_t>(pivot)]);
                        if (candidate > bestMagnitude)
                        {
                            bestMagnitude = candidate;
                            bestRow = row;
                        }
                    }

                    if (bestMagnitude < 1.0e-12)
                    {
                        solveSucceeded = false;
                        break;
                    }

                    if (bestRow != pivot)
                    {
                        std::swap(normalMatrix[static_cast<size_t>(bestRow)],
                                  normalMatrix[static_cast<size_t>(pivot)]);
                        std::swap(normalVector[static_cast<size_t>(bestRow)],
                                  normalVector[static_cast<size_t>(pivot)]);
                    }

                    const double diagonal =
                        normalMatrix[static_cast<size_t>(pivot)][static_cast<size_t>(pivot)];
                    for (int column = pivot; column < numBands; ++column)
                        normalMatrix[static_cast<size_t>(pivot)][static_cast<size_t>(column)] /= diagonal;
                    normalVector[static_cast<size_t>(pivot)] /= diagonal;

                    for (int row = 0; row < numBands; ++row)
                    {
                        if (row == pivot)
                            continue;
                        const double factor =
                            normalMatrix[static_cast<size_t>(row)][static_cast<size_t>(pivot)];
                        if (std::abs(factor) < 1.0e-15)
                            continue;
                        for (int column = pivot; column < numBands; ++column)
                            normalMatrix[static_cast<size_t>(row)][static_cast<size_t>(column)] -=
                                factor * normalMatrix[static_cast<size_t>(pivot)][static_cast<size_t>(column)];
                        normalVector[static_cast<size_t>(row)] -=
                            factor * normalVector[static_cast<size_t>(pivot)];
                    }
                }

                if (solveSucceeded)
                    gainDelta = normalVector;

                for (int band = 0; band < numBands; ++band)
                {
                    const auto i = static_cast<size_t>(band);
                    if (!trackBandHasSignal[i])
                    {
                        targetStereoGainDb[i] = 0.0f;
                    }
                    else
                    {
                        const float step = solveSucceeded
                            ? juce::jlimit(-maxGainStepDb, maxGainStepDb,
                                static_cast<float>(gainDelta[i]))
                            : 0.0f;
                        targetStereoGainDb[i] = juce::jlimit(
                            -trackCorrectionLimitDb, trackCorrectionLimitDb,
                            smoothedStereoGainDb[i] + step);
                    }

                    diagnosticRequestedStereoGainDb[i].store(
                        targetStereoGainDb[i], std::memory_order_relaxed);
                }
            }
            else
            {
                trackSolveCountdownSamples -= numSamples;
            }
        }
        else if (!isMasterMode)
        {
            // With Match at zero, smoothly return all Track filters to unity.
            for (int band = 0; band < numBands; ++band)
            {
                const auto i = static_cast<size_t>(band);
                targetStereoGainDb[i] = 0.0f;
                diagnosticRequestedStereoGainDb[i].store(0.0f, std::memory_order_relaxed);
            }
        }

        // Solve the 2x2 least-squares system:
        // lowGain * lowShelfResponse + highGain * highShelfResponse ~= learned width delta.
        const double determinant = sumLowLow * sumHighHigh - sumLowHigh * sumLowHigh;
        double fittedLowGainDb = 0.0;
        double fittedHighGainDb = 0.0;

        if (determinant > 1.0e-9)
        {
            fittedLowGainDb = (sumLowTarget * sumHighHigh - sumHighTarget * sumLowHigh) / determinant;
            fittedHighGainDb = (sumHighTarget * sumLowLow - sumLowTarget * sumLowHigh) / determinant;
        }

        // Stereo Match controls the fitted correction independently of Match Amount.
        targetSideLowGainDb = juce::jlimit(-18.0, 12.0, fittedLowGainDb) * stereoScale;
        targetSideHighGainDb = juce::jlimit(-12.0, 12.0, fittedHighGainDb) * stereoScale;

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
        std::array<double, numDiagnosticBands> midInputBandPower{};
        std::array<double, numDiagnosticBands> midOutputBandPower{};
        std::array<double, numDiagnosticBands> sideInputBandPower{};
        std::array<double, numDiagnosticBands> sideOutputBandPower{};

        for (int i = 0; i < numSamples; ++i)
        {
            if (--samplesUntilUpdate <= 0)
            {
                samplesUntilUpdate = 64;
                updateAllFilters(false);
            }

            const float l = left[i];
            const float r = right != nullptr ? right[i] : l;
            const float inputMid = 0.5f * (l + r);
            const float inputSide = right != nullptr ? 0.5f * (l - r) : 0.0f;

            // Measure the incoming Mid and Side components before either EQ.
            for (int band = 0; band < numDiagnosticBands; ++band)
            {
                const auto index = static_cast<size_t>(band);
                const float midBand = midBandInputMonitors[index].processSample(inputMid);
                const float sideBand = sideBandInputMonitors[index].processSample(inputSide);
                midInputBandPower[index] += static_cast<double>(midBand) * midBand;
                sideInputBandPower[index] += static_cast<double>(sideBand) * sideBand;
            }

            float processedLeft = l;
            float processedRight = r;
            for (int b = 0; b < numBands; ++b)
            {
                const auto idx = static_cast<size_t>(b);
                // Identical EQ coefficients on L/R preserve the original frequency-dependent stereo balance.
                processedLeft = leftMatchFilters[idx].processSample(processedLeft);
                if (right != nullptr)
                    processedRight = rightMatchFilters[idx].processSample(processedRight);
            }
            float mid = 0.5f * (processedLeft + processedRight);
            float side = right != nullptr ? 0.5f * (processedLeft - processedRight) : 0.0f;

            // Diagnostic-only FFT: real input versus signal after tonal Match EQ,
            // before Stereo Match, Tilt and Auto Gain. Uses Learn's FFT band mapping.
            if (learnedProfile.isValid)
                pushActualSpectrumSample(inputMid, inputSide, mid, side);

            // Measure Mid after the common stereo Match EQ, before Stereo Match and Tilt.
            for (int band = 0; band < numDiagnosticBands; ++band)
            {
                const auto index = static_cast<size_t>(band);
                const float midBand = midBandOutputMonitors[index].processSample(mid);
                midOutputBandPower[index] += static_cast<double>(midBand) * midBand;
            }

            if (right != nullptr)
            {
                sideInputPower += static_cast<double>(side) * side;
                const float lowBandInput = lowBandInputMonitor.processSample(side);
                const float highBandInput = highBandInputMonitor.processSample(side);
                lowBandInputPower += static_cast<double>(lowBandInput) * lowBandInput;
                highBandInputPower += static_cast<double>(highBandInput) * highBandInput;

                side = sideLowShelf.processSample(side);
                sideAfterLowPower += static_cast<double>(side) * side;
                side = sideHighShelf.processSample(side);
                sideAfterHighPower += static_cast<double>(side) * side;

                // Measure Side after both Stereo Match shelves, before optional Tilt.
                for (int band = 0; band < numDiagnosticBands; ++band)
                {
                    const auto index = static_cast<size_t>(band);
                    const float sideBand = sideBandOutputMonitors[index].processSample(side);
                    sideOutputBandPower[index] += static_cast<double>(sideBand) * sideBand;
                }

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

        // Publish smoothed real-signal measurements for low (110 Hz), mid (1 kHz)
        // and high (8 kHz). These monitor filters run in parallel and never affect audio.
        constexpr float diagnosticSmoothing = 0.12f;
        for (int band = 0; band < numDiagnosticBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            const float midInPower = static_cast<float>(midInputBandPower[index] / numSamples);
            const float midOutPower = static_cast<float>(midOutputBandPower[index] / numSamples);
            const float sideInPower = static_cast<float>(sideInputBandPower[index] / numSamples);
            const float sideOutPower = static_cast<float>(sideOutputBandPower[index] / numSamples);

            if (!diagnosticPowerInitialized)
            {
                smoothedMidInputPower[index] = midInPower;
                smoothedMidOutputPower[index] = midOutPower;
                smoothedSideInputPower[index] = sideInPower;
                smoothedSideOutputPower[index] = sideOutPower;
            }
            else
            {
                smoothedMidInputPower[index] += diagnosticSmoothing * (midInPower - smoothedMidInputPower[index]);
                smoothedMidOutputPower[index] += diagnosticSmoothing * (midOutPower - smoothedMidOutputPower[index]);
                smoothedSideInputPower[index] += diagnosticSmoothing * (sideInPower - smoothedSideInputPower[index]);
                smoothedSideOutputPower[index] += diagnosticSmoothing * (sideOutPower - smoothedSideOutputPower[index]);
            }

            const auto toDb = [](float power)
            {
                return juce::jlimit(-120.0f, 24.0f,
                    10.0f * std::log10(juce::jmax(1.0e-12f, power)));
            };
            diagnosticMidInputDb[index].store(toDb(smoothedMidInputPower[index]), std::memory_order_relaxed);
            diagnosticMidOutputDb[index].store(toDb(smoothedMidOutputPower[index]), std::memory_order_relaxed);
            diagnosticSideInputDb[index].store(toDb(smoothedSideInputPower[index]), std::memory_order_relaxed);
            diagnosticSideOutputDb[index].store(toDb(smoothedSideOutputPower[index]), std::memory_order_relaxed);
        }
        diagnosticPowerInitialized = true;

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
    void pushActualSpectrumSample(float inMid, float inSide, float outMid, float outSide) noexcept
    {
        const auto wi = static_cast<size_t>(diagnosticWritePosition);
        diagnosticInputMidRing[wi] = inMid; diagnosticInputSideRing[wi] = inSide;
        diagnosticOutputMidRing[wi] = outMid; diagnosticOutputSideRing[wi] = outSide;
        diagnosticWritePosition = (diagnosticWritePosition + 1) & (diagnosticFftSize - 1);
        ++diagnosticSamplesSinceHop; ++diagnosticCollectedSamples;
        if (diagnosticSamplesSinceHop >= diagnosticHopSize)
        {
            diagnosticSamplesSinceHop = 0;
            if (diagnosticCollectedSamples >= diagnosticFftSize) analyzeActualSpectrumFrame();
        }
    }

    void analyzeActualSpectrumFrame() noexcept
    {
        double framePower = 0.0;
        for (int i = 0; i < diagnosticFftSize; ++i)
        {
            const auto ri = static_cast<size_t>((diagnosticWritePosition + i) & (diagnosticFftSize - 1));
            const float im = diagnosticInputMidRing[ri], is = diagnosticInputSideRing[ri];
            framePower += static_cast<double>(im * im + is * is);
            diagnosticInputMidFftData[static_cast<size_t>(i)] = im;
            diagnosticInputSideFftData[static_cast<size_t>(i)] = is;
            diagnosticOutputMidFftData[static_cast<size_t>(i)] = diagnosticOutputMidRing[ri];
            diagnosticOutputSideFftData[static_cast<size_t>(i)] = diagnosticOutputSideRing[ri];
        }
        if (framePower / diagnosticFftSize < 3.16e-7) return;

        auto runFft = [this](std::array<float, diagnosticFftSize * 2>& data)
        {
            std::fill(data.begin() + diagnosticFftSize, data.end(), 0.0f);
            diagnosticWindow.multiplyWithWindowingTable(data.data(), diagnosticFftSize);
            diagnosticFft.performRealOnlyForwardTransform(data.data(), true);
        };
        runFft(diagnosticInputMidFftData); runFft(diagnosticInputSideFftData);
        runFft(diagnosticOutputMidFftData); runFft(diagnosticOutputSideFftData);

        std::array<double, numBands> inPower{}, outPower{};
        std::array<int, numBands> counts{};
        for (int bin = 1; bin < diagnosticNumBins; ++bin)
        {
            const auto fi = static_cast<size_t>(2 * bin);
            const auto bi = static_cast<size_t>(diagnosticBinToBand[static_cast<size_t>(bin)]);
            auto powerAt = [fi](const auto& data)
            {
                const double re = data[fi], im = data[fi + 1];
                return re * re + im * im;
            };
            inPower[bi] += powerAt(diagnosticInputMidFftData) + powerAt(diagnosticInputSideFftData);
            outPower[bi] += powerAt(diagnosticOutputMidFftData) + powerAt(diagnosticOutputSideFftData);
            ++counts[bi];
        }

        constexpr double alpha = 0.12;
        for (int band = 0; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            const double norm = counts[i] > 0 ? 1.0 / counts[i] : 1.0;
            const double ip = inPower[i] * norm, op = outPower[i] * norm;
            if (!diagnosticSpectrumInitialized) { smoothedActualInputPower[i] = ip; smoothedActualOutputPower[i] = op; }
            else
            {
                smoothedActualInputPower[i] += alpha * (ip - smoothedActualInputPower[i]);
                smoothedActualOutputPower[i] += alpha * (op - smoothedActualOutputPower[i]);
            }
        }
        diagnosticSpectrumInitialized = true;

        std::array<float, numBands> inDb{}, outDb{};
        double inSum = 0.0, outSum = 0.0;
        for (int band = 0; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            inDb[i] = static_cast<float>(10.0 * std::log10(juce::jmax(1.0e-12, smoothedActualInputPower[i])));
            outDb[i] = static_cast<float>(10.0 * std::log10(juce::jmax(1.0e-12, smoothedActualOutputPower[i])));
            inSum += inDb[i]; outSum += outDb[i];
        }
        const float inMean = static_cast<float>(inSum / numBands);
        const float outMean = static_cast<float>(outSum / numBands);
        for (int band = 0; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            diagnosticActualInputShapeDb[i].store(inDb[i] - inMean, std::memory_order_relaxed);
            diagnosticActualOutputShapeDb[i].store(outDb[i] - outMean, std::memory_order_relaxed);
        }
        diagnosticActualSpectrumReady.store(true, std::memory_order_relaxed);
    }

    // Differences inside this range are treated as already matched.
    // The following transition range fades correction in without a hard threshold.
    static constexpr float matchToleranceDb = 0.75f;
    static constexpr float matchToleranceTransitionDb = 0.75f;

    static float applyMatchTolerance(float differenceDb) noexcept
    {
        const float magnitude = std::abs(differenceDb);
        if (magnitude <= matchToleranceDb)
            return 0.0f;

        const float excess = magnitude - matchToleranceDb;
        const float transition = juce::jlimit(
            0.0f, 1.0f, excess / matchToleranceTransitionDb);

        // Smoothstep has zero slope at the start and a continuous slope at the end.
        const float smoothTransition = transition * transition * (3.0f - 2.0f * transition);
        const float correctedMagnitude = excess * smoothTransition;
        return std::copysign(correctedMagnitude, differenceDb);
    }

    void updateAllFilters(bool immediate) noexcept
    {
        constexpr float bandQ = 3.6f;

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            if (immediate)
                smoothedStereoGainDb[idx] = targetStereoGainDb[idx];
            else
                smoothedStereoGainDb[idx] += coeffSmoothingAlpha *
                    (targetStereoGainDb[idx] - smoothedStereoGainDb[idx]);

            // Always refresh coefficients, including the return to 0 dB.
            leftMatchFilters[idx].setPeak(bandCosOmega[idx], bandSinOmega[idx],
                                    bandQ, smoothedStereoGainDb[idx]);
            rightMatchFilters[idx].setPeak(bandCosOmega[idx], bandSinOmega[idx],
                                    bandQ, smoothedStereoGainDb[idx]);
        }

        // Refresh the diagnostic response at roughly 10 Hz. The calculation
        // is intentionally throttled so it has negligible impact on the audio thread.
        if (immediate || --diagnosticUpdateCounter <= 0)
        {
            diagnosticUpdateCounter = 70;
            float maxLrDifferenceDb = 0.0f;
            for (int probeBand = 0; probeBand < numBands; ++probeBand)
            {
                const auto probeIndex = static_cast<size_t>(probeBand);
                const double safeFrequency = juce::jlimit(
                    10.0, sampleRate * 0.45, static_cast<double>(centerFreqs[probeIndex]));
                const float omega = static_cast<float>(
                    2.0 * juce::MathConstants<double>::pi * safeFrequency / sampleRate);
                float combinedResponseDb = 0.0f;
                float leftResponseDb = 0.0f;
                float rightResponseDb = 0.0f;
                for (int filterBand = 0; filterBand < numBands; ++filterBand)
                {
                    const auto filterIndex = static_cast<size_t>(filterBand);
                    leftResponseDb += leftMatchFilters[filterIndex].getMagnitudeDb(omega);
                    rightResponseDb += rightMatchFilters[filterIndex].getMagnitudeDb(omega);
                }
                combinedResponseDb = leftResponseDb;
                maxLrDifferenceDb = juce::jmax(maxLrDifferenceDb, std::abs(leftResponseDb - rightResponseDb));

                diagnosticAppliedStereoResponseDb[probeIndex].store(
                    combinedResponseDb, std::memory_order_relaxed);
            }
            diagnosticMatchEqLrResponseDifferenceDb.store(maxLrDifferenceDb, std::memory_order_relaxed);
        }

        if (immediate)
        {
            smoothedSideLowGainDb = targetSideLowGainDb;
            smoothedSideHighGainDb = targetSideHighGainDb;
        }
        else
        {
            smoothedSideLowGainDb += coeffSmoothingAlpha *
                (targetSideLowGainDb - smoothedSideLowGainDb);
            smoothedSideHighGainDb += coeffSmoothingAlpha *
                (targetSideHighGainDb - smoothedSideHighGainDb);
        }

        // Updating at 64-sample intervals keeps coefficient work bounded and
        // avoids stale filters when a requested correction returns to zero.
        sideLowShelf.setLowShelf(sideLowCosOmega, sideLowSinOmega, 0.707f,
                                 smoothedSideLowGainDb);
        sideHighShelf.setHighShelf(sideHighCosOmega, sideHighSinOmega, 0.707f,
                                   smoothedSideHighGainDb);

        currentTiltDb = immediate ? smoothedTiltDb.getTargetValue() : smoothedTiltDb.skip(64);
        const float halfTilt = currentTiltDb * 0.5f;
        tiltLowMid.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
        tiltHighMid.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
        tiltLowSide.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
        tiltHighSide.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
    }

    double sampleRate = 44100.0;
    int samplesUntilUpdate = 0;
    int trackSolveCountdownSamples = 0;
    int diagnosticUpdateCounter = 0;
    float coeffSmoothingAlpha = 0.18f;
    float currentTiltDb = 0.0f;

    std::array<float, numBands> centerFreqs{};
    std::array<float, numBands> bandCosOmega{};
    std::array<float, numBands> bandSinOmega{};
    std::array<float, numBands> lowShelfBasisDb{};
    std::array<float, numBands> highShelfBasisDb{};
    float sideLowCosOmega = 0.0f, sideLowSinOmega = 0.0f;
    float sideHighCosOmega = 0.0f, sideHighSinOmega = 0.0f;
    float tiltLowCosOmega = 0.0f, tiltLowSinOmega = 0.0f;
    float tiltHighCosOmega = 0.0f, tiltHighSinOmega = 0.0f;

    std::atomic<float> diagnosticMatchAmountPct{ 0.0f };
    std::atomic<float> diagnosticMatchEqLrResponseDifferenceDb{ 0.0f };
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

    std::array<float, numBands> targetStereoGainDb{};
    std::array<float, numBands> smoothedStereoGainDb{};
    std::array<std::atomic<float>, numBands> diagnosticSourceStereoDb{};
    std::array<std::atomic<float>, numBands> diagnosticReferenceStereoDb{};
    std::array<std::atomic<float>, numBands> diagnosticDifferenceStereoDb{};
    std::array<std::atomic<float>, numBands> diagnosticRequestedStereoGainDb{};
    std::array<std::atomic<float>, numBands> diagnosticAppliedStereoResponseDb{};
    std::atomic<bool> diagnosticActualSpectrumReady{ false };
    std::array<std::atomic<float>, numBands> diagnosticActualInputShapeDb{}, diagnosticActualOutputShapeDb{};
    std::array<int, diagnosticNumBins> diagnosticBinToBand{};
    std::array<float, diagnosticFftSize> diagnosticInputMidRing{}, diagnosticInputSideRing{}, diagnosticOutputMidRing{}, diagnosticOutputSideRing{};
    std::array<float, diagnosticFftSize * 2> diagnosticInputMidFftData{}, diagnosticInputSideFftData{}, diagnosticOutputMidFftData{}, diagnosticOutputSideFftData{};
    std::array<double, numBands> smoothedActualInputPower{}, smoothedActualOutputPower{};
    int diagnosticWritePosition = 0, diagnosticSamplesSinceHop = 0, diagnosticCollectedSamples = 0;
    bool diagnosticSpectrumInitialized = false;
    juce::dsp::FFT diagnosticFft{ diagnosticFftOrder };
    juce::dsp::WindowingFunction<float> diagnosticWindow{ diagnosticFftSize, juce::dsp::WindowingFunction<float>::hann, false };
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticMidInputDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticMidOutputDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticSideInputDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticSideOutputDb{};
    std::array<float, numDiagnosticBands> smoothedMidInputPower{};
    std::array<float, numDiagnosticBands> smoothedMidOutputPower{};
    std::array<float, numDiagnosticBands> smoothedSideInputPower{};
    std::array<float, numDiagnosticBands> smoothedSideOutputPower{};
    bool diagnosticPowerInitialized = false;
    float targetSideLowGainDb = 0.0f;
    float targetSideHighGainDb = 0.0f;
    float smoothedSideLowGainDb = 0.0f;
    float smoothedSideHighGainDb = 0.0f;

    std::array<Biquad, numBands> leftMatchFilters;
    std::array<Biquad, numBands> rightMatchFilters;
    Biquad sideLowShelf;
    Biquad sideHighShelf;
    Biquad lowBandInputMonitor;
    Biquad lowBandOutputMonitor;
    Biquad highBandInputMonitor;
    Biquad highBandOutputMonitor;
    std::array<Biquad, numDiagnosticBands> midBandInputMonitors;
    std::array<Biquad, numDiagnosticBands> midBandOutputMonitors;
    std::array<Biquad, numDiagnosticBands> sideBandInputMonitors;
    std::array<Biquad, numDiagnosticBands> sideBandOutputMonitors;
    Biquad tiltLowMid;
    Biquad tiltHighMid;
    Biquad tiltLowSide;
    Biquad tiltHighSide;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedTiltDb;
};
