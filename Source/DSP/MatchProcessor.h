#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include "AudioAnalyzer.h"
#include "ProfileManager.h"
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
#include "TonalMeasurement.h"
#endif

class MatchProcessor : private juce::Thread
{
private:
    struct ProbeTrigonometry
    {
        float cosine = 1.0f, sine = 0.0f, cosine2 = 1.0f, sine2 = 0.0f;
    };

    struct WeightedNode
    {
        int band = 0;
        float weight = 0.0f;
        ProbeTrigonometry probe{};
    };

    static constexpr int stereoShapes = 10;
    static constexpr int stereoParameters = stereoShapes + 1;
    using StereoGains = std::array<float, stereoParameters>;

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
            return getMagnitudeDb({ std::cos(omega), std::sin(omega),
                                    std::cos(2.0f * omega), std::sin(2.0f * omega) });
        }

        float getMagnitudeDb(const ProbeTrigonometry& probe) const noexcept
        {
            const float nr = b0 + b1 * probe.cosine + b2 * probe.cosine2;
            const float ni = -b1 * probe.sine - b2 * probe.sine2;
            const float dr = 1.0f + a1 * probe.cosine + a2 * probe.cosine2;
            const float di = -a1 * probe.sine - a2 * probe.sine2;
            const float np = nr * nr + ni * ni;
            const float dp = dr * dr + di * di;
            return 10.0f * std::log10(juce::jmax(1.0e-20f, np / juce::jmax(1.0e-20f, dp)));
        }

        void copyCoefficientsFrom(const Biquad& other) noexcept
        {
            b0 = other.b0; b1 = other.b1; b2 = other.b2;
            a1 = other.a1; a2 = other.a2;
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
    friend struct MatchProcessorTestAccess;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    friend struct ProfileSelectionTestAccess;
#endif

    enum class TrackBandStatus : int
    {
        Inactive = 0,
        Active = 1,
        HeldAtAmount = 2,
        ReferenceLocked = 3,
        ReferenceLockedHeld = 4,
        BlockedByLockedBand = 5,
        GainLimited = 6,
        BestFit = 7
    };

    MatchProcessor()
        : juce::Thread("Balancer Track Match Control")
    {
    }

    ~MatchProcessor() override
    {
        stopControlThread();
    }

    // Safe from any thread. The audio thread consumes the request inside the
    // context seqlock, so the new epoch is published together with the
    // profile that is actually in force at that block.
    void resetTrackAdaptation() noexcept
    {
        trackResetRequested.store(true, std::memory_order_release);
    }

    void stopControlThreadForRelease() noexcept
    {
        stopControlThread();
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        tonalMeasurement->release();
#endif
    }

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    void setTonalMeasurementEnabled(bool enabled) { tonalMeasurement->setEnabled(enabled); }
    bool copyTonalMeasurement(TonalMeasurement::Snapshot& snapshot) const
    {
        return tonalMeasurement->copySnapshot(snapshot);
    }
    void markTonalMeasurementDiscontinuity() noexcept { tonalMeasurement->markDiscontinuity(); }
#endif

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
    // One coherent control update for one band. Every field in a snapshot comes
    // from the same Track control step; updateStamp identifies that step.
    struct TrackBandDiagnostics
    {
        int status = 0;
        bool locked = false;
        bool lockEngaged = false;
        float fullDifferenceDb = 0.0f;
        float amountTargetDb = 0.0f;
        float normalisedResponseDb = 0.0f;
        float activeTargetDb = 0.0f;
        float residualDb = 0.0f;
        float permanentCapDb = 0.0f;
        float lockLowerDb = 0.0f;
        float lockUpperDb = 0.0f;
        int blockedByBand = -1;
        // Locked band that limited this band's latest candidate step, even if the
        // step was partially applied; -1 if none limited it in this update.
        int limitedByBand = -1;
        // Model of the applied (smoothed) EQ gains, not measured audio: how far
        // this band was outside the interval it was protected by at the end of the
        // previous control update, measured at the start of this update.
        float driftExcessDb = 0.0f;
        float maxDriftExcessDb = 0.0f;
        uint32_t driftEvents = 0;
        uint32_t updateStamp = 0;

        bool operator==(const TrackBandDiagnostics&) const = default;
    };

    struct TrackDiagnosticsSnapshot
    {
        uint64_t update = 0;
        uint64_t epoch = 0;
        uint64_t revision = 0;
        float matchAmountPct = 0.0f;
        std::array<TrackBandDiagnostics, numBands> bands{};

        bool operator==(const TrackDiagnosticsSnapshot&) const = default;
    };

    // Drift beyond this is counted as an event; smaller values are numerical noise.
    static constexpr float driftEventThresholdDb = 0.001f;

    // Safe from any non-audio thread. Returns false if no consistent snapshot
    // could be read in a few attempts; callers keep their previous snapshot.
    bool copyTrackDiagnosticsSnapshot(TrackDiagnosticsSnapshot& snapshot) const noexcept
    {
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const auto before = trackDiagnosticSequence.load(std::memory_order_acquire);
            if ((before & 1u) != 0u)
                continue;

            TrackDiagnosticsSnapshot candidate;
            candidate.update = trackDiagnosticUpdate.load(std::memory_order_relaxed);
            candidate.epoch = trackDiagnosticEpoch.load(std::memory_order_relaxed);
            candidate.revision = trackDiagnosticRevision.load(std::memory_order_relaxed);
            candidate.matchAmountPct = trackDiagnosticMatchAmountPct.load(std::memory_order_relaxed);
            for (int band = 0; band < numBands; ++band)
                candidate.bands[static_cast<size_t>(band)] = loadTrackBandDiagnostics(band);

            if (endSeqRead(trackDiagnosticSequence, before))
            {
                snapshot = candidate;
                return true;
            }
        }
        return false;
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
#endif

    void prepare(double newSampleRate, int /*maxBlockSize*/, int /*numChannels*/)
    {
        stopControlThread();
        sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        tonalMeasurement->prepare(sampleRate);
#endif

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            centerFreqs[idx] = AudioAnalyzer::getBandCenterFrequency(b);
            const float safeFreq = juce::jlimit(10.0f, static_cast<float>(sampleRate * 0.45),
                                                centerFreqs[idx]);
            const double omega = 2.0 * juce::MathConstants<double>::pi * safeFreq / sampleRate;
            bandCosOmega[idx] = static_cast<float>(std::cos(omega));
            bandSinOmega[idx] = static_cast<float>(std::sin(omega));
            const float probeOmega = static_cast<float>(2.0 * juce::MathConstants<double>::pi
                * static_cast<double>(centerFreqs[idx]) / sampleRate);
            responseProbe[idx] = { std::cos(probeOmega), std::sin(probeOmega),
                                   std::cos(2.0f * probeOmega), std::sin(2.0f * probeOmega) };
            targetStereoGainDb[idx] = smoothedStereoGainDb[idx] = 0.0f;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            diagnosticRequestedStereoGainDb[idx].store(0.0f, std::memory_order_relaxed);
            diagnosticAppliedStereoResponseDb[idx].store(0.0f, std::memory_order_relaxed);
#endif
        }

        const auto makeOmega = [this](double frequency, float& cosine, float& sine)
        {
            const double safeFrequency = juce::jlimit(10.0, sampleRate * 0.45, frequency);
            const double omega = 2.0 * juce::MathConstants<double>::pi * safeFrequency / sampleRate;
            cosine = static_cast<float>(std::cos(omega));
            sine = static_cast<float>(std::sin(omega));
        };

        // Two endpoint shelves and eight broad peaks, fitted jointly on the
        // control thread; the audio thread only follows their smoothed gains.
        for (int shape = 0; shape < stereoShapes; ++shape)
        {
            // Subdivide only the first two intervals of the existing generic
            // log grid: deep-bass and upper-bass width need independent shapes.
            const double position = shape < 5 ? shape * 0.5 : shape - 2.0;
            const double frequency = 40.0 * std::pow(400.0, position / 7.0);
            makeOmega(frequency, stereoCos[static_cast<size_t>(shape)], stereoSin[static_cast<size_t>(shape)]);
        }
        stereoSmoothingAlpha = static_cast<float>(1.0 - std::exp(-64.0 / (sampleRate * 0.020)));
        stereoBroadbandGain.reset(sampleRate, 0.020);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        for (size_t i = 0; i < stereoSummaryProbes.size(); ++i)
        {
            const double frequency = juce::jmin(i == 0 ? 80.0 : 8000.0, sampleRate * 0.49);
            const double omega = juce::MathConstants<double>::twoPi * frequency / sampleRate;
            stereoSummaryProbes[i] = { static_cast<float>(std::cos(omega)), static_cast<float>(std::sin(omega)),
                static_cast<float>(std::cos(2.0 * omega)), static_cast<float>(std::sin(2.0 * omega)) };
        }
#endif
        for (int band = 0; band < numBands; ++band)
        {
            const auto b = static_cast<size_t>(band);
            const double lower = band == 0 ? 1.0 : std::sqrt(centerFreqs[b - 1] * centerFreqs[b]);
            const double upper = band == numBands - 1 ? sampleRate * 0.499999
                : std::sqrt(centerFreqs[b] * centerFreqs[b + 1]);
            const std::array<double, 3> frequencies{ lower, centerFreqs[b], upper };
            for (size_t node = 0; node < frequencies.size(); ++node)
            {
                const double omega = juce::MathConstants<double>::twoPi * frequencies[node] / sampleRate;
                stereoLimitProbes[b * 3 + node] = { static_cast<float>(std::cos(omega)), static_cast<float>(std::sin(omega)),
                    static_cast<float>(std::cos(2.0 * omega)), static_cast<float>(std::sin(2.0 * omega)) };
            }
        }

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
#endif
        makeOmega(650.0, tiltLowCosOmega, tiltLowSinOmega);
        makeOmega(1500.0, tiltHighCosOmega, tiltHighSinOmega);

        smoothedTiltDb.reset(sampleRate, 0.025);
        smoothedTiltDb.setCurrentAndTargetValue(0.0f);
        coeffSmoothingAlpha = 0.18f;
        profileTransitionAlpha = static_cast<float>(
            1.0 - std::exp(-64.0 / (sampleRate * 0.020)));
        reset();
        updateAllFilters(true);
        startControlThread();
    }

    void reset()
    {
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        tonalMeasurement->markDiscontinuity();
#endif
        for (auto& filter : leftMatchFilters) filter.reset();
        for (auto& filter : rightMatchFilters) filter.reset();

        sideLowShelf.reset();
        sideHighShelf.reset();
        for (auto& filter : stereoPeakFilters) filter.reset();
        stereoTargetGains.fill(0.0f);
        stereoSmoothedGains.fill(0.0f);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        stereoAudioSummary.fill(0.0f);
#endif
        stereoBroadbandGain.setCurrentAndTargetValue(1.0f);
        stereoAudioBroadbandDb = 0.0f;
        stereoAudioInitialised = false;
        stereoSolverRevision = ~uint64_t{};
        stereoPublishedSettled.store(false, std::memory_order_relaxed);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
#endif
        tiltLowMid.reset();
        tiltHighMid.reset();
        tiltLowSide.reset();
        tiltHighSide.reset();

        coefficientsInvalidated = true;
        smoothedStereoGainDb.fill(0.0f);
        trackProfileTransitionActive = false;
        trackProfileTargetPending = false;
        trackAudioContextInitialised = false;
        trackAudioTargetEpoch = 0u;
        resetTrackAdaptation();
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
#endif
        smoothedSideLowGainDb = smoothedSideHighGainDb = 0.0f;
        targetSideLowGainDb = targetSideHighGainDb = 0.0f;
        samplesUntilUpdate = 0;
        currentTiltDb = 0.0f;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
        // The control thread is the only writer of the Track diagnostic snapshot.
        // When it is stopped (prepare, release) nothing races this write and the
        // later thread start publishes it; otherwise it clears on its next step.
        if (isThreadRunning())
            trackDiagnosticsClearRequested.store(true, std::memory_order_release);
        else
            clearTrackDiagnostics();
#endif
    }

    void process(juce::AudioBuffer<float>& buffer,
                 const AudioAnalyzer::SpectralProfile& learnedProfile,
                 const ProfileManager::ReferenceProfile& targetProfile,
                 float matchAmountPct,
                 float stereoMatchPct,
                 float tiltDb,
                 bool isMasterMode,
                 int profileIndex,
                 bool learnInProgress = false)
    {
        const int numChannels = buffer.getNumChannels();
        const int numSamples = buffer.getNumSamples();
        if (numChannels == 0 || numSamples == 0)
            return;

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        diagnosticMatchAmountPct.store(matchAmountPct, std::memory_order_relaxed);
#endif
        const float matchScale = juce::jlimit(0.0f, 1.0f, matchAmountPct * 0.01f);
        // Track and Master use the same established square-root response:
        // 25% -> 50%, 50% -> 70.7%, 75% -> 86.6%, 100% -> 100%.

        publishTrackContext(learnedProfile, targetProfile, matchAmountPct,
                            isMasterMode, profileIndex, learnInProgress);
        publishStereoContext(learnedProfile, targetProfile, stereoMatchPct, learnInProgress, isMasterMode);
        loadStereoTargets();
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        const int measurementProfile = juce::jmax(0, profileIndex);
        tonalMeasurement->beginBlock(targetProfile.targetStereoDb, true,
                                     isMasterMode ? -1 - measurementProfile : measurementProfile);
#endif

        if (!isMasterMode)
            loadTrackTargetSnapshot();

        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            float targetStereo = 0.0f;

            const float sourceStereoDb = learnedProfile.isValid
                ? learnedProfile.stereoDb[idx] : 0.0f;
            const float referenceStereoDb = learnedProfile.isValid
                ? targetProfile.targetStereoDb[idx] : 0.0f;
            const float tonalDifference = referenceStereoDb - sourceStereoDb;

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            diagnosticSourceStereoDb[idx].store(sourceStereoDb, std::memory_order_relaxed);
            diagnosticReferenceStereoDb[idx].store(referenceStereoDb, std::memory_order_relaxed);
            diagnosticDifferenceStereoDb[idx].store(tonalDifference, std::memory_order_relaxed);
#endif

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
                }

            }

            targetStereoGainDb[idx] = isMasterMode ? targetStereo : targetStereoGainDb[idx];
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            if (isMasterMode)
                diagnosticRequestedStereoGainDb[idx].store(targetStereo, std::memory_order_relaxed);
#endif
        }


#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        // Atomic diagnostic snapshot for safe UI reads from the audio thread.
        diagnosticLowCorrectionDb.store(stereoAudioSummary[0], std::memory_order_relaxed);
        diagnosticHighCorrectionDb.store(stereoAudioSummary[1], std::memory_order_relaxed);
        diagnosticLearnedProfileValid.store(isMasterMode ? learnedProfile.isValid
            : learnedProfile.hasSeparateStereoProfile ? learnedProfile.stereoProfileValid : learnedProfile.isValid,
            std::memory_order_relaxed);
#endif

        smoothedTiltDb.setTargetValue(juce::jlimit(-6.0f, 6.0f, tiltDb));

        float* left = buffer.getWritePointer(0);
        float* right = numChannels > 1 ? buffer.getWritePointer(1) : nullptr;

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
#endif

        for (int i = 0; i < numSamples; ++i)
        {
            if (--samplesUntilUpdate <= 0)
            {
                samplesUntilUpdate = 64;
                updateAllFilters(false);
            }

            const float l = left[i];
            const float r = right != nullptr ? right[i] : l;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
#endif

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
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            tonalMeasurement->pushSample(inputMid, inputSide, mid, side);

            // Measure Mid after the common stereo Match EQ, before Stereo Match and Tilt.
            for (int band = 0; band < numDiagnosticBands; ++band)
            {
                const auto index = static_cast<size_t>(band);
                const float midBand = midBandOutputMonitors[index].processSample(mid);
                midOutputBandPower[index] += static_cast<double>(midBand) * midBand;
            }
#endif

            if (right != nullptr)
            {
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
                sideInputPower += static_cast<double>(side) * side;
                const float lowBandInput = lowBandInputMonitor.processSample(side);
                const float highBandInput = highBandInputMonitor.processSample(side);
                lowBandInputPower += static_cast<double>(lowBandInput) * lowBandInput;
                highBandInputPower += static_cast<double>(highBandInput) * highBandInput;
#endif

                side = sideLowShelf.processSample(side);
                for (size_t filter = 0; filter < stereoPeakFilters.size(); ++filter)
                    if (stereoShapeActive(static_cast<int>(filter) + 1))
                        side = stereoPeakFilters[filter].processSample(side);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
                sideAfterLowPower += static_cast<double>(side) * side;
#endif
                side = sideHighShelf.processSample(side);
                side *= stereoBroadbandGain.getNextValue();
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
                sideAfterHighPower += static_cast<double>(side) * side;

                // Measure Side after the complete Stereo Match chain, before optional Tilt.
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
#endif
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

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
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
        tonalMeasurement->endBlock();
#endif
    }

private:
    void startControlThread()
    {
        if (!isThreadRunning())
            startThread();
    }

    void stopControlThread() noexcept
    {
        if (!isThreadRunning())
            return;

        signalThreadShouldExit();
        controlWakeEvent.signal();
        stopThread(2000);
    }

    void run() override
    {
        bool needsPeriodicControl = false;
        uint64_t processedRevision = ~uint64_t{};
        uint64_t processedStereoRevision = ~uint64_t{};
        while (!threadShouldExit())
        {
            controlWakeEvent.wait(needsPeriodicControl ? 2 : 40);
            if (threadShouldExit())
                break;

            const auto revision = trackContextRevision.load(std::memory_order_acquire);
            const auto stereoRevision = stereoContextRevision.load(std::memory_order_acquire);
            if (needsPeriodicControl || revision != processedRevision
                || stereoRevision != processedStereoRevision
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
                || trackDiagnosticsClearRequested.load(std::memory_order_acquire)
#endif
                )
            {
                const bool trackPending = computeTrackControlStep();
                const bool stereoPending = computeStereoControlStep();
                needsPeriodicControl = trackPending || stereoPending;
                processedRevision = revision;
                processedStereoRevision = stereoRevision;
            }
        }
    }

    void setStereoShape(Biquad& filter, int shape, float gain) const noexcept
    {
        const auto i = static_cast<size_t>(shape);
        if (shape == 0) filter.setLowShelf(stereoCos[i], stereoSin[i], 0.707f, gain);
        else if (shape == stereoShapes - 1) filter.setHighShelf(stereoCos[i], stereoSin[i], 0.707f, gain);
        else filter.setPeak(stereoCos[i], stereoSin[i], 0.70f, gain);
    }

    void stereoResponse(const StereoGains& gains, std::array<float, numBands>& response) const noexcept
    {
        response.fill(gains.back());
        for (int shape = 0; shape < stereoShapes; ++shape)
        {
            Biquad filter;
            setStereoShape(filter, shape, gains[static_cast<size_t>(shape)]);
            for (size_t band = 0; band < response.size(); ++band)
                response[band] += filter.getMagnitudeDb(responseProbe[band]);
        }
    }

    void publishStereoContext(const AudioAnalyzer::SpectralProfile& learned,
                              const ProfileManager::ReferenceProfile& reference,
                              float amount, bool learning, bool master) noexcept
    {
        amount = std::isfinite(amount) ? juce::jlimit(0.0f, 100.0f, amount) : 0.0f;
        const bool separate = !master && learned.hasSeparateStereoProfile;
        const bool valid = separate ? learned.stereoProfileValid : learned.isValid;
        const bool hasEnergy = separate ? learned.stereoProfileHasSideEnergy : learned.hasSideEnergy;
        const auto& width = separate ? learned.stereoWidthDb : learned.widthDb;
        const auto& energy = separate ? learned.stereoSideEnergyDb : learned.sideEnergyDb;
        const auto& source = separate ? learned.stereoSourceDb : learned.stereoDb;
        if (stereoAudioInitialised && stereoAudioAmount == amount && stereoAudioLearning == learning
            && stereoAudioValid == valid
            && stereoAudioHasEnergy == hasEnergy
            && sameStereoArray(stereoAudioWidth, width)
            && sameStereoArray(stereoAudioReference, reference.targetWidthDb)
            && sameStereoArray(stereoAudioEnergy, energy)
            && sameStereoArray(stereoAudioShape, source))
            return;
        const auto sequence = beginSeqWrite(stereoContextSequence);
        for (size_t band = 0; band < learned.widthDb.size(); ++band)
        {
            stereoLearnedWidth[band].store(width[band], std::memory_order_relaxed);
            stereoReferenceWidth[band].store(reference.targetWidthDb[band], std::memory_order_relaxed);
            stereoSideEnergy[band].store(energy[band], std::memory_order_relaxed);
            stereoSourceShape[band].store(source[band], std::memory_order_relaxed);
        }
        stereoContextValid.store(valid, std::memory_order_relaxed);
        stereoContextLearning.store(learning, std::memory_order_relaxed);
        stereoContextHasEnergy.store(hasEnergy, std::memory_order_relaxed);
        stereoContextAmount.store(amount, std::memory_order_relaxed);
        stereoContextRevision.fetch_add(1u, std::memory_order_relaxed);
        endSeqWrite(stereoContextSequence, sequence);
        stereoAudioInitialised = true;
        stereoAudioWidth = width;
        stereoAudioReference = reference.targetWidthDb;
        stereoAudioEnergy = energy;
        stereoAudioShape = source;
        stereoAudioHasEnergy = hasEnergy;
        stereoAudioProfileRevision = learned.revision;
        stereoAudioAmount = amount;
        stereoAudioLearning = learning;
        stereoAudioValid = valid;
        if (!valid || amount <= 0.0f)
        {
            stereoTargetGains.fill(0.0f);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            stereoAudioSummary.fill(0.0f);
#endif
        }
    }

    static bool sameStereoArray(const std::array<float, numBands>& left,
                                const std::array<float, numBands>& right) noexcept
    {
        for (size_t b = 0; b < left.size(); ++b)
            if (left[b] != right[b] && (std::isfinite(left[b]) || std::isfinite(right[b])))
                return false;
        return true;
    }

    void loadStereoTargets() noexcept
    {
        const auto before = stereoTargetSequence.load(std::memory_order_acquire);
        if ((before & 1u) != 0u) return;
        StereoGains gains{};
        for (size_t i = 0; i < gains.size(); ++i)
            gains[i] = stereoPublishedGains[i].load(std::memory_order_relaxed);
        const auto revision = stereoPublishedRevision.load(std::memory_order_relaxed);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        const std::array<float, 2> summary{ stereoPublishedSummary[0].load(std::memory_order_relaxed),
            stereoPublishedSummary[1].load(std::memory_order_relaxed) };
#endif
        if (endSeqRead(stereoTargetSequence, before)
            && revision == stereoContextRevision.load(std::memory_order_relaxed))
        {
            stereoTargetGains = gains;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            stereoAudioSummary = summary;
#endif
        }
        if (stereoAudioBroadbandDb != stereoTargetGains.back())
        {
            stereoAudioBroadbandDb = stereoTargetGains.back();
            stereoBroadbandGain.setTargetValue(juce::Decibels::decibelsToGain(stereoAudioBroadbandDb));
        }
        targetSideLowGainDb = stereoTargetGains.front();
        targetSideHighGainDb = stereoTargetGains[stereoShapes - 1];
    }

    double stereoObjective(const StereoGains& gains, const std::array<float, numBands>& response) const noexcept
    {
        double objective = 0.0;
        for (size_t b = 0; b < response.size(); ++b)
        {
            const double error = response[b] - stereoDesired[b];
            objective += stereoWeights[b] * error * error;
            const double above = juce::jmax(0.0f, response[b] - stereoUpper[b]);
            const double below = juce::jmax(0.0f, -18.0f - response[b]);
            objective += 100.0 * (above * above + below * below);
            if (b > 0)
            {
                const double difference = response[b] - response[b - 1];
                objective += 0.30 * difference * difference;
            }
        }
        int previousShape = -1;
        for (size_t i = 0; i < gains.size(); ++i)
        {
            if (i < stereoShapes && !stereoShapeActive(static_cast<int>(i))) continue;
            objective += 0.025 * gains[i] * gains[i];
            if (previousShape >= 0 && i < stereoShapes)
            {
                const double difference = gains[i] - gains[static_cast<size_t>(previousShape)];
                objective += 0.15 * difference * difference;
            }
            previousShape = static_cast<int>(i);
        }
        return objective;
    }

    bool stereoShapeActive(int shape) const noexcept
    {
        juce::ignoreUnused(shape);
#if defined(BALANCER_ENABLE_TRACK_CUT_TEST_HOOK)
        if (testStereoVariant < 2 && (shape == 1 || shape == 3)) return false;
#endif
        return true;
    }

    static std::array<float, numBands> stereoReliabilityWeights(
        const std::array<float, numBands>& source, const std::array<float, numBands>& width,
        const std::array<float, numBands>& sideEnergy, bool hasSideEnergy) noexcept
    {
        std::array<float, numBands> weights{};
        float strongestSource = -200.0f, strongestSide = -200.0f;
        for (size_t b = 0; b < source.size(); ++b)
        {
            if (std::isfinite(source[b])) strongestSource = juce::jmax(strongestSource, source[b]);
            if (hasSideEnergy && std::isfinite(sideEnergy[b]))
                strongestSide = juce::jmax(strongestSide, sideEnergy[b]);
        }
        double total = 0.0;
        for (size_t b = 0; b < source.size(); ++b)
        {
            if (!std::isfinite(source[b]) || !std::isfinite(width[b])
                || source[b] <= strongestSource - 40.0f) continue;
            const float sourceWeight = std::pow(10.0f, (source[b] - strongestSource) / 20.0f);
            const bool reliableSide = hasSideEnergy && std::isfinite(sideEnergy[b])
                && sideEnergy[b] > -100.0f && width[b] > -50.0f;
            const float sideWeight = reliableSide
                ? std::pow(10.0f, (sideEnergy[b] - strongestSide) / 20.0f) : 0.0f;
            weights[b] = !hasSideEnergy && width[b] > -50.0f
                ? sourceWeight * 0.02f : juce::jmin(sourceWeight, sideWeight);
            total += weights[b];
        }
        // Keep the existing regularisation scale while downweighting weak
        // bands continuously; no energy is invented for unreliable Side.
        if (total > 1.0e-12)
            for (auto& weight : weights) weight *= static_cast<float>(numBands / total);
        return weights;
    }

    void constrainStereoSolution(StereoGains& gains) const noexcept
    {
        if (std::all_of(gains.begin(), gains.end(), [](float gain) { return gain == 0.0f; })) return;
        // A broadband offset enforces conservative band limits without trying
        // to create Side energy in missing/weak bands.
        for (int attempt = 0; attempt < 12; ++attempt)
        {
            std::array<float, numBands * 3> response{};
            response.fill(gains.back());
            for (int shape = 0; shape < stereoShapes; ++shape)
            {
                Biquad filter;
                setStereoShape(filter, shape, gains[static_cast<size_t>(shape)]);
                for (size_t node = 0; node < response.size(); ++node)
                    response[node] += filter.getMagnitudeDb(stereoLimitProbes[node]);
            }
            float lower = -18.0f - gains.back(), upper = 12.0f - gains.back();
            for (size_t node = 0; node < response.size(); ++node)
            {
                const size_t b = node / 3;
                float maximum = stereoUpper[b];
                if (node % 3 == 0 && b > 0) maximum = juce::jmin(maximum, stereoUpper[b - 1]);
                if (node % 3 == 2 && b + 1 < numBands) maximum = juce::jmin(maximum, stereoUpper[b + 1]);
                if (maximum == 0.0f) maximum = -0.025f;
                lower = juce::jmax(lower, -18.0f - response[node]);
                upper = juce::jmin(upper, maximum - response[node]);
            }
            if (lower <= upper)
            {
                gains.back() += juce::jlimit(lower, upper, 0.0f);
                return;
            }
            for (int shape = 0; shape < stereoShapes; ++shape)
                gains[static_cast<size_t>(shape)] *= 0.5f;
        }
        gains.fill(0.0f);
    }

    bool computeStereoControlStep()
    {
        std::array<float, numBands> width{}, reference{}, energy{}, source{};
        const auto before = stereoContextSequence.load(std::memory_order_acquire);
        if ((before & 1u) != 0u) return true;
        const auto revision = stereoContextRevision.load(std::memory_order_relaxed);
        for (size_t b = 0; b < width.size(); ++b)
        {
            width[b] = stereoLearnedWidth[b].load(std::memory_order_relaxed);
            reference[b] = stereoReferenceWidth[b].load(std::memory_order_relaxed);
            energy[b] = stereoSideEnergy[b].load(std::memory_order_relaxed);
            source[b] = stereoSourceShape[b].load(std::memory_order_relaxed);
        }
        const bool valid = stereoContextValid.load(std::memory_order_relaxed);
        const bool learning = stereoContextLearning.load(std::memory_order_relaxed);
        const bool hasEnergy = stereoContextHasEnergy.load(std::memory_order_relaxed);
        const float amount = stereoContextAmount.load(std::memory_order_relaxed);
        if (!endSeqRead(stereoContextSequence, before)) return true;
        if (learning) return false;
        if (stereoSolverRevision == revision && stereoSolutionPublished) return false;
        if (stereoSolverRevision != revision)
        {
            const float scale = std::sqrt(juce::jlimit(0.0f, 1.0f, amount * 0.01f));
            const bool sameProfile = stereoSolverRevision != ~uint64_t{} && valid == stereoSolverValid
                && hasEnergy == stereoSolverHasEnergy
                && sameStereoArray(width, stereoSolverWidth) && sameStereoArray(reference, stereoSolverReference)
                && sameStereoArray(energy, stereoSolverEnergy) && sameStereoArray(source, stereoSolverSource);
            if (sameProfile && scale > 0.0f && stereoSolverScale > 0.0f)
            {
                // Amount automation follows the existing solution immediately,
                // rather than restarting from silence on every audio block.
                const float ratio = scale / stereoSolverScale;
                for (size_t i = 0; i < stereoSolverGains.size(); ++i)
                {
                    stereoSolverGains[i] = juce::jlimit(i == stereoShapes ? -18.0f : -12.0f, 12.0f,
                        stereoSolverGains[i] * ratio);
                    if (i > 0 && i < stereoShapes && stereoShapeActive(static_cast<int>(i)))
                    {
                        int previous = static_cast<int>(i) - 1;
                        while (previous >= 0 && !stereoShapeActive(previous)) --previous;
                        if (previous >= 0) stereoSolverGains[i] = juce::jlimit(stereoSolverGains[static_cast<size_t>(previous)] - 6.0f,
                            stereoSolverGains[static_cast<size_t>(previous)] + 6.0f, stereoSolverGains[i]);
                    }
                }
            }
            else stereoSolverGains.fill(0.0f);
            stereoSolverScale = scale;
            stereoSolverWidth = width; stereoSolverReference = reference;
            stereoSolverEnergy = energy; stereoSolverSource = source;
            stereoSolverValid = valid; stereoSolverHasEnergy = hasEnergy;
            stereoSolutionPublished = false;
            stereoSolverRevision = revision;
            stereoSolverStep = valid && amount > 0.0f ? 2.0f : 0.0f;
            stereoSolverCursor = 0;
            stereoSolverCoordinates = 0;
            stereoSweepImproved = false;
            stereoResponse(stereoSolverGains, stereoSolverResponse);
            float strongest = -200.0f;
            for (const auto value : source) if (std::isfinite(value)) strongest = juce::jmax(strongest, value);
            for (size_t b = 0; b < width.size(); ++b)
            {
                const bool finite = valid && std::isfinite(width[b]) && std::isfinite(reference[b])
                    && std::isfinite(source[b]);
                const bool audible = finite && source[b] > strongest - 40.0f;
                const bool canBoost = audible && hasEnergy && std::isfinite(energy[b])
                    && energy[b] > -100.0f && width[b] > -50.0f;
                stereoUpper[b] = canBoost ? juce::jlimit(0.0f, 12.0f, -width[b]) : 0.0f;
                stereoWeights[b] = audible ? 1.0f : 0.0f;
                stereoDesired[b] = finite ? juce::jlimit(-18.0f, stereoUpper[b], reference[b] - width[b]) * scale : 0.0f;
            }
            bool energyWeighted = true;
#if defined(BALANCER_ENABLE_TRACK_CUT_TEST_HOOK)
            energyWeighted = testStereoVariant != 0;
#endif
            if (energyWeighted)
            {
                const auto weights = stereoReliabilityWeights(source, width, energy, hasEnergy);
                for (size_t b = 0; b < weights.size(); ++b) stereoWeights[b] *= weights[b];
            }
        }
        if (stereoSolverStep >= 0.015625f)
        {
            // Eight bounded coordinates per control tick; no work is scheduled
            // from the audio thread and unchanged solutions remain asleep.
            for (int budget = 0; budget < 8 && stereoSolverStep >= 0.015625f; ++budget)
            {
                auto selectedResponse = stereoSolverResponse;
                double best = stereoObjective(stereoSolverGains, stereoSolverResponse);
                StereoGains selected = stereoSolverGains;
                const auto i = static_cast<size_t>(stereoSolverCursor);
                int previous = stereoSolverCursor - 1, next = stereoSolverCursor + 1;
                while (previous >= 0 && !stereoShapeActive(previous)) --previous;
                while (next < stereoShapes && !stereoShapeActive(next)) ++next;
                Biquad current;
                if (i != stereoShapes) setStereoShape(current, stereoSolverCursor, stereoSolverGains[i]);
                for (const float direction : { -1.0f, 1.0f })
                {
                    if (i < stereoShapes && !stereoShapeActive(stereoSolverCursor)) continue;
                    auto candidate = stereoSolverGains;
                    candidate[i] = juce::jlimit(i == stereoShapes ? -18.0f : -12.0f, 12.0f,
                        candidate[i] + direction * stereoSolverStep);
                    if (i < stereoShapes
                        && ((previous >= 0 && std::abs(candidate[i] - candidate[static_cast<size_t>(previous)]) > 6.0f)
                            || (next < stereoShapes && std::abs(candidate[i] - candidate[static_cast<size_t>(next)]) > 6.0f)))
                        continue;
                    auto response = stereoSolverResponse;
                    if (i == stereoShapes)
                        for (auto& value : response) value += candidate[i] - stereoSolverGains[i];
                    else
                    {
                        Biquad changed;
                        setStereoShape(changed, stereoSolverCursor, candidate[i]);
                        for (size_t b = 0; b < response.size(); ++b)
                            response[b] += changed.getMagnitudeDb(responseProbe[b]) - current.getMagnitudeDb(responseProbe[b]);
                    }
                    const double objective = stereoObjective(candidate, response);
                    if (objective + 1.0e-7 < best) { best = objective; selected = candidate; selectedResponse = response; }
                }
                if (selected != stereoSolverGains) stereoSweepImproved = true;
                stereoSolverGains = selected;
                stereoSolverResponse = selectedResponse;
                if (++stereoSolverCoordinates >= 4096) stereoSolverStep = 0.0f;
                if (++stereoSolverCursor == stereoParameters)
                {
                    stereoSolverCursor = 0;
                    if (!stereoSweepImproved) stereoSolverStep *= 0.5f;
                    stereoSweepImproved = false;
                }
            }
            if (stereoSolverStep >= 0.015625f)
            {
                if (stereoSolverCursor == 0 || stereoSolverCoordinates == 8) publishStereoSolution(revision);
                return true;
            }
        }
        if (!publishStereoSolution(revision)) return true;
        stereoSolutionPublished = true;
        return false;
    }

    bool publishStereoSolution(uint64_t revision)
    {
        if (revision != stereoContextRevision.load(std::memory_order_acquire)) return false;
        auto gains = stereoSolverGains;
        constrainStereoSolution(gains);
        if (revision != stereoContextRevision.load(std::memory_order_acquire)) return false;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        std::array<float, 2> summary{ gains.back(), gains.back() };
        for (int shape = 0; shape < stereoShapes; ++shape)
        {
            Biquad filter;
            setStereoShape(filter, shape, gains[static_cast<size_t>(shape)]);
            for (size_t i = 0; i < summary.size(); ++i) summary[i] += filter.getMagnitudeDb(stereoSummaryProbes[i]);
        }
#endif
        const auto sequence = beginSeqWrite(stereoTargetSequence);
        for (size_t i = 0; i < gains.size(); ++i)
            stereoPublishedGains[i].store(gains[i], std::memory_order_relaxed);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        for (size_t i = 0; i < summary.size(); ++i) stereoPublishedSummary[i].store(summary[i], std::memory_order_relaxed);
#endif
        stereoPublishedRevision.store(revision, std::memory_order_relaxed);
        stereoPublishedSettled.store(stereoSolverStep < 0.015625f, std::memory_order_relaxed);
        endSeqWrite(stereoTargetSequence, sequence);
        return true;
    }

    static bool arraysEqual(const std::array<float, numBands>& left,
                            const std::array<float, numBands>& right) noexcept
    {
        for (int band = 0; band < numBands; ++band)
            if (left[static_cast<size_t>(band)] != right[static_cast<size_t>(band)])
                return false;
        return true;
    }

    // Seqlock protocol (single writer per lock), following the C++ memory model:
    // writer: seq=odd (relaxed); release fence; relaxed data stores; seq=even (release).
    // reader: seq (acquire); relaxed data loads; acquire fence; seq (relaxed).
    // The fences guarantee that a reader observing any data store also observes
    // the odd sequence value, so a torn snapshot is always detected.
    static uint64_t beginSeqWrite(std::atomic<uint64_t>& sequence) noexcept
    {
        const auto value = sequence.load(std::memory_order_relaxed) + 1u;
        sequence.store(value, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        return value;
    }

    static void endSeqWrite(std::atomic<uint64_t>& sequence, uint64_t oddValue) noexcept
    {
        sequence.store(oddValue + 1u, std::memory_order_release);
    }

    static bool endSeqRead(const std::atomic<uint64_t>& sequence, uint64_t before) noexcept
    {
        std::atomic_thread_fence(std::memory_order_acquire);
        return sequence.load(std::memory_order_relaxed) == before;
    }

    void publishTrackContext(const AudioAnalyzer::SpectralProfile& learnedProfile,
                             const ProfileManager::ReferenceProfile& targetProfile,
                             float matchAmountPct,
                             bool isMasterMode,
                             int profileIndex,
                             bool learnInProgress) noexcept
    {
        std::array<float, numBands> learnedStereo = learnedProfile.stereoDb;
        std::array<float, numBands> referenceStereo = targetProfile.targetStereoDb;
        const bool resetRequested = trackResetRequested.exchange(false, std::memory_order_acq_rel);
        // A changed learned profile is detected from its content. Starting a
        // Learn does not create a new epoch: AudioAnalyzer keeps serving the
        // previous valid profile until the new one is complete, so bumping the
        // epoch here would republish the old Learn result under a new epoch.
        const bool groupChange = resetRequested || !trackAudioContextInitialised
            || trackAudioContextLearnedValid != learnedProfile.isValid
            || trackAudioContextLearnedRevision != learnedProfile.revision;
        const bool structuralChange = resetRequested
            || !trackAudioContextInitialised
            || trackAudioContextMasterMode != isMasterMode
            || trackAudioContextProfileIndex != profileIndex
            || trackAudioContextLearnedValid != learnedProfile.isValid
            || trackAudioContextLearnedRevision != learnedProfile.revision
            || !arraysEqual(trackAudioContextLearnedStereo, learnedStereo)
            || !arraysEqual(trackAudioContextReferenceStereo, referenceStereo);
        const bool learnedProfileChanged = trackAudioContextInitialised && learnedProfile.isValid
            && (!trackAudioContextLearnedValid
                || trackAudioContextLearnedRevision != learnedProfile.revision
                || !arraysEqual(trackAudioContextLearnedStereo, learnedStereo));
        const bool amountChanged = !trackAudioContextInitialised
            || std::abs(trackAudioContextMatchAmountPct - matchAmountPct) > 0.0001f;
        const bool learnStateChanged = !trackAudioContextInitialised
            || trackAudioContextLearnInProgress != learnInProgress;

        if (!structuralChange && !amountChanged && !learnStateChanged)
            return;

        if (resetRequested || isMasterMode)
            trackProfileTargetPending = false;
        if (learnedProfileChanged)
        {
            trackProfileTransitionActive = true;
            trackProfileTargetPending = !isMasterMode;
        }

        // Only this (audio) thread writes the context, epoch and revision.
        const auto sequence = beginSeqWrite(trackContextSequence);
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            controlLearnedStereoDb[index].store(learnedStereo[index], std::memory_order_relaxed);
            controlReferenceStereoDb[index].store(referenceStereo[index], std::memory_order_relaxed);
        }
        if (groupChange)
        {
            controlHasGroupWeights.store(learnedProfile.hasGroupWeights, std::memory_order_relaxed);
            controlGroupSampleRate.store(learnedProfile.groupSampleRate, std::memory_order_relaxed);
            for (int group = 0; group < AudioAnalyzer::spectralGroups; ++group)
            {
                const auto index = static_cast<size_t>(group);
                controlGroupBin[index].store(learnedProfile.groupBin[index], std::memory_order_relaxed);
                controlGroupWeight[index].store(learnedProfile.groupWeight[index], std::memory_order_relaxed);
            }
        }
        controlLearnedValid.store(learnedProfile.isValid, std::memory_order_relaxed);
        controlMatchAmountPct.store(matchAmountPct, std::memory_order_relaxed);
        controlMasterMode.store(isMasterMode, std::memory_order_relaxed);
        controlProfileIndex.store(profileIndex, std::memory_order_relaxed);
        controlLearnInProgress.store(learnInProgress, std::memory_order_relaxed);
        if (structuralChange)
            trackEpoch.store(trackEpoch.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
        trackContextRevision.store(trackContextRevision.load(std::memory_order_relaxed) + 1u,
                                   std::memory_order_relaxed);
        endSeqWrite(trackContextSequence, sequence);

        trackAudioContextInitialised = true;
        trackAudioContextMasterMode = isMasterMode;
        trackAudioContextProfileIndex = profileIndex;
        trackAudioContextLearnedValid = learnedProfile.isValid;
        trackAudioContextLearnedRevision = learnedProfile.revision;
        trackAudioContextMatchAmountPct = matchAmountPct;
        trackAudioContextLearnInProgress = learnInProgress;
        trackAudioContextLearnedStereo = learnedStereo;
        trackAudioContextReferenceStereo = referenceStereo;
    }

    bool readTrackContext(std::array<float, numBands>& learnedStereo,
                          std::array<float, numBands>& referenceStereo,
                          bool& learnedValid,
                          float& matchAmountPct,
                          bool& isMasterMode,
                          int& profileIndex,
                          bool& learnInProgress,
                          std::array<float, AudioAnalyzer::spectralGroups>& groupBin,
                          std::array<float, AudioAnalyzer::spectralGroups>& groupWeight,
                          float& groupSampleRate,
                          bool& hasGroupWeights,
                          uint64_t& epoch,
                          uint64_t& revision) const noexcept
    {
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            const auto before = trackContextSequence.load(std::memory_order_acquire);
            if ((before & 1u) != 0u)
                continue;

            for (int band = 0; band < numBands; ++band)
            {
                const auto index = static_cast<size_t>(band);
                learnedStereo[index] = controlLearnedStereoDb[index].load(std::memory_order_relaxed);
                referenceStereo[index] = controlReferenceStereoDb[index].load(std::memory_order_relaxed);
            }
            learnedValid = controlLearnedValid.load(std::memory_order_relaxed);
            matchAmountPct = controlMatchAmountPct.load(std::memory_order_relaxed);
            isMasterMode = controlMasterMode.load(std::memory_order_relaxed);
            profileIndex = controlProfileIndex.load(std::memory_order_relaxed);
            learnInProgress = controlLearnInProgress.load(std::memory_order_relaxed);
            hasGroupWeights = controlHasGroupWeights.load(std::memory_order_relaxed);
            groupSampleRate = controlGroupSampleRate.load(std::memory_order_relaxed);
            if (hasGroupWeights)
            {
                for (int group = 0; group < AudioAnalyzer::spectralGroups; ++group)
                {
                    const auto index = static_cast<size_t>(group);
                    groupBin[index] = controlGroupBin[index].load(std::memory_order_relaxed);
                    groupWeight[index] = controlGroupWeight[index].load(std::memory_order_relaxed);
                }
            }
            epoch = trackEpoch.load(std::memory_order_relaxed);
            revision = trackContextRevision.load(std::memory_order_relaxed);

            if (endSeqRead(trackContextSequence, before))
                return true;
        }
        return false;
    }

    bool readAppliedTrackGains(std::array<float, numBands>& gains) const noexcept
    {
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            const auto before = appliedGainSequence.load(std::memory_order_acquire);
            if ((before & 1u) != 0u)
                continue;

            for (int band = 0; band < numBands; ++band)
                gains[static_cast<size_t>(band)] = appliedTrackGainDb[static_cast<size_t>(band)].load(std::memory_order_relaxed);

            if (endSeqRead(appliedGainSequence, before))
                return true;
        }
        return false;
    }

    void loadTrackTargetSnapshot() noexcept
    {
        // The audio thread is the only writer of epoch/revision, so these
        // reads are always its own latest published values.
        const auto expectedEpoch = trackEpoch.load(std::memory_order_relaxed);
        const auto expectedRevision = trackContextRevision.load(std::memory_order_relaxed);
        const auto before = targetSequence.load(std::memory_order_acquire);
        if ((before & 1u) != 0u)
        {
            // Keep the old Track correction until the control thread publishes
            // its first target for the newly learned profile.
            if (trackAudioTargetEpoch != expectedEpoch && !trackProfileTargetPending)
                targetStereoGainDb.fill(0.0f);
            return;
        }

        std::array<float, numBands> snapshot{};
        for (int band = 0; band < numBands; ++band)
            snapshot[static_cast<size_t>(band)] = targetGainDb[static_cast<size_t>(band)].load(std::memory_order_relaxed);

        const auto publishedEpoch = targetEpoch.load(std::memory_order_relaxed);
        const auto publishedRevision = targetRevision.load(std::memory_order_relaxed);

        if (!endSeqRead(targetSequence, before)
            || publishedEpoch != expectedEpoch || publishedRevision != expectedRevision)
        {
            if (trackAudioTargetEpoch != expectedEpoch && !trackProfileTargetPending)
                targetStereoGainDb.fill(0.0f);
            return;
        }

        targetStereoGainDb = snapshot;
        trackAudioTargetEpoch = publishedEpoch;
        trackProfileTargetPending = false;
    }

    float trackMinimumGainDb(size_t index) const noexcept
    {
#if defined(BALANCER_ENABLE_TRACK_CUT_TEST_HOOK)
        // Band 22 is displayed as 2.7 kHz; its exact center is about 2665 Hz.
        if (testRelaxHighBandCut && index >= 22 && index < static_cast<size_t>(numBands))
            return -30.0f;
#else
        juce::ignoreUnused(index);
#endif
        return -15.0f;
    }

    void publishTargetSnapshot(const std::array<float, numBands>& gains,
                               uint64_t epoch,
                               uint64_t revision) noexcept
    {
        const auto sequence = beginSeqWrite(targetSequence);
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            targetGainDb[index].store(juce::jlimit(trackMinimumGainDb(index), 15.0f, gains[index]), std::memory_order_relaxed);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            diagnosticRequestedStereoGainDb[index].store(gains[index], std::memory_order_relaxed);
#endif
        }
        targetEpoch.store(epoch, std::memory_order_relaxed);
        targetRevision.store(revision, std::memory_order_relaxed);
        endSeqWrite(targetSequence, sequence);
    }
    void calculateResponse(const std::array<float, numBands>& gains,
                           std::array<float, numBands>& rawResponse,
                           std::array<float, numBands>& normalisedResponse) const noexcept
    {
        rawResponse.fill(0.0f);
        for (int filterBand = 0; filterBand < numBands; ++filterBand)
        {
            Biquad filter;
            const auto filterIndex = static_cast<size_t>(filterBand);
            filter.setPeak(bandCosOmega[filterIndex], bandSinOmega[filterIndex], 3.6f, gains[filterIndex]);
            for (int probeBand = 0; probeBand < numBands; ++probeBand)
            {
                const auto probeIndex = static_cast<size_t>(probeBand);
                rawResponse[probeIndex] += filter.getMagnitudeDb(responseProbe[probeIndex]);
            }
        }

        float mean = 0.0f;
        for (const auto value : rawResponse)
            mean += value;
        mean /= static_cast<float>(numBands);
        for (int band = 0; band < numBands; ++band)
            normalisedResponse[static_cast<size_t>(band)] = rawResponse[static_cast<size_t>(band)] - mean;
    }

    bool prepareWeightedNodes(const std::array<float, AudioAnalyzer::spectralGroups>& groupBin,
                              const std::array<float, AudioAnalyzer::spectralGroups>& groupWeight,
                              float groupSampleRate, bool hasGroupWeights) noexcept
    {
        weightedNodeCount = 0;
        if (!hasGroupWeights || !std::isfinite(groupSampleRate)
            || std::abs(static_cast<double>(groupSampleRate) - sampleRate) > sampleRate * 0.0001)
            return false;

        std::array<double, numBands> totals{};
        for (int band = 0; band < numBands; ++band)
        {
            for (int group = 0; group < AudioAnalyzer::spectralGroupsPerBand; ++group)
            {
                const auto index = static_cast<size_t>(band * AudioAnalyzer::spectralGroupsPerBand + group);
                const float weight = groupWeight[index];
                const float bin = groupBin[index];
                if (!std::isfinite(weight) || weight < 0.0f || !std::isfinite(bin)
                    || (weight > 0.0f && (bin < 1.0f || bin >= static_cast<float>(AudioAnalyzer::numBins))))
                {
                    weightedNodeCount = 0;
                    return false;
                }
                totals[static_cast<size_t>(band)] += weight;
                if (weight <= 0.0f)
                    continue;

                const double omega = 2.0 * juce::MathConstants<double>::pi
                    * static_cast<double>(bin) / AudioAnalyzer::fftSize;
                weightedNodes[weightedNodeCount++] = {
                    band, weight,
                    { static_cast<float>(std::cos(omega)), static_cast<float>(std::sin(omega)),
                      static_cast<float>(std::cos(2.0 * omega)), static_cast<float>(std::sin(2.0 * omega)) }
                };
            }
        }
        for (const auto total : totals)
            if (std::abs(total - 1.0) > 0.01)
            {
                weightedNodeCount = 0;
                return false;
            }
        return weightedNodeCount > 0;
    }

    void calculateWeightedResponse(const std::array<float, numBands>& gains,
                                   std::array<float, AudioAnalyzer::spectralGroups>& nodeResponseDb,
                                   std::array<float, numBands>& rawResponse,
                                   std::array<float, numBands>& normalisedResponse) const noexcept
    {
        std::array<Biquad, numBands> filters{};
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            filters[index].setPeak(bandCosOmega[index], bandSinOmega[index], 3.6f, gains[index]);
        }
        std::array<double, numBands> energy{};
        for (size_t nodeIndex = 0; nodeIndex < weightedNodeCount; ++nodeIndex)
        {
            const auto& node = weightedNodes[nodeIndex];
            float responseDb = 0.0f;
            for (const auto& filter : filters)
                responseDb += filter.getMagnitudeDb(node.probe);
            nodeResponseDb[nodeIndex] = responseDb;
            energy[static_cast<size_t>(node.band)] += node.weight
                * std::pow(10.0, static_cast<double>(responseDb) / 10.0);
        }
        float mean = 0.0f;
        for (size_t band = 0; band < rawResponse.size(); ++band)
        {
            rawResponse[band] = static_cast<float>(10.0 * std::log10(juce::jmax(1.0e-20, energy[band])));
            mean += rawResponse[band];
        }
        mean /= static_cast<float>(numBands);
        for (size_t band = 0; band < normalisedResponse.size(); ++band)
            normalisedResponse[band] = rawResponse[band] - mean;
    }

    void weightedCandidateResponse(const Biquad& oldFilter, const Biquad& newFilter,
                                   const std::array<float, AudioAnalyzer::spectralGroups>& currentNodeDb,
                                   std::array<float, AudioAnalyzer::spectralGroups>& candidateNodeDb,
                                   std::array<float, numBands>& rawResponse,
                                   std::array<float, numBands>& normalisedResponse) const noexcept
    {
        std::array<double, numBands> energy{};
        for (size_t nodeIndex = 0; nodeIndex < weightedNodeCount; ++nodeIndex)
        {
            const auto& node = weightedNodes[nodeIndex];
            const float responseDb = currentNodeDb[nodeIndex]
                + newFilter.getMagnitudeDb(node.probe) - oldFilter.getMagnitudeDb(node.probe);
            candidateNodeDb[nodeIndex] = responseDb;
            energy[static_cast<size_t>(node.band)] += node.weight
                * std::pow(10.0, static_cast<double>(responseDb) / 10.0);
        }
        float mean = 0.0f;
        for (size_t band = 0; band < rawResponse.size(); ++band)
        {
            rawResponse[band] = static_cast<float>(10.0 * std::log10(juce::jmax(1.0e-20, energy[band])));
            mean += rawResponse[band];
        }
        mean /= static_cast<float>(numBands);
        for (size_t band = 0; band < normalisedResponse.size(); ++band)
            normalisedResponse[band] = rawResponse[band] - mean;
    }

    // A locked band's normalised response must stay within lockToleranceDb of
    // the range spanned by its active target and its permanent lock response.
    // Protection engages once the band is inside that interval; after a Match
    // change it re-engages as soon as the band has moved back into it.
    static constexpr float lockToleranceDb = 0.75f;
    static constexpr float minimumAppliedStepDb = 0.005f;

    static float lockedActiveTarget(float amountTarget, float cap) noexcept
    {
        return juce::jlimit(juce::jmin(0.0f, cap), juce::jmax(0.0f, cap), amountTarget);
    }

    bool applyTrackCandidate(int candidateBand,
                             float requestedStep,
                             bool limitToTargetResponse,
                             float targetResponse,
                             const std::array<float, numBands>& lockLower,
                             const std::array<float, numBands>& lockUpper,
                             const std::array<bool, numBands>& locked,
                             std::array<float, numBands>& gains,
                             std::array<float, numBands>& rawResponse,
                             std::array<float, numBands>& normalisedResponse,
                             int& blockedByBand,
                             int* limitingBand = nullptr) const noexcept
    {
        blockedByBand = -1;
        if (limitingBand != nullptr)
            *limitingBand = -1;
        const auto candidateIndex = static_cast<size_t>(candidateBand);
        const float currentGain = gains[candidateIndex];
        const float limitedGain = juce::jlimit(trackMinimumGainDb(candidateIndex), 15.0f, currentGain + requestedStep);
        const float step = limitedGain - currentGain;
        if (std::abs(step) < 0.0001f)
            return false;

        Biquad oldFilter;
        Biquad newFilter;
        oldFilter.setPeak(bandCosOmega[candidateIndex], bandSinOmega[candidateIndex], 3.6f, currentGain);
        newFilter.setPeak(bandCosOmega[candidateIndex], bandSinOmega[candidateIndex], 3.6f, limitedGain);

        std::array<float, numBands> responseDelta{};
        float deltaMean = 0.0f;
        for (int probeBand = 0; probeBand < numBands; ++probeBand)
        {
            const auto probeIndex = static_cast<size_t>(probeBand);
            const float omega = static_cast<float>(2.0 * juce::MathConstants<double>::pi
                * static_cast<double>(centerFreqs[probeIndex]) / sampleRate);
            responseDelta[probeIndex] = newFilter.getMagnitudeDb(omega) - oldFilter.getMagnitudeDb(omega);
            deltaMean += responseDelta[probeIndex];
        }
        deltaMean /= static_cast<float>(numBands);

        // The normalised candidate response is linear in alpha:
        // response(alpha) = current + alpha * (candidate - current).
        std::array<float, numBands> candidateDelta{};
        for (int band = 0; band < numBands; ++band)
            candidateDelta[static_cast<size_t>(band)] = responseDelta[static_cast<size_t>(band)] - deltaMean;

        float alpha = 1.0f;
        if (limitToTargetResponse)
        {
            const float currentError = targetResponse - normalisedResponse[candidateIndex];
            const float ownDelta = candidateDelta[candidateIndex];
            if (currentError * ownDelta > 0.0f && std::abs(ownDelta) > std::abs(currentError))
                alpha = std::abs(currentError / ownDelta);
        }

        // Check the whole candidate response for every locked band, in both
        // directions. A band already outside its interval may only move back.
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            if (!locked[index])
                continue;

            const float delta = candidateDelta[index];
            if (std::abs(delta) < 1.0e-6f)
                continue;

            const float current = normalisedResponse[index];
            const float lower = lockLower[index];
            const float upper = lockUpper[index];
            const float candidate = current + delta;
            float limit = 1.0f;
            if (delta > 0.0f)
            {
                if (current >= upper)
                    limit = 0.0f;
                else if (candidate > upper)
                    limit = (upper - current) / delta;
            }
            else
            {
                if (current <= lower)
                    limit = 0.0f;
                else if (candidate < lower)
                    limit = (lower - current) / delta;
            }

            if (limit < alpha)
            {
                alpha = juce::jmax(0.0f, limit);
                blockedByBand = band != candidateBand ? band : -1;
                if (limitingBand != nullptr)
                    *limitingBand = band;
            }
        }

        alpha = juce::jlimit(0.0f, 1.0f, alpha);
        const float appliedStep = step * alpha;
        if (std::abs(appliedStep) < minimumAppliedStepDb)
            return false;

        blockedByBand = -1;
        gains[candidateIndex] = currentGain + appliedStep;
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            rawResponse[index] += responseDelta[index] * alpha;
        }

        float mean = 0.0f;
        for (const auto value : rawResponse)
            mean += value;
        mean /= static_cast<float>(numBands);
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            normalisedResponse[index] = rawResponse[index] - mean;
        }
        return true;
    }

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    // Fixed word layout of one band in the diagnostic snapshot. Words are
    // atomics so that a reader racing the writer is never a data race; the
    // sequence counter then rejects a torn copy.
    enum TrackDiagnosticWord : int
    {
        diagStatus, diagFlags, diagFull, diagAmount, diagResponse, diagActive, diagResidual,
        diagCap, diagLower, diagUpper, diagBlocked, diagLimited, diagDrift, diagMaxDrift,
        diagDriftEvents, diagStamp, diagWordsPerBand
    };

    static uint32_t floatWord(float value) noexcept { return std::bit_cast<uint32_t>(value); }
    static float wordFloat(uint32_t word) noexcept { return std::bit_cast<float>(word); }

    TrackBandDiagnostics loadTrackBandDiagnostics(int band) const noexcept
    {
        const auto base = static_cast<size_t>(band * diagWordsPerBand);
        const auto word = [this, base](int field)
        {
            return trackDiagnosticWords[base + static_cast<size_t>(field)].load(std::memory_order_relaxed);
        };
        TrackBandDiagnostics d;
        d.status = static_cast<int>(word(diagStatus));
        d.locked = (word(diagFlags) & 1u) != 0u;
        d.lockEngaged = (word(diagFlags) & 2u) != 0u;
        d.fullDifferenceDb = wordFloat(word(diagFull));
        d.amountTargetDb = wordFloat(word(diagAmount));
        d.normalisedResponseDb = wordFloat(word(diagResponse));
        d.activeTargetDb = wordFloat(word(diagActive));
        d.residualDb = wordFloat(word(diagResidual));
        d.permanentCapDb = wordFloat(word(diagCap));
        d.lockLowerDb = wordFloat(word(diagLower));
        d.lockUpperDb = wordFloat(word(diagUpper));
        d.blockedByBand = static_cast<int>(word(diagBlocked));
        d.limitedByBand = static_cast<int>(word(diagLimited));
        d.driftExcessDb = wordFloat(word(diagDrift));
        d.maxDriftExcessDb = wordFloat(word(diagMaxDrift));
        d.driftEvents = word(diagDriftEvents);
        d.updateStamp = word(diagStamp);
        return d;
    }

    void storeTrackBandDiagnostics(int band, const TrackBandDiagnostics& d) noexcept
    {
        const auto base = static_cast<size_t>(band * diagWordsPerBand);
        const auto put = [this, base](int field, uint32_t value)
        {
            trackDiagnosticWords[base + static_cast<size_t>(field)].store(value, std::memory_order_relaxed);
        };
        put(diagStatus, static_cast<uint32_t>(d.status));
        put(diagFlags, (d.locked ? 1u : 0u) | (d.lockEngaged ? 2u : 0u));
        put(diagFull, floatWord(d.fullDifferenceDb));
        put(diagAmount, floatWord(d.amountTargetDb));
        put(diagResponse, floatWord(d.normalisedResponseDb));
        put(diagActive, floatWord(d.activeTargetDb));
        put(diagResidual, floatWord(d.residualDb));
        put(diagCap, floatWord(d.permanentCapDb));
        put(diagLower, floatWord(d.lockLowerDb));
        put(diagUpper, floatWord(d.lockUpperDb));
        put(diagBlocked, static_cast<uint32_t>(d.blockedByBand));
        put(diagLimited, static_cast<uint32_t>(d.limitedByBand));
        put(diagDrift, floatWord(d.driftExcessDb));
        put(diagMaxDrift, floatWord(d.maxDriftExcessDb));
        put(diagDriftEvents, d.driftEvents);
        put(diagStamp, d.updateStamp);
    }

    // Single writer: the control thread (or reset()/prepare() while it is stopped).
    void publishTrackDiagnosticsSnapshot(const std::array<TrackBandDiagnostics, numBands>& bands,
                                         uint64_t epoch, uint64_t revision, float matchAmountPct) noexcept
    {
        const auto update = trackDiagnosticUpdate.load(std::memory_order_relaxed) + 1u;
        const auto sequence = beginSeqWrite(trackDiagnosticSequence);
        trackDiagnosticUpdate.store(update, std::memory_order_relaxed);
        trackDiagnosticEpoch.store(epoch, std::memory_order_relaxed);
        trackDiagnosticRevision.store(revision, std::memory_order_relaxed);
        trackDiagnosticMatchAmountPct.store(matchAmountPct, std::memory_order_relaxed);
        for (int band = 0; band < numBands; ++band)
        {
            auto d = bands[static_cast<size_t>(band)];
            d.updateStamp = static_cast<uint32_t>(update);
            storeTrackBandDiagnostics(band, d);
        }
        endSeqWrite(trackDiagnosticSequence, sequence);
    }

    bool trackDiagnosticsPublishDue(uint64_t epoch) noexcept
    {
        const auto now = std::chrono::steady_clock::now();
        if (!trackDiagnosticPublished
            || trackDiagnosticEpochPublished != epoch
            || now - lastTrackDiagnosticPublish >= std::chrono::milliseconds(40))
        {
            trackDiagnosticPublished = true;
            trackDiagnosticEpochPublished = epoch;
            lastTrackDiagnosticPublish = now;
            return true;
        }
        return false;
    }

    void resetTrackDriftDiagnostics() noexcept
    {
        trackDriftReferenceValid = false;
        trackDriftMaxExcessDb.fill(0.0f);
        trackDriftEvents.fill(0u);
    }

    void clearTrackDiagnostics() noexcept
    {
        resetTrackDriftDiagnostics();
        std::array<TrackBandDiagnostics, numBands> cleared{};
        publishTrackDiagnosticsSnapshot(cleared, 0u, 0u, 0.0f);
    }

    // How far each band is outside the interval it was protected by at the end of
    // the previous control update (0 when it was not protected then).
    static void measureProtectedDrift(const std::array<bool, numBands>& previouslyEngaged,
                                      const std::array<float, numBands>& previousLower,
                                      const std::array<float, numBands>& previousUpper,
                                      const std::array<float, numBands>& normalisedResponse,
                                      std::array<float, numBands>& excessDb) noexcept
    {
        for (size_t index = 0; index < static_cast<size_t>(numBands); ++index)
            excessDb[index] = previouslyEngaged[index]
                ? juce::jmax(0.0f, previousLower[index] - normalisedResponse[index],
                             normalisedResponse[index] - previousUpper[index])
                : 0.0f;
    }
#endif

    void lockTrackBand(size_t index, float response) noexcept
    {
        trackLocked[index] = true;
        trackStatus[index] = TrackBandStatus::ReferenceLocked;
        trackLockedResponse[index] = response;
        trackPermanentCap[index] = response;
        trackLockEngaged[index] = true;
    }

    bool computeTrackControlStep()
    {
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        if (trackDiagnosticsClearRequested.exchange(false, std::memory_order_acq_rel))
            clearTrackDiagnostics();
#endif

        std::array<float, numBands> learned{}, reference{}, applied{};
        std::array<float, AudioAnalyzer::spectralGroups> groupBin{}, groupWeight{};
        bool valid = false, master = false, learning = false, hasGroupWeights = false;
        float amount = 0.0f, groupSampleRate = 0.0f;
        int profileIndex = 0;
        uint64_t epoch = 0, revision = 0;
        if (!readTrackContext(learned, reference, valid, amount, master, profileIndex,
                              learning, groupBin, groupWeight, groupSampleRate, hasGroupWeights,
                              epoch, revision) || !readAppliedTrackGains(applied))
            return true;

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        std::array<float, numBands> raw{}, response{};
        calculateResponse(applied, raw, response);
        for (size_t i = 0; i < applied.size(); ++i)
            diagnosticAppliedStereoResponseDb[i].store(raw[i], std::memory_order_relaxed);
        diagnosticMatchEqLrResponseDifferenceDb.store(0.0f, std::memory_order_relaxed);
#endif
        if (master || learning)
            return false;
        if (!valid)
        {
            std::array<float, numBands> neutral{};
            publishTargetSnapshot(neutral, epoch, revision);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            resetTrackDriftDiagnostics();
            std::array<TrackBandDiagnostics, numBands> inactive{};
            publishTrackDiagnosticsSnapshot(inactive, epoch, revision, amount);
#endif
            jointSolverInitialised = false;
            weightedNodeCount = 0;
            return false;
        }

        std::array<float, numBands> full{}, target{};
        std::array<bool, numBands> hasSignal{};
        float mean = 0.0f;
        for (size_t i = 0; i < full.size(); ++i)
        {
            if (!std::isfinite(learned[i]) || !std::isfinite(reference[i]) || !std::isfinite(applied[i]))
                return false;
            full[i] = reference[i] - learned[i];
            mean += full[i];
            hasSignal[i] = learned[i] > -60.0f;
        }
        mean /= static_cast<float>(numBands);
        const float scale = juce::jlimit(0.0f, 1.0f, amount * 0.01f);
        for (size_t i = 0; i < full.size(); ++i)
        {
            full[i] -= mean;
            target[i] = full[i] * scale;
        }

        if (weightedNodesEpoch != epoch)
        {
            jointSolverWeighted = prepareWeightedNodes(groupBin, groupWeight, groupSampleRate, hasGroupWeights);
            weightedNodesEpoch = epoch;
        }
        if (!jointSolverInitialised || jointSolverEpoch != epoch || jointSolverRevision != revision)
        {
            jointSolverInitialised = true;
            jointSolverEpoch = epoch;
            jointSolverRevision = revision;
            jointSolverStepDb = 2.0f;
            jointSolverBandCursor = 0;
            jointSolverSweepImproved = false;
            jointSolverGains = applied;
            for (size_t i = 0; i < jointSolverGains.size(); ++i)
                jointSolverGains[i] = juce::jlimit(trackMinimumGainDb(i),
                    hasSignal[i] ? 15.0f : 0.0f, jointSolverGains[i]);
            if (jointSolverWeighted)
                calculateWeightedResponse(jointSolverGains, jointSolverNodeDb,
                                          jointSolverRawResponse, jointSolverResponse);
            else
                calculateResponse(jointSolverGains, jointSolverRawResponse, jointSolverResponse);
        }

        constexpr float smoothWeight = 0.3f;
        constexpr float minimumStepDb = 0.015625f;
        if (scale <= 0.000001f)
        {
            jointSolverGains.fill(0.0f);
            jointSolverStepDb = 0.0f;
            jointSolverBandCursor = 0;
            jointSolverSweepImproved = false;
            if (jointSolverWeighted)
                calculateWeightedResponse(jointSolverGains, jointSolverNodeDb,
                                          jointSolverRawResponse, jointSolverResponse);
            else
                calculateResponse(jointSolverGains, jointSolverRawResponse, jointSolverResponse);
        }
        else if (jointSolverStepDb >= minimumStepDb)
        {
            const auto cost = [&](const std::array<float, numBands>& curve,
                                  const std::array<float, numBands>& gains)
            {
                double value = 0.0;
                for (size_t i = 0; i < gains.size(); ++i)
                {
                    const double error = curve[i] - target[i];
                    value += error * error;
                    if (i != 0)
                    {
                        const double delta = gains[i] - gains[i - 1];
                        value += smoothWeight * delta * delta;
                    }
                }
                return value;
            };

            constexpr int bandsPerTick = 2;
            const int endBand = juce::jmin(numBands, jointSolverBandCursor + bandsPerTick);
            for (; jointSolverBandCursor < endBand; ++jointSolverBandCursor)
            {
                const auto i = static_cast<size_t>(jointSolverBandCursor);
                const float original = jointSolverGains[i];
                Biquad oldFilter;
                oldFilter.setPeak(bandCosOmega[i], bandSinOmega[i], 3.6f, original);
                float chosen = original;
                double bestCost = cost(jointSolverResponse, jointSolverGains);
                auto chosenRaw = jointSolverRawResponse;
                auto chosenResponse = jointSolverResponse;
                auto chosenNodes = jointSolverNodeDb;
                for (float direction : { -1.0f, 1.0f })
                {
                    const float candidate = juce::jlimit(trackMinimumGainDb(i),
                        hasSignal[i] ? 15.0f : 0.0f, original + direction * jointSolverStepDb);
                    if (candidate == original)
                        continue;
                    Biquad candidateFilter;
                    candidateFilter.setPeak(bandCosOmega[i], bandSinOmega[i], 3.6f, candidate);
                    std::array<float, numBands> candidateRaw{}, candidateResponse{};
                    std::array<float, AudioAnalyzer::spectralGroups> candidateNodes{};
                    if (jointSolverWeighted)
                    {
                        weightedCandidateResponse(oldFilter, candidateFilter, jointSolverNodeDb,
                                                  candidateNodes, candidateRaw, candidateResponse);
                    }
                    else
                    {
                        float candidateMean = 0.0f;
                        for (size_t probe = 0; probe < candidateRaw.size(); ++probe)
                        {
                            candidateRaw[probe] = jointSolverRawResponse[probe]
                                + candidateFilter.getMagnitudeDb(responseProbe[probe])
                                - oldFilter.getMagnitudeDb(responseProbe[probe]);
                            candidateMean += candidateRaw[probe];
                        }
                        candidateMean /= static_cast<float>(numBands);
                        for (size_t probe = 0; probe < candidateRaw.size(); ++probe)
                            candidateResponse[probe] = candidateRaw[probe] - candidateMean;
                    }
                    jointSolverGains[i] = candidate;
                    const double candidateCost = cost(candidateResponse, jointSolverGains);
                    if (candidateCost + 1.0e-7 < bestCost)
                    {
                        bestCost = candidateCost;
                        chosen = candidate;
                        chosenRaw = candidateRaw;
                        chosenResponse = candidateResponse;
                        if (jointSolverWeighted)
                            chosenNodes = candidateNodes;
                    }
                }
                jointSolverGains[i] = chosen;
                if (chosen != original)
                {
                    jointSolverSweepImproved = true;
                    jointSolverRawResponse = chosenRaw;
                    jointSolverResponse = chosenResponse;
                    if (jointSolverWeighted)
                        jointSolverNodeDb = chosenNodes;
                }
            }
            if (jointSolverBandCursor >= numBands)
            {
                if (!jointSolverSweepImproved)
                    jointSolverStepDb *= 0.5f;
                jointSolverSweepImproved = false;
                jointSolverBandCursor = 0;
            }
        }

        publishTargetSnapshot(jointSolverGains, epoch, revision);
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        std::array<TrackBandDiagnostics, numBands> diagnostics{};
#endif
        bool smoothing = false;
        for (size_t i = 0; i < jointSolverGains.size(); ++i)
        {
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            auto& d = diagnostics[i];
            const bool limited = jointSolverGains[i] <= trackMinimumGainDb(i) + 0.001f
                || jointSolverGains[i] >= (hasSignal[i] ? 15.0f : 0.0f) - 0.001f;
#endif
            const bool bandSmoothing = std::abs(applied[i] - jointSolverGains[i]) > 0.02f;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
            d.status = static_cast<int>(!hasSignal[i] ? TrackBandStatus::Inactive
                : limited ? TrackBandStatus::GainLimited
                : std::abs(target[i] - jointSolverResponse[i]) <= 0.1f ? TrackBandStatus::HeldAtAmount
                : jointSolverStepDb < minimumStepDb && !bandSmoothing ? TrackBandStatus::BestFit
                : TrackBandStatus::Active);
            d.fullDifferenceDb = full[i];
            d.amountTargetDb = target[i];
            d.normalisedResponseDb = jointSolverResponse[i];
            d.activeTargetDb = target[i];
            d.residualDb = target[i] - jointSolverResponse[i];
#endif
            smoothing = smoothing || bandSmoothing;
        }
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
        if (trackDiagnosticsPublishDue(epoch))
            publishTrackDiagnosticsSnapshot(diagnostics, epoch, revision, amount);
#endif
        return jointSolverStepDb >= minimumStepDb || smoothing
            || (scale > 0.000001f && jointSolverBandCursor != 0);
    }

#if defined(BALANCER_ENABLE_TRACK_CUT_TEST_HOOK)
    bool computeLegacyTrackControlStep()
    {
        if (trackDiagnosticsClearRequested.exchange(false, std::memory_order_acq_rel))
            clearTrackDiagnostics();

        std::array<float, numBands> learnedStereo{};
        std::array<float, numBands> referenceStereo{};
        bool learnedValid = false;
        bool isMasterMode = false;
        bool learnInProgress = false;
        bool hasGroupWeights = false;
        float matchAmountPct = 0.0f;
        float groupSampleRate = 0.0f;
        int profileIndex = 0;
        uint64_t epoch = 0;
        uint64_t revision = 0;
        std::array<float, AudioAnalyzer::spectralGroups> groupBin{}, groupWeight{};

        if (!readTrackContext(learnedStereo, referenceStereo, learnedValid,
                              matchAmountPct, isMasterMode, profileIndex,
                              learnInProgress, groupBin, groupWeight, groupSampleRate,
                              hasGroupWeights, epoch, revision))
            return true;

        std::array<float, numBands> appliedGain{};
        if (!readAppliedTrackGains(appliedGain))
            return true;

        std::array<float, numBands> rawResponse{};
        std::array<float, numBands> normalisedResponse{};
        calculateResponse(appliedGain, rawResponse, normalisedResponse);
        for (int band = 0; band < numBands; ++band)
            diagnosticAppliedStereoResponseDb[static_cast<size_t>(band)].store(rawResponse[static_cast<size_t>(band)], std::memory_order_relaxed);
        diagnosticMatchEqLrResponseDifferenceDb.store(0.0f, std::memory_order_relaxed);

        if (isMasterMode)
            return false;

        // While a new Learn runs, AudioAnalyzer still serves the previous
        // profile. Hold the current correction instead of re-adapting to it;
        // the completed profile arrives as a new epoch.
        if (learnInProgress)
            return false;

        if (!learnedValid)
        {
            std::array<float, numBands> neutral{};
            publishTargetSnapshot(neutral, epoch, revision);
            resetTrackDriftDiagnostics();
            std::array<TrackBandDiagnostics, numBands> inactive{};
            publishTrackDiagnosticsSnapshot(inactive, epoch, revision, matchAmountPct);
            return false;
        }

        bool needsFurtherControl = false;
        const float matchScale = juce::jlimit(0.0f, 1.0f, matchAmountPct * 0.01f);
        std::array<float, numBands> fullDifference{};
        std::array<float, numBands> amountTarget{};
        std::array<float, numBands> activeTarget{};
        std::array<bool, numBands> hasSignal{};
        std::array<int, numBands> blockedByBand{};
        blockedByBand.fill(-1);

        float fullDifferenceMean = 0.0f;
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            fullDifference[index] = applyMatchTolerance(referenceStereo[index] - learnedStereo[index]);
            fullDifferenceMean += fullDifference[index];
            hasSignal[index] = learnedStereo[index] > -60.0f;
        }
        fullDifferenceMean /= static_cast<float>(numBands);
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            fullDifference[index] -= fullDifferenceMean;
            amountTarget[index] = fullDifference[index] * matchScale;
        }

        const bool structuralReset = !controlStateInitialised || controlStateEpoch != epoch;
        if (structuralReset)
        {
            controlStateInitialised = true;
            controlStateEpoch = epoch;
            trackStatus.fill(TrackBandStatus::Inactive);
            trackLocked.fill(false);
            trackLockedResponse.fill(0.0f);
            trackPermanentCap.fill(0.0f);
            trackLockEngaged.fill(false);
            trackBlockedBy.fill(-1);
            resetTrackDriftDiagnostics();
        }

        // Diagnostics only: drift of bands that were protected at the end of the
        // previous update, measured before this update changes anything.
        std::array<float, numBands> driftExcess{};
        if (trackDriftReferenceValid)
        {
            measureProtectedDrift(trackDriftEngaged, trackDriftLower, trackDriftUpper,
                                  normalisedResponse, driftExcess);
            for (size_t index = 0; index < static_cast<size_t>(numBands); ++index)
            {
                trackDriftMaxExcessDb[index] = juce::jmax(trackDriftMaxExcessDb[index], driftExcess[index]);
                if (driftExcess[index] > driftEventThresholdDb)
                    ++trackDriftEvents[index];
            }
        }
        std::array<int, numBands> limitedByBand{};
        limitedByBand.fill(-1);

        const bool amountChanged = structuralReset || std::abs(controlStateMatchScale - matchScale) > 0.0001f;
        controlStateRevision = revision;
        controlStateMatchScale = matchScale;

        const auto lockedStatus = [&activeTarget, this](size_t index)
        {
            return std::abs(activeTarget[index] - trackPermanentCap[index]) > 0.0001f
                ? TrackBandStatus::ReferenceLockedHeld
                : TrackBandStatus::ReferenceLocked;
        };
        // Silent bands only release existing gain toward 0 dB; they are never boosted.
        const auto bandError = [&](size_t index)
        {
            return hasSignal[index] ? activeTarget[index] - normalisedResponse[index]
                                    : -appliedGain[index];
        };

        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            const bool blocked = trackStatus[index] == TrackBandStatus::BlockedByLockedBand;
            if (trackLocked[index])
            {
                activeTarget[index] = lockedActiveTarget(amountTarget[index], trackPermanentCap[index]);
                if (amountChanged)
                    trackLockEngaged[index] = false;
                if (!blocked)
                    trackStatus[index] = lockedStatus(index);
            }
            else
            {
                activeTarget[index] = hasSignal[index] ? amountTarget[index] : 0.0f;
                // Re-activate a held band when Match changes or when neighbours have
                // moved it outside the tolerance it was held at.
                if (trackStatus[index] == TrackBandStatus::HeldAtAmount
                    && (amountChanged || std::abs(activeTarget[index] - normalisedResponse[index]) > 0.75f))
                    trackStatus[index] = TrackBandStatus::Active;
                if (!hasSignal[index] && !blocked)
                    trackStatus[index] = TrackBandStatus::Inactive;
            }
        }

        std::array<float, numBands> lockLower{};
        std::array<float, numBands> lockUpper{};
        const auto updateLockBounds = [&](size_t index)
        {
            const float target = activeTarget[index];
            const float cap = trackPermanentCap[index];
            lockLower[index] = juce::jmin(target, cap) - lockToleranceDb;
            lockUpper[index] = juce::jmax(target, cap) + lockToleranceDb;
        };
        // A locked band moved outside its interval by a Match change is not yet
        // protected; it engages when its own correction brings it back inside.
        const auto engageLocksInsideInterval = [&]
        {
            for (size_t index = 0; index < static_cast<size_t>(numBands); ++index)
                if (trackLocked[index] && !trackLockEngaged[index]
                    && normalisedResponse[index] >= lockLower[index]
                    && normalisedResponse[index] <= lockUpper[index])
                    trackLockEngaged[index] = true;
        };
        for (size_t index = 0; index < static_cast<size_t>(numBands); ++index)
            updateLockBounds(index);
        engageLocksInsideInterval();
        // Diagnostics only: bands protected from the start of this update.
        const auto engagedAtStart = trackLockEngaged;

        // Retry a blocked band only when something that bounds it has changed.
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            if (trackStatus[index] != TrackBandStatus::BlockedByLockedBand)
                continue;

            const int blocker = trackBlockedBy[index];
            bool retry = amountChanged || blocker < 0
                || (hasSignal[index] && std::abs(bandError(index)) <= lockToleranceDb);
            if (!retry)
            {
                const auto blockerIndex = static_cast<size_t>(blocker);
                retry = !trackLockEngaged[blockerIndex]
                    || std::abs(normalisedResponse[blockerIndex] - trackBlockerResponseAtBlock[index]) > 0.05f
                    || std::abs(activeTarget[blockerIndex] - trackBlockerTargetAtBlock[index]) > 0.01f
                    || bandError(index) * trackErrorAtBlock[index] <= 0.0f;
            }

            if (retry)
            {
                trackBlockedBy[index] = -1;
                trackStatus[index] = trackLocked[index] ? lockedStatus(index)
                    : hasSignal[index] ? TrackBandStatus::Active : TrackBandStatus::Inactive;
            }
            else
            {
                blockedByBand[index] = blocker;
            }
        }

        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            if (trackStatus[index] == TrackBandStatus::BlockedByLockedBand)
                continue;

            const bool locked = trackLocked[index];
            const float error = bandError(index);
            float requestedStep = 0.0f;
            if (!hasSignal[index])
            {
                if (std::abs(appliedGain[index]) <= 0.05f)
                    continue;
                // Move the band's own gain toward 0 dB without crossing it.
                requestedStep = juce::jlimit(-0.75f, 0.75f, -appliedGain[index]);
            }
            else
            {
                if (locked)
                {
                    if (std::abs(error) <= lockToleranceDb)
                        continue;
                }
                else
                {
                    if (trackStatus[index] != TrackBandStatus::Active
                        && trackStatus[index] != TrackBandStatus::Inactive)
                        continue;

                    if (std::abs(error) <= 0.75f)
                    {
                        if (std::abs(fullDifference[index] - normalisedResponse[index]) <= 0.75f)
                        {
                            lockTrackBand(index, normalisedResponse[index]);
                            updateLockBounds(index);
                        }
                        else
                            trackStatus[index] = TrackBandStatus::HeldAtAmount;
                        continue;
                    }
                }

                Biquad currentFilter;
                Biquad unitFilter;
                currentFilter.setPeak(bandCosOmega[index], bandSinOmega[index], 3.6f, appliedGain[index]);
                unitFilter.setPeak(bandCosOmega[index], bandSinOmega[index], 3.6f, appliedGain[index] + 1.0f);
                const float omega = static_cast<float>(2.0 * juce::MathConstants<double>::pi
                    * static_cast<double>(centerFreqs[index]) / sampleRate);
                const float slope = juce::jmax(0.1f, unitFilter.getMagnitudeDb(omega) - currentFilter.getMagnitudeDb(omega));
                requestedStep = juce::jlimit(-0.75f, 0.75f, (error / slope) * 1.25f);
            }

            int blocker = -1;
            const bool applied = applyTrackCandidate(band, requestedStep, hasSignal[index],
                activeTarget[index], lockLower, lockUpper, trackLockEngaged, appliedGain, rawResponse,
                normalisedResponse, blocker, &limitedByBand[index]);

            if (!applied)
            {
                if (blocker >= 0)
                {
                    const auto blockerIndex = static_cast<size_t>(blocker);
                    trackStatus[index] = TrackBandStatus::BlockedByLockedBand;
                    trackBlockedBy[index] = blocker;
                    trackBlockerResponseAtBlock[index] = normalisedResponse[blockerIndex];
                    trackBlockerTargetAtBlock[index] = activeTarget[blockerIndex];
                    trackErrorAtBlock[index] = error;
                    blockedByBand[index] = blocker;
                }
                continue;
            }

            needsFurtherControl = true;
            engageLocksInsideInterval();
            if (!hasSignal[index] || locked)
                continue;

            if (std::abs(fullDifference[index] - normalisedResponse[index]) <= 0.75f)
            {
                lockTrackBand(index, normalisedResponse[index]);
                updateLockBounds(index);
            }
            else if (std::abs(activeTarget[index] - normalisedResponse[index]) <= 0.75f)
                trackStatus[index] = TrackBandStatus::HeldAtAmount;
        }

        publishTargetSnapshot(appliedGain, epoch, revision);

        std::array<TrackBandDiagnostics, numBands> diagnostics{};
        for (size_t index = 0; index < static_cast<size_t>(numBands); ++index)
        {
            auto& d = diagnostics[index];
            d.status = static_cast<int>(trackStatus[index]);
            d.locked = trackLocked[index];
            d.lockEngaged = trackLockEngaged[index];
            d.fullDifferenceDb = fullDifference[index];
            d.amountTargetDb = amountTarget[index];
            d.normalisedResponseDb = normalisedResponse[index];
            d.activeTargetDb = activeTarget[index];
            d.residualDb = activeTarget[index] - normalisedResponse[index];
            d.permanentCapDb = trackPermanentCap[index];
            d.lockLowerDb = lockLower[index];
            d.lockUpperDb = lockUpper[index];
            d.blockedByBand = blockedByBand[index];
            d.limitedByBand = limitedByBand[index];
            d.driftExcessDb = driftExcess[index];
            d.maxDriftExcessDb = trackDriftMaxExcessDb[index];
            d.driftEvents = trackDriftEvents[index];
        }
        publishTrackDiagnosticsSnapshot(diagnostics, epoch, revision, matchAmountPct);

        // Only bands protected through this whole update are checked next time:
        // their applied response starts and (as the smoothed gains reach this
        // target) ends inside the interval, so any excess is unexpected movement
        // rather than a band still converging into it.
        for (size_t index = 0; index < static_cast<size_t>(numBands); ++index)
            trackDriftEngaged[index] = engagedAtStart[index] && trackLockEngaged[index];
        trackDriftLower = lockLower;
        trackDriftUpper = lockUpper;
        trackDriftReferenceValid = true;
        return needsFurtherControl;
    }
#endif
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
        const bool forceCoefficients = immediate || coefficientsInvalidated;
        const float gainSmoothingAlpha = trackProfileTransitionActive
            ? profileTransitionAlpha : coeffSmoothingAlpha;

        bool gainsChanged = forceCoefficients;
        for (int b = 0; b < numBands; ++b)
        {
            const auto idx = static_cast<size_t>(b);
            const float previous = smoothedStereoGainDb[idx];
            if (immediate)
                smoothedStereoGainDb[idx] = targetStereoGainDb[idx];
            else
                smoothedStereoGainDb[idx] += gainSmoothingAlpha *
                    (targetStereoGainDb[idx] - smoothedStereoGainDb[idx]);

            if (forceCoefficients || previous != smoothedStereoGainDb[idx])
            {
                gainsChanged = true;
                leftMatchFilters[idx].setPeak(bandCosOmega[idx], bandSinOmega[idx],
                                             bandQ, smoothedStereoGainDb[idx]);
                rightMatchFilters[idx].copyCoefficientsFrom(leftMatchFilters[idx]);
            }
        }

        if (trackProfileTransitionActive && !trackProfileTargetPending)
        {
            bool settled = true;
            for (int band = 0; band < numBands; ++band)
                settled = settled
                    && std::abs(targetStereoGainDb[static_cast<size_t>(band)]
                                - smoothedStereoGainDb[static_cast<size_t>(band)]) <= 0.02f;
            if (settled)
                trackProfileTransitionActive = false;
        }

        if (gainsChanged)
        {
            const auto appliedSequence = beginSeqWrite(appliedGainSequence);
            for (int band = 0; band < numBands; ++band)
            {
                const auto index = static_cast<size_t>(band);
                appliedTrackGainDb[index].store(smoothedStereoGainDb[index], std::memory_order_relaxed);
            }
            endSeqWrite(appliedGainSequence, appliedSequence);
        }

        for (int shape = 0; shape < stereoShapes; ++shape)
        {
            const auto i = static_cast<size_t>(shape);
            const float previous = stereoSmoothedGains[i];
            const float target = stereoTargetGains[i];
            float gain = immediate ? target : previous + stereoSmoothingAlpha * (target - previous);
            if (std::abs(gain - target) < 0.0001f) gain = target;
            stereoSmoothedGains[i] = gain;
            if (forceCoefficients || previous != gain)
            {
                if (shape == 0) setStereoShape(sideLowShelf, shape, gain);
                else if (shape == stereoShapes - 1) setStereoShape(sideHighShelf, shape, gain);
                else setStereoShape(stereoPeakFilters[i - 1], shape, gain);
            }
        }
        smoothedSideLowGainDb = stereoSmoothedGains.front();
        smoothedSideHighGainDb = stereoSmoothedGains[stereoShapes - 1];

        const float previousTilt = currentTiltDb;
        currentTiltDb = immediate ? smoothedTiltDb.getTargetValue() : smoothedTiltDb.skip(64);
        if (forceCoefficients || previousTilt != currentTiltDb)
        {
            const float halfTilt = currentTiltDb * 0.5f;
            tiltLowMid.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
            tiltHighMid.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
            tiltLowSide.copyCoefficientsFrom(tiltLowMid);
            tiltHighSide.copyCoefficientsFrom(tiltHighMid);
        }
        coefficientsInvalidated = false;
    }

    double sampleRate = 44100.0;
    int samplesUntilUpdate = 0;
    bool coefficientsInvalidated = true;
    float coeffSmoothingAlpha = 0.18f;
    float profileTransitionAlpha = 0.0f;
    bool trackProfileTransitionActive = false;
    bool trackProfileTargetPending = false;
    float currentTiltDb = 0.0f;

    std::array<float, stereoShapes> stereoCos{}, stereoSin{};
    std::array<ProbeTrigonometry, numBands * 3> stereoLimitProbes{};
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    std::array<ProbeTrigonometry, 2> stereoSummaryProbes{};
    std::array<std::atomic<float>, 2> stereoPublishedSummary{};
    std::array<float, 2> stereoAudioSummary{};
#endif
    float stereoSmoothingAlpha = 0.0f;
    float stereoAudioBroadbandDb = 0.0f;
    StereoGains stereoTargetGains{}, stereoSmoothedGains{};
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> stereoBroadbandGain;
    std::array<Biquad, stereoShapes - 2> stereoPeakFilters{};
    std::atomic<uint64_t> stereoContextSequence{ 0 }, stereoContextRevision{ 0 };
    std::atomic<uint64_t> stereoTargetSequence{ 0 }, stereoPublishedRevision{ ~uint64_t{} };
    std::atomic<bool> stereoPublishedSettled{ false };
    std::array<std::atomic<float>, numBands> stereoLearnedWidth{}, stereoReferenceWidth{}, stereoSideEnergy{}, stereoSourceShape{};
    std::array<std::atomic<float>, stereoParameters> stereoPublishedGains{};
    std::atomic<bool> stereoContextValid{ false }, stereoContextLearning{ false }, stereoContextHasEnergy{ false };
    std::atomic<float> stereoContextAmount{ 0 };
    bool stereoAudioInitialised = false, stereoAudioLearning = false, stereoAudioValid = false, stereoAudioHasEnergy = false;
    uint64_t stereoAudioProfileRevision = 0, stereoSolverRevision = ~uint64_t{};
    float stereoAudioAmount = -1.0f, stereoSolverStep = 0.0f;
    int stereoSolverCursor = 0;
    int stereoSolverCoordinates = 0;
    bool stereoSweepImproved = false;
    bool stereoSolutionPublished = false;
    std::array<float, numBands> stereoAudioWidth{}, stereoAudioReference{}, stereoAudioEnergy{}, stereoAudioShape{};
    std::array<float, numBands> stereoDesired{}, stereoWeights{}, stereoUpper{}, stereoSolverResponse{};
    std::array<float, numBands> stereoSolverWidth{}, stereoSolverReference{}, stereoSolverEnergy{}, stereoSolverSource{};
    bool stereoSolverValid = false, stereoSolverHasEnergy = false;
    float stereoSolverScale = 0.0f;
    StereoGains stereoSolverGains{};

    std::array<float, numBands> centerFreqs{};
    std::array<float, numBands> bandCosOmega{};
    std::array<float, numBands> bandSinOmega{};
    std::array<ProbeTrigonometry, numBands> responseProbe{};
    float tiltLowCosOmega = 0.0f, tiltLowSinOmega = 0.0f;
    float tiltHighCosOmega = 0.0f, tiltHighSinOmega = 0.0f;

    juce::WaitableEvent controlWakeEvent;
    std::atomic<uint64_t> trackEpoch{ 1u };
    std::atomic<uint64_t> trackContextRevision{ 0u };
    std::atomic<uint64_t> trackContextSequence{ 0u };
    std::atomic<uint64_t> targetSequence{ 0u };
    std::atomic<uint64_t> targetEpoch{ 0u };
    std::atomic<uint64_t> targetRevision{ 0u };
    std::atomic<uint64_t> appliedGainSequence{ 0u };

    std::array<std::atomic<float>, numBands> controlLearnedStereoDb{};
    std::array<std::atomic<float>, numBands> controlReferenceStereoDb{};
    std::array<std::atomic<float>, AudioAnalyzer::spectralGroups> controlGroupBin{};
    std::array<std::atomic<float>, AudioAnalyzer::spectralGroups> controlGroupWeight{};
    std::array<std::atomic<float>, numBands> targetGainDb{};
    std::array<std::atomic<float>, numBands> appliedTrackGainDb{};
    std::atomic<bool> controlLearnedValid{ false };
    std::atomic<bool> controlHasGroupWeights{ false };
    std::atomic<float> controlGroupSampleRate{ 0.0f };
    std::atomic<float> controlMatchAmountPct{ 0.0f };
    std::atomic<bool> controlMasterMode{ false };
    std::atomic<int> controlProfileIndex{ 0 };
    std::atomic<bool> controlLearnInProgress{ false };
    std::atomic<bool> trackResetRequested{ false };

    bool trackAudioContextInitialised = false;
    bool trackAudioContextMasterMode = false;
    bool trackAudioContextLearnedValid = false;
    uint64_t trackAudioContextLearnedRevision = 0u;
    bool trackAudioContextLearnInProgress = false;
    int trackAudioContextProfileIndex = -1;
    float trackAudioContextMatchAmountPct = -1.0f;
    uint64_t trackAudioTargetEpoch = 0u;
    std::array<float, numBands> trackAudioContextLearnedStereo{};
    std::array<float, numBands> trackAudioContextReferenceStereo{};

    bool controlStateInitialised = false;
    bool jointSolverInitialised = false;
    uint64_t jointSolverEpoch = 0, jointSolverRevision = 0;
    uint64_t weightedNodesEpoch = 0u;
    float jointSolverStepDb = 2.0f;
    int jointSolverBandCursor = 0;
    size_t weightedNodeCount = 0;
    bool jointSolverWeighted = false;
    bool jointSolverSweepImproved = false;
    std::array<WeightedNode, AudioAnalyzer::spectralGroups> weightedNodes{};
    std::array<float, AudioAnalyzer::spectralGroups> jointSolverNodeDb{};
    std::array<float, numBands> jointSolverRawResponse{};
    std::array<float, numBands> jointSolverResponse{};
    std::array<float, numBands> jointSolverGains{};
#if defined(BALANCER_ENABLE_TRACK_CUT_TEST_HOOK)
    bool testRelaxHighBandCut = false;
    int testStereoVariant = 2;
#endif
    uint64_t controlStateEpoch = 0u;
    uint64_t controlStateRevision = 0u;
    float controlStateMatchScale = -1.0f;
    std::array<TrackBandStatus, numBands> trackStatus{};
    // Lock state is explicit: 0 dB is a valid locked response.
    std::array<bool, numBands> trackLocked{};
    std::array<float, numBands> trackLockedResponse{};
    std::array<float, numBands> trackPermanentCap{};
    std::array<bool, numBands> trackLockEngaged{};
    // What a blocked band was waiting on; it is retried only when this changes.
    std::array<int, numBands> trackBlockedBy{};
    std::array<float, numBands> trackBlockerResponseAtBlock{};
    std::array<float, numBands> trackBlockerTargetAtBlock{};
    std::array<float, numBands> trackErrorAtBlock{};

#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    // Track diagnostic snapshot (seqlock; single writer, see publishTrackDiagnosticsSnapshot).
    std::atomic<uint64_t> trackDiagnosticSequence{ 0u };
    std::atomic<uint64_t> trackDiagnosticUpdate{ 0u };
    std::atomic<uint64_t> trackDiagnosticEpoch{ 0u };
    std::atomic<uint64_t> trackDiagnosticRevision{ 0u };
    std::atomic<float> trackDiagnosticMatchAmountPct{ 0.0f };
    bool trackDiagnosticPublished = false;
    uint64_t trackDiagnosticEpochPublished = 0u;
    std::chrono::steady_clock::time_point lastTrackDiagnosticPublish{};
    std::array<std::atomic<uint32_t>, static_cast<size_t>(numBands * diagWordsPerBand)> trackDiagnosticWords{};
    std::atomic<bool> trackDiagnosticsClearRequested{ false };
    // Control-thread-only state for the drift diagnostic.
    bool trackDriftReferenceValid = false;
    std::array<bool, numBands> trackDriftEngaged{};
    std::array<float, numBands> trackDriftLower{};
    std::array<float, numBands> trackDriftUpper{};
    std::array<float, numBands> trackDriftMaxExcessDb{};
    std::array<uint32_t, numBands> trackDriftEvents{};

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
#endif

    std::array<float, numBands> targetStereoGainDb{};
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    std::unique_ptr<TonalMeasurement> tonalMeasurement = std::make_unique<TonalMeasurement>();
#endif
    std::array<float, numBands> smoothedStereoGainDb{};
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    std::array<std::atomic<float>, numBands> diagnosticSourceStereoDb{};
    std::array<std::atomic<float>, numBands> diagnosticReferenceStereoDb{};
    std::array<std::atomic<float>, numBands> diagnosticDifferenceStereoDb{};
    std::array<std::atomic<float>, numBands> diagnosticRequestedStereoGainDb{};
    std::array<std::atomic<float>, numBands> diagnosticAppliedStereoResponseDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticMidInputDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticMidOutputDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticSideInputDb{};
    std::array<std::atomic<float>, numDiagnosticBands> diagnosticSideOutputDb{};
    std::array<float, numDiagnosticBands> smoothedMidInputPower{};
    std::array<float, numDiagnosticBands> smoothedMidOutputPower{};
    std::array<float, numDiagnosticBands> smoothedSideInputPower{};
    std::array<float, numDiagnosticBands> smoothedSideOutputPower{};
    bool diagnosticPowerInitialized = false;
#endif
    float targetSideLowGainDb = 0.0f;
    float targetSideHighGainDb = 0.0f;
    float smoothedSideLowGainDb = 0.0f;
    float smoothedSideHighGainDb = 0.0f;

    std::array<Biquad, numBands> leftMatchFilters;
    std::array<Biquad, numBands> rightMatchFilters;
    Biquad sideLowShelf;
    Biquad sideHighShelf;
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
    Biquad lowBandInputMonitor;
    Biquad lowBandOutputMonitor;
    Biquad highBandInputMonitor;
    Biquad highBandOutputMonitor;
    std::array<Biquad, numDiagnosticBands> midBandInputMonitors;
    std::array<Biquad, numDiagnosticBands> midBandOutputMonitors;
    std::array<Biquad, numDiagnosticBands> sideBandInputMonitors;
    std::array<Biquad, numDiagnosticBands> sideBandOutputMonitors;
#endif
    Biquad tiltLowMid;
    Biquad tiltHighMid;
    Biquad tiltLowSide;
    Biquad tiltHighSide;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedTiltDb;
};
