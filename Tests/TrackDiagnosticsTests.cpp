// Regression tests for the Track Match diagnostic snapshot.
// Build with -DBALANCER_BUILD_TESTS=ON and run BalancerTests (or ctest).

#include <JuceHeader.h>
#include "MatchProcessor.h"
#include "ProfileAnalyzer.h"
#include "BalancerEngine.h"
#include "LearnedProfileState.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <type_traits>
#if JUCE_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using Bands = std::array<float, MatchProcessor::numBands>;
using Snapshot = MatchProcessor::TrackDiagnosticsSnapshot;
constexpr int numBands = MatchProcessor::numBands;
constexpr int compactGroups = 32;

int runTonalMeasurementTests();
int runProfileSelectionTests();

struct MatchProcessorTestAccess
{
    struct CompactNode
    {
        int band = 0;
        double weight = 0.0;
        MatchProcessor::ProbeTrigonometry probe{};
    };

    static bool controlStep(MatchProcessor& mp) { return mp.computeTrackControlStep(); }
    static bool stereoControlStep(MatchProcessor& mp) { return mp.computeStereoControlStep(); }
    static void stereoVariant(MatchProcessor& mp, int variant) { mp.testStereoVariant = variant; }
    static bool stereoShapeActive(const MatchProcessor& mp, int shape) { return mp.stereoShapeActive(shape); }
    static Bands stereoWeights(const AudioAnalyzer::SpectralProfile& learned)
    {
        return MatchProcessor::stereoReliabilityWeights(learned.stereoDb, learned.widthDb,
            learned.sideEnergyDb, learned.hasSideEnergy);
    }
    static bool stereoSolverFinished(const MatchProcessor& mp) { return mp.stereoSolverStep < 0.015625f; }
    static auto allStereoGains(const MatchProcessor& mp) { return mp.stereoTargetGains; }
    static auto smoothedStereoGains(const MatchProcessor& mp) { return mp.stereoSmoothedGains; }
    static float sideBroadbandGain(const MatchProcessor& mp) { return mp.stereoBroadbandGain.getCurrentValue(); }
    static uint64_t stereoPublication(const MatchProcessor& mp) { return mp.stereoTargetSequence.load(std::memory_order_acquire); }
    static bool stereoSettled(const MatchProcessor& mp) { return mp.stereoPublishedSettled.load(std::memory_order_acquire); }
    static Bands stereoContextWidth(const MatchProcessor& mp)
    {
        Bands result{};
        for (size_t band = 0; band < result.size(); ++band)
            result[band] = mp.stereoLearnedWidth[band].load(std::memory_order_relaxed);
        return result;
    }
    static Bands tonalContextSource(const MatchProcessor& mp)
    {
        Bands result{};
        for (size_t band = 0; band < result.size(); ++band)
            result[band] = mp.diagnosticSourceStereoDb[band].load(std::memory_order_relaxed);
        return result;
    }
    static void refreshTrackSnapshot(MatchProcessor& mp, bool legacy)
    {
        mp.lastTrackDiagnosticPublish = {};
        if (legacy) mp.computeLegacyTrackControlStep();
        else mp.computeTrackControlStep();
    }
    static bool legacyControlStep(MatchProcessor& mp) { return mp.computeLegacyTrackControlStep(); }
    static bool jointSolverFinished(const MatchProcessor& mp) { return mp.jointSolverStepDb < 0.015625f; }
    static bool usesWeightedModel(const MatchProcessor& mp) { return mp.jointSolverWeighted; }
    static size_t weightedNodeCount(const MatchProcessor& mp) { return mp.weightedNodeCount; }
    static Bands jointSolverGains(const MatchProcessor& mp) { return mp.jointSolverGains; }
    static std::array<float, 4> stereoGains(const MatchProcessor& mp)
    {
        return { mp.targetSideLowGainDb, mp.targetSideHighGainDb,
                 mp.smoothedSideLowGainDb, mp.smoothedSideHighGainDb };
    }
    static float stereoResponse(const MatchProcessor& mp, float frequency)
    {
        const float omega = static_cast<float>(2.0 * juce::MathConstants<double>::pi * frequency / mp.sampleRate);
        float response = mp.sideLowShelf.getMagnitudeDb(omega) + mp.sideHighShelf.getMagnitudeDb(omega)
            + juce::Decibels::gainToDecibels(mp.stereoBroadbandGain.getCurrentValue());
        for (const auto& filter : mp.stereoPeakFilters) response += filter.getMagnitudeDb(omega);
        return response;
    }
    static std::array<Bands, 2> stereoBasis(const MatchProcessor& mp)
    {
        MatchProcessor::Biquad low, high;
        const auto omega = [&](double frequency) { return juce::MathConstants<double>::twoPi
            * juce::jlimit(10.0, mp.sampleRate * 0.45, frequency) / mp.sampleRate; };
        low.setLowShelf(static_cast<float>(std::cos(omega(280.0))), static_cast<float>(std::sin(omega(280.0))), 0.707f, 1.0f);
        high.setHighShelf(static_cast<float>(std::cos(omega(5200.0))), static_cast<float>(std::sin(omega(5200.0))), 0.707f, 1.0f);
        std::array<Bands, 2> basis{};
        for (size_t b = 0; b < basis[0].size(); ++b)
        {
            basis[0][b] = low.getMagnitudeDb(static_cast<float>(omega(mp.centerFreqs[b])));
            basis[1][b] = high.getMagnitudeDb(static_cast<float>(omega(mp.centerFreqs[b])));
        }
        return basis;
    }
    struct LegacyStereo
    {
        MatchProcessor::Biquad low, high;
        double rate = 48000.0;
        std::array<float, 4> gains{};
        void prepare(const MatchProcessor& mp, const AudioAnalyzer::SpectralProfile& learned,
                     const ProfileManager::ReferenceProfile& reference, float amount)
        {
            rate = mp.sampleRate;
            const auto basis = stereoBasis(mp);
            double ll = 0, lh = 0, hh = 0, lt = 0, ht = 0;
            for (size_t b = 0; b < learned.widthDb.size(); ++b)
            {
                const float delta = juce::jlimit(-24.0f, 18.0f,
                    juce::jlimit(-60.0f, 18.0f, reference.targetWidthDb[b])
                    - juce::jlimit(-120.0f, 18.0f, learned.widthDb[b]));
                if (learned.widthDb[b] <= -75.0f && delta >= 0.0f) continue;
                const double l = basis[0][b], h = basis[1][b];
                ll += l * l; lh += l * h; hh += h * h; lt += l * delta; ht += h * delta;
            }
            const double determinant = ll * hh - lh * lh;
            const float scale = std::sqrt(amount * 0.01f);
            if (learned.isValid && determinant > 1.0e-9)
            {
                gains[0] = static_cast<float>(juce::jlimit(-18.0, 12.0, (lt * hh - ht * lh) / determinant)) * scale;
                gains[1] = static_cast<float>(juce::jlimit(-12.0, 12.0, (ht * ll - lt * lh) / determinant)) * scale;
            }
            gains[2] = gains[0]; gains[3] = gains[1];
            const auto omega = [&](double frequency) { return juce::MathConstants<double>::twoPi
                * juce::jlimit(10.0, rate * 0.45, frequency) / rate; };
            low.setLowShelf(static_cast<float>(std::cos(omega(280.0))), static_cast<float>(std::sin(omega(280.0))), 0.707f, gains[0]);
            high.setHighShelf(static_cast<float>(std::cos(omega(5200.0))), static_cast<float>(std::sin(omega(5200.0))), 0.707f, gains[1]);
        }
        void process(juce::AudioBuffer<float>& block)
        {
            for (int sample = 0; sample < block.getNumSamples(); ++sample)
            {
                const float l = block.getSample(0, sample), r = block.getSample(1, sample);
                const float m = (l + r) * 0.5f;
                const float s = high.processSample(low.processSample((l - r) * 0.5f));
                block.setSample(0, sample, m + s); block.setSample(1, sample, m - s);
            }
        }
        float response(float frequency) const
        {
            const float omega = static_cast<float>(2.0 * juce::MathConstants<double>::pi * frequency / rate);
            return low.getMagnitudeDb(omega) + high.getMagnitudeDb(omega);
        }
    };
    static void stopControlThread(MatchProcessor& mp) { mp.stopControlThreadForRelease(); }
    static void stopControlOnly(MatchProcessor& mp) { mp.stopControlThread(); }
    static juce::Thread::ThreadID controlThreadId(const MatchProcessor& mp) { return mp.getThreadId(); }

    static void publishBenchmarkTarget(MatchProcessor& mp, const Bands& gains)
    {
        mp.publishTargetSnapshot(gains, mp.trackEpoch.load(std::memory_order_relaxed),
                                 mp.trackContextRevision.load(std::memory_order_relaxed));
    }

    static void enableRelaxedHighBandCut(MatchProcessor& mp) { mp.testRelaxHighBandCut = true; }
    static float minimumGain(const MatchProcessor& mp, int band)
    {
        return mp.trackMinimumGainDb(static_cast<size_t>(band));
    }

    static void releaseLocksForExperiment(MatchProcessor& mp)
    {
        mp.trackLocked.fill(false);
        mp.trackLockEngaged.fill(false);
        mp.trackBlockedBy.fill(-1);
        mp.trackStatus.fill(MatchProcessor::TrackBandStatus::Active);
    }

    static void readAppliedGains(MatchProcessor& mp, Bands& gains) { mp.readAppliedTrackGains(gains); }
    static float masterResponse(const MatchProcessor& mp, double frequency)
    {
        const float omega = static_cast<float>(juce::MathConstants<double>::twoPi * frequency / mp.sampleRate);
        float response = 0.0f;
        for (const auto& filter : mp.leftMatchFilters) response += filter.getMagnitudeDb(omega);
        return response;
    }
    static juce::AudioBuffer<float> renderMasterPeaks(const MatchProcessor& mp,
                                                      const juce::AudioBuffer<float>& input,
                                                      const Bands& gains)
    {
        std::array<MatchProcessor::Biquad, numBands> left{}, right{};
        for (size_t band = 0; band < gains.size(); ++band)
        {
            left[band].setPeak(mp.bandCosOmega[band], mp.bandSinOmega[band], 3.6f, gains[band]);
            right[band].copyCoefficientsFrom(left[band]);
        }
        juce::AudioBuffer<float> output(2, input.getNumSamples());
        for (int sample = 0; sample < input.getNumSamples(); ++sample)
        {
            float l = input.getSample(0, sample), r = input.getSample(1, sample);
            for (size_t band = 0; band < gains.size(); ++band)
            {
                l = left[band].processSample(l);
                r = right[band].processSample(r);
            }
            output.setSample(0, sample, l);
            output.setSample(1, sample, r);
        }
        return output;
    }

    // Simulates the applied EQ changing between two control updates.
    static void writeAppliedGains(MatchProcessor& mp, const Bands& gains)
    {
        const auto sequence = MatchProcessor::beginSeqWrite(mp.appliedGainSequence);
        for (size_t band = 0; band < static_cast<size_t>(numBands); ++band)
            mp.appliedTrackGainDb[band].store(gains[band], std::memory_order_relaxed);
        MatchProcessor::endSeqWrite(mp.appliedGainSequence, sequence);
    }

    static bool applyCandidate(MatchProcessor& mp, int band, float step, const Bands& lower, const Bands& upper,
                               const std::array<bool, numBands>& engaged, Bands& gains, Bands& raw, Bands& normalised,
                               int& blocker, int& limiter, bool limitToTarget = false, float targetResponse = 0.0f)
    {
        return mp.applyTrackCandidate(band, step, limitToTarget, targetResponse, lower, upper, engaged, gains, raw, normalised,
                                      blocker, &limiter);
    }

    static void response(MatchProcessor& mp, const Bands& gains, Bands& raw, Bands& normalised)
    {
        mp.calculateResponse(gains, raw, normalised);
    }

    static float tolerance(float difference) { return MatchProcessor::applyMatchTolerance(difference); }
    static float lockedTarget(float target, float cap) { return MatchProcessor::lockedActiveTarget(target, cap); }
    static float bandFrequency(const MatchProcessor& mp, int band)
    {
        return mp.centerFreqs[static_cast<size_t>(band)];
    }

    static float requestedStep(MatchProcessor& mp, int band, float gain, float error)
    {
        const auto index = static_cast<size_t>(band);
        MatchProcessor::Biquad currentFilter, unitFilter;
        currentFilter.setPeak(mp.bandCosOmega[index], mp.bandSinOmega[index], 3.6f, gain);
        unitFilter.setPeak(mp.bandCosOmega[index], mp.bandSinOmega[index], 3.6f, gain + 1.0f);
        const float omega = static_cast<float>(2.0 * juce::MathConstants<double>::pi
            * static_cast<double>(mp.centerFreqs[index]) / mp.sampleRate);
        const float slope = juce::jmax(0.1f, unitFilter.getMagnitudeDb(omega)
            - currentFilter.getMagnitudeDb(omega));
        return juce::jlimit(-0.75f, 0.75f, (error / slope) * 1.25f);
    }

    static void setUpBlock(MatchProcessor& mp, int blocker, int candidate, float direction, bool candidateLocked,
                           float candidateCap)
    {
        mp.trackStatus.fill(MatchProcessor::TrackBandStatus::HeldAtAmount);
        mp.trackLocked.fill(false);
        mp.trackLockEngaged.fill(false);
        mp.trackBlockedBy.fill(-1);
        mp.lockTrackBand(static_cast<size_t>(blocker), -direction * 0.75f);
        if (candidateLocked)
        {
            mp.lockTrackBand(static_cast<size_t>(candidate), direction * candidateCap);
            mp.trackLockEngaged[static_cast<size_t>(candidate)] = false;
        }
        else
            mp.trackStatus[static_cast<size_t>(candidate)] = MatchProcessor::TrackBandStatus::Active;
    }

    static float targetGain(const MatchProcessor& mp, int band)
    {
        return mp.targetGainDb[static_cast<size_t>(band)].load(std::memory_order_relaxed);
    }

    static float rawResponseAt(const MatchProcessor& mp, const Bands& gains, float frequency)
    {
        const float omega = static_cast<float>(2.0 * juce::MathConstants<double>::pi * frequency / mp.sampleRate);
        float result = 0.0f;
        for (size_t i = 0; i < gains.size(); ++i)
        {
            MatchProcessor::Biquad filter;
            filter.setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, gains[i]);
            result += filter.getMagnitudeDb(omega);
        }
        return result;
    }

    static bool compareBinWeightedResponses(MatchProcessor& mp, const Bands& gains,
                                            const std::vector<double>& firstPower,
                                            const std::vector<double>& wholePower,
                                            const std::vector<int>& bands,
                                            const Bands& measuredTransfer)
    {
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        std::vector<MatchProcessor::ProbeTrigonometry> probes(firstPower.size());
        std::vector<float> transferPower(firstPower.size(), 1.0f);
        for (size_t bin = 1; bin < probes.size(); ++bin)
        {
            const double omega = 2.0 * juce::MathConstants<double>::pi * bin / AudioAnalyzer::fftSize;
            probes[bin] = { static_cast<float>(std::cos(omega)), static_cast<float>(std::sin(omega)),
                            static_cast<float>(std::cos(2.0 * omega)), static_cast<float>(std::sin(2.0 * omega)) };
        }
        std::array<MatchProcessor::Biquad, numBands> filters{};
        for (size_t i = 0; i < gains.size(); ++i)
            filters[i].setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, gains[i]);
        const auto probesReady = Clock::now();
        for (size_t bin = 1; bin < probes.size(); ++bin)
        {
            float db = 0.0f;
            for (const auto& filter : filters)
                db += filter.getMagnitudeDb(probes[bin]);
            transferPower[bin] = std::pow(10.0f, db / 10.0f);
        }
        const auto responseReady = Clock::now();
        std::array<Bands, 3> curves{};
        for (int kind = 0; kind < 3; ++kind)
        {
            std::array<double, numBands> weighted{}, total{};
            for (size_t bin = 1; bin < probes.size(); ++bin)
            {
                const double weight = kind == 0 ? 1.0 : kind == 1 ? firstPower[bin] : wholePower[bin];
                const auto band = static_cast<size_t>(bands[bin]);
                weighted[band] += weight * transferPower[bin];
                total[band] += weight;
            }
            float mean = 0.0f;
            for (size_t band = 0; band < curves[kind].size(); ++band)
            {
                curves[kind][band] = static_cast<float>(10.0 * std::log10(
                    std::max(1.0e-20, weighted[band] / std::max(1.0e-20, total[band]))));
                mean += curves[kind][band];
            }
            mean /= numBands;
            for (auto& value : curves[kind]) value -= mean;
        }
        const auto integrationReady = Clock::now();
        Bands raw{}, center{};
        mp.calculateResponse(gains, raw, center);
        std::array<double, 4> highSq{};
        for (int band = 22; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            const std::array<float, 4> estimates{center[i], curves[0][i], curves[1][i], curves[2][i]};
            for (size_t k = 0; k < estimates.size(); ++k)
                highSq[k] += std::pow(estimates[k] - measuredTransfer[i], 2.0f);
            std::printf("BINMODEL %.0f actual=%+.3f center=%+.3f uniform=%+.3f learn=%+.3f oracle=%+.3f\n",
                        mp.centerFreqs[i], measuredTransfer[i], estimates[0], estimates[1], estimates[2], estimates[3]);
        }
        std::printf("BINMODEL high RMS center=%.4f uniform=%.4f learn=%.4f oracle=%.4f\n",
                    std::sqrt(highSq[0] / 10), std::sqrt(highSq[1] / 10),
                    std::sqrt(highSq[2] / 10), std::sqrt(highSq[3] / 10));

        volatile double sink = 0.0;
        const auto benchStart = Clock::now();
        for (int candidate = 0; candidate < 64; ++candidate)
        {
            const auto i = static_cast<size_t>(candidate / 2);
            MatchProcessor::Biquad filter;
            filter.setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f,
                           gains[i] + (candidate % 2 == 0 ? -0.5f : 0.5f));
            double sum = 0.0;
            for (size_t bin = 1; bin < probes.size(); ++bin)
                sum += filter.getMagnitudeDb(probes[bin]) * wholePower[bin];
            sink = sink + sum;
        }
        const auto benchEnd = Clock::now();
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::printf("BINMODEL ms prepare-probes=%.3f all-filter-response=%.3f 3-integrations=%.3f "
                    "64-single-filter-evaluations-only=%.3f sink=%.4g\n",
                    ms(started, probesReady), ms(probesReady, responseReady), ms(responseReady, integrationReady),
                    ms(benchStart, benchEnd), static_cast<double>(sink));
        return highSq[2] / 10.0 < 0.01 && highSq[2] < highSq[0];
    }

    static std::vector<CompactNode> makeCompactNodes(const std::vector<double>& power,
                                                     const std::vector<int>& mapping, int groups)
    {
        struct Group { double power = 0.0, weightedBin = 0.0; };
        std::array<int, numBands> first{}, last{};
        first.fill(static_cast<int>(power.size()));
        for (size_t bin = 1; bin < power.size(); ++bin)
        {
            const auto band = static_cast<size_t>(mapping[bin]);
            first[band] = std::min(first[band], static_cast<int>(bin));
            last[band] = static_cast<int>(bin);
        }
        std::vector<Group> grouped(static_cast<size_t>(numBands * groups));
        for (size_t bin = 1; bin < power.size(); ++bin)
        {
            const int band = mapping[bin];
            const int slot = std::min(groups - 1, (static_cast<int>(bin) - first[static_cast<size_t>(band)])
                * groups / (last[static_cast<size_t>(band)] - first[static_cast<size_t>(band)] + 1));
            auto& g = grouped[static_cast<size_t>(band * groups + slot)];
            g.power += power[bin];
            g.weightedBin += power[bin] * static_cast<double>(bin);
        }
        std::vector<CompactNode> nodes;
        nodes.reserve(grouped.size());
        for (int band = 0; band < numBands; ++band)
        {
            double total = 0.0;
            for (int slot = 0; slot < groups; ++slot)
                total += grouped[static_cast<size_t>(band * groups + slot)].power;
            if (total <= 0.0) return {};
            for (int slot = 0; slot < groups; ++slot)
            {
                const auto& group = grouped[static_cast<size_t>(band * groups + slot)];
                if (group.power <= 0.0) continue;
                const double omega = 2.0 * juce::MathConstants<double>::pi
                    * (group.weightedBin / group.power) / AudioAnalyzer::fftSize;
                nodes.push_back({ band, group.power / total,
                    { static_cast<float>(std::cos(omega)), static_cast<float>(std::sin(omega)),
                      static_cast<float>(std::cos(2.0 * omega)), static_cast<float>(std::sin(2.0 * omega)) } });
            }
        }
        return nodes;
    }

    static Bands compactResponse(const MatchProcessor& mp, const Bands& gains,
                                 const std::vector<CompactNode>& nodes)
    {
        std::array<MatchProcessor::Biquad, numBands> filters{};
        for (size_t i = 0; i < gains.size(); ++i)
            filters[i].setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, gains[i]);
        std::array<double, numBands> energy{};
        for (const auto& node : nodes)
        {
            float db = 0.0f;
            for (const auto& filter : filters) db += filter.getMagnitudeDb(node.probe);
            energy[static_cast<size_t>(node.band)] += node.weight * std::pow(10.0, db / 10.0);
        }
        Bands response{};
        float mean = 0.0f;
        for (size_t i = 0; i < response.size(); ++i)
        {
            response[i] = static_cast<float>(10.0 * std::log10(std::max(energy[i], 1.0e-20)));
            mean += response[i];
        }
        mean /= numBands;
        for (auto& value : response) value -= mean;
        return response;
    }

    static Bands exactBinResponse(const MatchProcessor& mp, const Bands& gains,
                                  const std::vector<double>& weights, const std::vector<int>& mapping)
    {
        std::array<MatchProcessor::Biquad, numBands> filters{};
        for (size_t i = 0; i < gains.size(); ++i)
            filters[i].setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, gains[i]);
        std::array<double, numBands> energy{}, total{};
        for (size_t bin = 1; bin < weights.size(); ++bin)
        {
            const double omega = 2.0 * juce::MathConstants<double>::pi * bin / AudioAnalyzer::fftSize;
            const MatchProcessor::ProbeTrigonometry probe{
                static_cast<float>(std::cos(omega)), static_cast<float>(std::sin(omega)),
                static_cast<float>(std::cos(2.0 * omega)), static_cast<float>(std::sin(2.0 * omega)) };
            float db = 0.0f;
            for (const auto& filter : filters) db += filter.getMagnitudeDb(probe);
            const auto band = static_cast<size_t>(mapping[bin]);
            energy[band] += weights[bin] * std::pow(10.0, db / 10.0);
            total[band] += weights[bin];
        }
        Bands response{};
        float mean = 0.0f;
        for (size_t i = 0; i < response.size(); ++i)
        {
            response[i] = static_cast<float>(10.0 * std::log10(
                std::max(energy[i] / std::max(total[i], 1.0e-20), 1.0e-20)));
            mean += response[i];
        }
        mean /= numBands;
        for (auto& value : response) value -= mean;
        return response;
    }

    static Bands solveCompact(const MatchProcessor& mp, const Bands& target, const Bands& learned,
                              const std::vector<CompactNode>& nodes, double& p99Ms, int& sweeps)
    {
        Bands gains{};
        std::vector<float> raw(nodes.size(), 0.0f), chosenRaw(raw.size()), candidateRaw(raw.size());
        const auto responseFor = [&](const std::vector<float>& values)
        {
            std::array<double, numBands> energy{};
            for (size_t n = 0; n < nodes.size(); ++n)
                energy[static_cast<size_t>(nodes[n].band)] += nodes[n].weight * std::pow(10.0, values[n] / 10.0);
            Bands response{};
            float mean = 0.0f;
            for (size_t i = 0; i < response.size(); ++i)
            {
                response[i] = static_cast<float>(10.0 * std::log10(std::max(energy[i], 1.0e-20)));
                mean += response[i];
            }
            mean /= numBands;
            for (auto& value : response) value -= mean;
            return response;
        };
        const auto cost = [&](const Bands& r)
        {
            double value = 0.0;
            for (size_t i = 0; i < gains.size(); ++i)
            {
                const double e = r[i] - target[i];
                value += e * e;
                if (i > 0) { const double d = gains[i] - gains[i - 1]; value += 0.3 * d * d; }
            }
            return value;
        };
        double bestCost = cost(responseFor(raw));
        float step = 2.0f;
        std::vector<double> times;
        for (sweeps = 0; step >= 0.015625f && sweeps < 1000; ++sweeps)
        {
            const auto begin = std::chrono::steady_clock::now();
            bool improved = false;
            for (size_t i = 0; i < gains.size(); ++i)
            {
                const float original = gains[i];
                MatchProcessor::Biquad oldFilter;
                oldFilter.setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, original);
                float chosen = original;
                for (float direction : { -1.0f, 1.0f })
                {
                    const float candidate = juce::jlimit(-15.0f, learned[i] > -60.0f ? 15.0f : 0.0f,
                                                        original + direction * step);
                    if (candidate == original) continue;
                    MatchProcessor::Biquad next;
                    next.setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, candidate);
                    for (size_t n = 0; n < nodes.size(); ++n)
                        candidateRaw[n] = raw[n] + next.getMagnitudeDb(nodes[n].probe)
                            - oldFilter.getMagnitudeDb(nodes[n].probe);
                    gains[i] = candidate;
                    const double candidateCost = cost(responseFor(candidateRaw));
                    if (candidateCost + 1.0e-7 < bestCost)
                    {
                        bestCost = candidateCost;
                        chosen = candidate;
                        chosenRaw = candidateRaw;
                    }
                }
                gains[i] = chosen;
                if (chosen != original) { improved = true; raw.swap(chosenRaw); }
            }
            times.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count());
            if (!improved) step *= 0.5f;
        }
        std::sort(times.begin(), times.end());
        p99Ms = times.empty() ? 0.0 : times[static_cast<size_t>(0.99 * (times.size() - 1))];
        return gains;
    }

    // Test-only reproduction of the joint objective, with a different
    // adjacent-gain penalty above the selected boundary.
    static Bands solveWithHighPenalty(MatchProcessor& mp, const Bands& target,
                                      const Bands& learned, float highPenalty)
    {
        Bands gains{}, raw{}, response{};
        mp.calculateResponse(gains, raw, response);
        const auto cost = [&](const Bands& r, const Bands& g)
        {
            double result = 0.0;
            for (size_t i = 0; i < g.size(); ++i)
            {
                const double error = r[i] - target[i];
                result += error * error;
                if (i > 0)
                {
                    const double delta = g[i] - g[i - 1];
                    result += (i >= 22 ? highPenalty : 0.3f) * delta * delta;
                }
            }
            return result;
        };
        double bestCost = cost(response, gains);
        float step = 2.0f;
        int sweeps = 0;
        for (; step >= 0.015625f && sweeps < 2000; ++sweeps)
        {
            bool improved = false;
            for (size_t i = 0; i < gains.size(); ++i)
            {
                const float original = gains[i];
                MatchProcessor::Biquad oldFilter;
                oldFilter.setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, original);
                float chosen = original;
                Bands chosenRaw = raw, chosenResponse = response;
                for (float direction : { -1.0f, 1.0f })
                {
                    const float candidate = juce::jlimit(-15.0f, learned[i] > -60.0f ? 15.0f : 0.0f,
                                                        original + direction * step);
                    if (candidate == original)
                        continue;
                    MatchProcessor::Biquad filter;
                    filter.setPeak(mp.bandCosOmega[i], mp.bandSinOmega[i], 3.6f, candidate);
                    Bands candidateRaw{}, candidateResponse{};
                    float mean = 0.0f;
                    for (size_t probe = 0; probe < candidateRaw.size(); ++probe)
                    {
                        candidateRaw[probe] = raw[probe] + filter.getMagnitudeDb(mp.responseProbe[probe])
                            - oldFilter.getMagnitudeDb(mp.responseProbe[probe]);
                        mean += candidateRaw[probe];
                    }
                    mean /= static_cast<float>(numBands);
                    for (size_t probe = 0; probe < candidateRaw.size(); ++probe)
                        candidateResponse[probe] = candidateRaw[probe] - mean;
                    gains[i] = candidate;
                    const double candidateCost = cost(candidateResponse, gains);
                    if (candidateCost + 1.0e-7 < bestCost)
                    {
                        bestCost = candidateCost;
                        chosen = candidate;
                        chosenRaw = candidateRaw;
                        chosenResponse = candidateResponse;
                    }
                }
                gains[i] = chosen;
                if (chosen != original)
                {
                    improved = true;
                    raw = chosenRaw;
                    response = chosenResponse;
                }
            }
            if (!improved)
                step *= 0.5f;
        }
        std::printf("  model high penalty=%.2f sweeps=%d final step=%.6f\n", highPenalty, sweeps, step);
        return gains;
    }
};

struct AudioAnalyzerTestAccess
{
    static void setApplying(AudioAnalyzer& analyzer)
    {
        analyzer.state.store(static_cast<int>(AudioAnalyzer::State::Applying), std::memory_order_release);
    }

    static void pauseWorker(AudioAnalyzer& analyzer, bool pause)
    {
        analyzer.analysisWorkerPaused.store(pause, std::memory_order_release);
    }

    static juce::Thread::ThreadID workerThreadId(const AudioAnalyzer& analyzer)
    {
        return analyzer.worker.getThreadId();
    }
    static uint32_t queueSize(const AudioAnalyzer& analyzer)
    {
        return analyzer.audioQueueWritePublished.load(std::memory_order_acquire)
            - analyzer.audioQueueReadIndex.load(std::memory_order_acquire);
    }
    static void resetForRate(AudioAnalyzer& analyzer, double rate, uint32_t epoch)
    {
        analyzer.configuredSampleRate.store(rate, std::memory_order_relaxed);
        analyzer.resetWorkerState(epoch);
    }
    static uint64_t mappingFingerprint(const AudioAnalyzer& analyzer)
    {
        uint64_t hash = 1469598103934665603ull;
        for (size_t i = 0; i < analyzer.binToBand.size(); ++i)
        {
            hash = (hash ^ static_cast<uint64_t>(analyzer.binToBand[i])) * 1099511628211ull;
            hash = (hash ^ static_cast<uint64_t>(analyzer.binToGroup[i])) * 1099511628211ull;
        }
        return hash;
    }
};

#if JUCE_WINDOWS
double threadCpuSeconds(HANDLE handle)
{
    FILETIME created{}, exited{}, kernel{}, user{};
    if (handle == nullptr || !GetThreadTimes(handle, &created, &exited, &kernel, &user))
        return -1.0;
    ULARGE_INTEGER kernelTicks{}, userTicks{};
    kernelTicks.LowPart = kernel.dwLowDateTime;
    kernelTicks.HighPart = kernel.dwHighDateTime;
    userTicks.LowPart = user.dwLowDateTime;
    userTicks.HighPart = user.dwHighDateTime;
    return static_cast<double>(kernelTicks.QuadPart + userTicks.QuadPart) * 1.0e-7;
}
#endif

namespace
{
int failures = 0;

void check(bool ok, const char* description)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", description);
    if (!ok)
        ++failures;
}

// +6 dB lows and -6 dB highs relative to the learned source.
void makeProfiles(AudioAnalyzer::SpectralProfile& learned, ProfileManager::ReferenceProfile& reference)
{
    learned.isValid = true;
    for (size_t band = 0; band < static_cast<size_t>(numBands); ++band)
    {
        const float difference = band < 8 ? 6.0f : (band > 24 ? -6.0f : 0.0f);
        learned.stereoDb[band] = -20.0f;
        learned.widthDb[band] = -10.0f;
        reference.targetStereoDb[band] = -20.0f + difference;
        reference.targetWidthDb[band] = -10.0f;
    }
}

void weightedProfileStateRoundTripAndRestorePublication()
{
    std::printf("Weighted Learn profile state and audio-thread publication\n");
    AudioAnalyzer::SpectralProfile source;
    source.isValid = true;
    source.hasGroupWeights = true;
    source.hasSideEnergy = true;
    source.sideEnergyDb.fill(-72.0f);
    source.groupSampleRate = 48000.0f;
    for (int band = 0; band < numBands; ++band)
    {
        const auto bandIndex = static_cast<size_t>(band);
        source.stereoDb[bandIndex] = -24.0f + static_cast<float>(band) * 0.125f;
        source.widthDb[bandIndex] = -12.0f;
        for (int group = 0; group < AudioAnalyzer::spectralGroupsPerBand; ++group)
        {
            const auto index = static_cast<size_t>(band * AudioAnalyzer::spectralGroupsPerBand + group);
            source.groupBin[index] = static_cast<float>(band + group + 1);
            source.groupWeight[index] = group == 3 ? 1.0f : 0.0f;
        }
    }

    juce::XmlElement xml("LEARNED_PROFILE");
    LearnedProfileState::write(xml, source);
    auto parsedXml = juce::XmlDocument::parse(xml.toString());
    auto restored = parsedXml != nullptr ? LearnedProfileState::read(*parsedXml)
                                         : AudioAnalyzer::SpectralProfile{};
    std::printf("  profile round-trip: xml=%s valid=%d groups=%d sample-rate=%.1f stereo=%.3f bin=%.3f weight=%.3f\n",
                parsedXml != nullptr ? "ok" : "bad", restored.isValid, restored.hasGroupWeights,
                restored.groupSampleRate, restored.stereoDb[7],
                restored.groupBin[static_cast<size_t>(7 * AudioAnalyzer::spectralGroupsPerBand + 3)],
                restored.groupWeight[static_cast<size_t>(7 * AudioAnalyzer::spectralGroupsPerBand + 3)]);
    check(restored.isValid && restored.hasGroupWeights && restored.hasSideEnergy
          && restored.sideEnergyDb == source.sideEnergyDb
          && restored.stereoDb[7] == source.stereoDb[7]
          && restored.groupBin[static_cast<size_t>(7 * AudioAnalyzer::spectralGroupsPerBand + 3)]
             == source.groupBin[static_cast<size_t>(7 * AudioAnalyzer::spectralGroupsPerBand + 3)],
          "weighted profile serializes and restores tonal and Side-energy data");

    if (parsedXml != nullptr)
    {
        auto* groups = parsedXml->getChildByName("TRACK_GROUPS");
        groups->setAttribute("weight3", "nan");
        restored = LearnedProfileState::read(*parsedXml);
        check(restored.isValid && !restored.hasGroupWeights,
              "invalid group payload safely falls back to the valid tonal profile");
    }

    auto analyzer = std::make_unique<AudioAnalyzer>();
    analyzer->prepare(48000.0, 64, 2);
    analyzer->restoreLearnedProfile(source);
    const auto pending = analyzer->getLearnedProfileForState();
    check(pending.isValid && pending.hasGroupWeights && pending.hasSideEnergy
          && pending.sideEnergyDb == source.sideEnergyDb,
          "state snapshot can read a pending restore before an audio callback");
    juce::AudioBuffer<float> block(2, 64);
    analyzer->process(block);
    const auto& active = analyzer->getLearnedProfile();
    check(active.isValid && active.hasGroupWeights && active.stereoDb[7] == source.stereoDb[7]
          && active.hasSideEnergy && active.sideEnergyDb == source.sideEnergyDb,
          "audio thread applies the complete restored profile at a block boundary");

    analyzer->startLearn();
    analyzer->process(block);
    analyzer->stopLearn();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    for (int attempt = 0; attempt < 4; ++attempt)
        analyzer->process(block);
    check(analyzer->getLearnedProfile().isValid
          && analyzer->getLearnedProfile().stereoDb[7] == source.stereoDb[7]
          && analyzer->getLearnResult() == AudioAnalyzer::LearnResult::Idle,
          "stopping an incomplete Learn preserves the last valid profile");

    auto applying = std::make_unique<AudioAnalyzer>();
    applying->startLearn();
    AudioAnalyzerTestAccess::setApplying(*applying);
    check(!applying->stopLearn() && applying->isLearning(),
          "cancel reports failure once profile publication has started");

    auto incompatible = std::make_unique<MatchProcessor>();
    incompatible->prepare(44100.0, 64, 2);
    MatchProcessorTestAccess::stopControlThread(*incompatible);
    ProfileManager::ReferenceProfile reference;
    for (size_t band = 0; band < reference.targetStereoDb.size(); ++band)
        reference.targetStereoDb[band] = source.stereoDb[band] + (band < 16 ? 2.0f : -2.0f);
    juce::AudioBuffer<float> matchBlock(2, 64);
    incompatible->process(matchBlock, source, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
    MatchProcessorTestAccess::controlStep(*incompatible);
    check(!MatchProcessorTestAccess::usesWeightedModel(*incompatible),
          "incompatible Learn sample rate safely selects the center-frequency fallback");

    auto concurrentSource = source;
    concurrentSource.stereoDb.fill(1.0f);
    concurrentSource.sideEnergyDb.fill(1.0f);
    analyzer->restoreLearnedProfile(concurrentSource);
    analyzer->process(block);
    std::atomic<bool> stopAudio{ false };
    std::atomic<int> tornSnapshots{ 0 };
    std::thread audio([&]
    {
        juce::AudioBuffer<float> audioBlock(2, 64);
        while (!stopAudio.load(std::memory_order_acquire))
        {
            analyzer->process(audioBlock);
            const auto& profile = analyzer->getLearnedProfile();
            if (profile.isValid)
                for (const float value : profile.stereoDb)
                    if (value != profile.stereoDb[0] || !profile.hasSideEnergy
                        || profile.sideEnergyDb[0] != profile.stereoDb[0]
                        || profile.sideEnergyDb != profile.stereoDb)
                    {
                        tornSnapshots.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
        }
    });
    for (int iteration = 0; iteration < 200; ++iteration)
    {
        auto update = concurrentSource;
        const float marker = static_cast<float>(iteration);
        update.stereoDb.fill(marker);
        update.sideEnergyDb.fill(marker);
        analyzer->restoreLearnedProfile(update);
        const auto snapshot = analyzer->getLearnedProfileForState();
        if (snapshot.isValid)
            for (const float value : snapshot.stereoDb)
                if (value != snapshot.stereoDb[0] || !snapshot.hasSideEnergy
                    || snapshot.sideEnergyDb != snapshot.stereoDb)
                {
                    tornSnapshots.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
    }
    stopAudio.store(true, std::memory_order_release);
    audio.join();
    check(tornSnapshots.load(std::memory_order_relaxed) == 0,
          "concurrent profile restore, audio consumption and state snapshots remain coherent");
}

void learnWorkerPublishesWeightedProfile()
{
    std::printf("Learn worker capture and publication\n");
    constexpr double sampleRate = 48000.0;
    constexpr int blockSize = 512;
    constexpr int learnSamples = static_cast<int>(sampleRate * 5.0);
    auto analyzer = std::make_unique<AudioAnalyzer>();
    analyzer->prepare(sampleRate, blockSize, 2);
    analyzer->startLearn();
    juce::AudioBuffer<float> block(2, blockSize);
    uint32_t noiseState = 0x12345678u;
    const auto nextNoise = [&noiseState]()
    {
        noiseState = noiseState * 1664525u + 1013904223u;
        return static_cast<float>((noiseState >> 8) * (1.0 / 16777216.0) * 2.0 - 1.0);
    };

    const auto learnStarted = std::chrono::steady_clock::now();
    for (int offset = 0; offset < learnSamples && analyzer->isLearning(); offset += blockSize)
    {
        for (int sample = 0; sample < blockSize; ++sample)
        {
            block.setSample(0, sample, 0.1f * nextNoise());
            block.setSample(1, sample, 0.1f * nextNoise());
        }
        analyzer->process(block);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    const auto finishDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (analyzer->isLearning() && std::chrono::steady_clock::now() < finishDeadline)
    {
        analyzer->process(block);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto learned = analyzer->getLearnedProfile();
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - learnStarted).count();
    check(!analyzer->isLearning()
          && analyzer->getLearnResult() == AudioAnalyzer::LearnResult::Succeeded
          && learned.isValid && learned.hasGroupWeights
          && std::abs(learned.groupSampleRate - static_cast<float>(sampleRate)) < 0.1f,
          "worker completes five-second Learn and publishes valid weighted profile without audio-thread FFT");
    std::printf("  worker Learn elapsed=%.3fs result=%d valid=%d weighted=%d\n",
        elapsed, static_cast<int>(analyzer->getLearnResult()), learned.isValid, learned.hasGroupWeights);
}

void learnWorkerReportsQueueOverrun()
{
    std::printf("Learn worker queue-overrun handling\n");
    auto analyzer = std::make_unique<AudioAnalyzer>();
    analyzer->prepare(48000.0, 512, 2);
    AudioAnalyzer::SpectralProfile previous;
    previous.isValid = true;
    previous.hasGroupWeights = true;
    previous.groupSampleRate = 48000.0f;
    previous.stereoDb.fill(-3.0f);
    for (int band = 0; band < AudioAnalyzer::numBands; ++band)
        previous.groupWeight[static_cast<size_t>(band * AudioAnalyzer::spectralGroupsPerBand)] = 1.0f;
    analyzer->restoreLearnedProfile(previous);
    juce::AudioBuffer<float> block(2, 512);
    analyzer->process(block);
    AudioAnalyzerTestAccess::pauseWorker(*analyzer, true);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    analyzer->startLearn();
    for (int blocks = 0; blocks < 200 && analyzer->isLearning(); ++blocks)
    {
        block.clear();
        analyzer->process(block);
    }
    const auto retained = analyzer->getLearnedProfile();
    check(analyzer->getLearnResult() == AudioAnalyzer::LearnResult::FailedOverrun
          && retained.isValid && retained.stereoDb[0] == previous.stereoDb[0],
          "queue overrun is reported and preserves the previous learned profile");
    AudioAnalyzerTestAccess::pauseWorker(*analyzer, false);
}

void fullLearnCaptureAndFinish()
{
    std::printf("Full Learn capture and finish\n");
    for (double rate : { 44100.0, 48000.0 })
    {
        constexpr int blockSize = 512;
        auto analyzer = std::make_unique<AudioAnalyzer>();
        analyzer->prepare(rate, blockSize, 2);
        AudioAnalyzer::SpectralProfile previous;
        previous.isValid = true;
        previous.stereoDb.fill(17.0f);
        previous.hasSeparateStereoProfile = true;
        previous.stereoProfileValid = true;
        previous.stereoProfileHasSideEnergy = true;
        previous.stereoSourceDb.fill(11.0f);
        previous.stereoWidthDb.fill(-12.0f);
        previous.stereoSideEnergyDb.fill(-30.0f);
        analyzer->restoreLearnedProfile(previous);
        juce::AudioBuffer<float> block(2, blockSize);
        analyzer->process(block);
        const bool updateStereo = rate < 48000.0;
        analyzer->startLearn(true, updateStereo);
        const int blocks = static_cast<int>(rate * 7.0 / blockSize) + 1;
        uint32_t random = 0x71234567u;
        for (int n = 0; n < blocks; ++n)
        {
            for (int i = 0; i < blockSize; ++i)
            {
                random = random * 1664525u + 1013904223u;
                const float sample = 0.1f * static_cast<float>((random >> 8) * (2.0 / 16777216.0) - 1.0);
                block.setSample(0, i, sample);
                block.setSample(1, i, sample * 0.8f);
            }
            analyzer->process(block, true);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (n == blocks / 2)
            {
                for (int paused = 0; paused < 100; ++paused)
                    analyzer->process(block, false);
            }
        }
        check(analyzer->isLearning() && analyzer->isFullLearn()
              && analyzer->getLearnedProfile().stereoDb[0] == 17.0f,
              "Full Learn remains active beyond five seconds and retains the old profile");
        analyzer->finishLearn();
        juce::AudioBuffer<float> empty(2, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!analyzer->isLearnReadyToApply() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(analyzer->isLearnReadyToApply() && analyzer->getLearnedProfile().stereoDb[0] == 17.0f,
              "Finish completes on the worker while stopped and waits for audio-thread publication");
        while (analyzer->isLearning() && std::chrono::steady_clock::now() < deadline)
        {
            analyzer->process(empty, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto current = analyzer->getLearnedProfile();
        check(!analyzer->isLearning() && analyzer->getLearnResult() == AudioAnalyzer::LearnResult::Succeeded
              && current.isValid && current.stereoDb[0] != 17.0f
              && analyzer->getActiveLearnSeconds() > 5.0
              && analyzer->getActiveLearnSeconds() < 7.5,
              "manual Finish publishes an active-signal profile without counting stopped blocks");
        check(current.hasSeparateStereoProfile && current.stereoProfileValid
              && (updateStereo ? current.stereoSourceDb == current.stereoDb
                   : current.stereoSourceDb == previous.stereoSourceDb
                     && current.stereoWidthDb == previous.stereoWidthDb
                     && current.stereoSideEnergyDb == previous.stereoSideEnergyDb),
              "Track Learn updates stereo while Master Learn retains the previous stereo profile");
        auto match = std::make_unique<MatchProcessor>();
        match->prepare(rate, 64, 2);
        ProfileManager::ReferenceProfile reference;
        juce::AudioBuffer<float> matchBlock(2, 64);
        for (bool master : { false, true })
        {
            matchBlock.clear();
            match->process(matchBlock, current, reference, 100.0f, 100.0f, 0.0f, master, 0);
            check(MatchProcessorTestAccess::tonalContextSource(*match) == current.stereoDb
                  && MatchProcessorTestAccess::stereoContextWidth(*match) == (master ? current.widthDb : current.stereoWidthDb),
                  "Track and Master use shared tonal Learn and their corresponding stereo source");
        }
        auto masterOnly = current;
        masterOnly.stereoProfileValid = false;
        matchBlock.clear();
        match->process(matchBlock, masterOnly, reference, 100.0f, 100.0f, 0.0f, true, 0);
        check(match->hasLearnedStereoProfile() && MatchProcessorTestAccess::stereoContextWidth(*match) == current.widthDb,
              "Master uses its own valid tonal Learn stereo data without a Track stereo profile");
        juce::XmlElement state("LEARNED_PROFILE");
        LearnedProfileState::write(state, analyzer->getLearnedProfileForState());
        const auto restored = LearnedProfileState::read(state);
        check(restored.isValid && restored.hasSeparateStereoProfile
              && restored.stereoProfileValid == current.stereoProfileValid
              && restored.stereoSourceDb == current.stereoSourceDb
              && restored.stereoWidthDb == current.stereoWidthDb
              && restored.stereoSideEnergyDb == current.stereoSideEnergyDb,
              "separate stereo profile survives state serialization");
        auto withoutTonalSideEnergy = current;
        withoutTonalSideEnergy.hasSideEnergy = false;
        juce::XmlElement stateWithoutEnergy("LEARNED_PROFILE");
        LearnedProfileState::write(stateWithoutEnergy, withoutTonalSideEnergy);
        const auto restoredWithoutEnergy = LearnedProfileState::read(stateWithoutEnergy);
        check(restoredWithoutEnergy.hasSeparateStereoProfile
              && restoredWithoutEnergy.stereoWidthDb == current.stereoWidthDb,
              "separate stereo state restores without tonal side-energy data");

        analyzer->startLearn(true);
        analyzer->process(block, true);
        analyzer->stopLearn();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        analyzer->process(empty);
        check(analyzer->getLearnedProfile().revision == current.revision,
              "cancelled Full Learn preserves the completed profile");

        analyzer->startLearn(true);
        block.clear();
        for (int n = 0; n < static_cast<int>(rate * 2.0 / blockSize) + 1; ++n)
        {
            analyzer->process(block, true);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        analyzer->finishLearn();
        const auto silentDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (analyzer->isLearning() && std::chrono::steady_clock::now() < silentDeadline)
        {
            analyzer->process(empty, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(analyzer->getLearnResult() == AudioAnalyzer::LearnResult::FailedNoSignal
              && analyzer->getActiveLearnSeconds() == 0.0
              && analyzer->getLearnedProfile().revision == current.revision,
              "silent Full Learn fails explicitly without replacing the profile");

        analyzer->startLearn(true);
        for (int segment = 0; segment < 3; ++segment)
            for (int n = 0; n < 48; ++n)
            {
                for (int i = 0; i < blockSize; ++i)
                {
                    const float signal = 0.1f * std::sin(static_cast<float>((n * blockSize + i) * 0.1));
                    block.setSample(0, i, signal);
                    block.setSample(1, i, signal);
                }
                analyzer->process(block, true, segment > 0 && n == 0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        analyzer->finishLearn();
        const auto seekDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (analyzer->isLearning() && std::chrono::steady_clock::now() < seekDeadline)
        {
            analyzer->process(empty, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(analyzer->getLearnResult() == AudioAnalyzer::LearnResult::FailedNoSignal
              && analyzer->getLearnedProfile().revision == current.revision,
              "transport seeks never splice separate short segments into an FFT frame");

        AudioAnalyzerTestAccess::pauseWorker(*analyzer, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        analyzer->startLearn(true);
        analyzer->process(block, true);
        analyzer->finishLearn();
        analyzer->stopLearn();
        AudioAnalyzerTestAccess::pauseWorker(*analyzer, false);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        analyzer->process(empty);
        check(analyzer->getLearnResult() == AudioAnalyzer::LearnResult::Idle
              && analyzer->getLearnedProfile().revision == current.revision,
              "cancel while finalizing discards the pending generation");

        AudioAnalyzerTestAccess::pauseWorker(*analyzer, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        analyzer->startLearn(true);
        for (int n = 0; n < 200 && analyzer->isLearning(); ++n)
            analyzer->process(block, true);
        check(analyzer->getLearnResult() == AudioAnalyzer::LearnResult::FailedOverrun
              && analyzer->getLearnedProfile().revision == current.revision,
              "Full Learn reports queue overrun without replacing the prior profile");
        AudioAnalyzerTestAccess::pauseWorker(*analyzer, false);
    }
}

void masterLearnUpdatesStereo()
{
    for (const double rate : { 44100.0, 48000.0 })
        for (const bool full : { false, true })
        {
            constexpr int blockSize = 512;
            auto engine = std::make_unique<BalancerEngine>();
            engine->prepare(rate, blockSize, 2);
            BalancerProcessParams params;
            params.isMasterMode = true;
            params.autoGain = false;
            params.matchAmount = 0.0f;
            params.stereoMatch = 0.0f;
            juce::AudioBuffer<float> block(2, blockSize), empty(2, 0);
            uint32_t random = 0x15623u;
            auto capture = [&](float sideScale, uint64_t previousRevision, bool master)
            {
                params.isMasterMode = master;
                if (full) engine->startFullLearn(!master); else engine->startLearn(!master);
                const int blocks = static_cast<int>(rate * (full ? 2.5 : 5.1) / blockSize) + 1;
                bool oldRetained = true;
                for (int n = 0; n < blocks; ++n)
                {
                    for (int i = 0; i < blockSize; ++i)
                    {
                        random = random * 1664525u + 1013904223u;
                        const float mid = 0.12f * static_cast<float>((random >> 8) * (2.0 / 16777216.0) - 1.0);
                        random = random * 1664525u + 1013904223u;
                        const float side = sideScale * static_cast<float>((random >> 8) * (2.0 / 16777216.0) - 1.0);
                        block.setSample(0, i, mid + side);
                        block.setSample(1, i, mid - side);
                    }
                    engine->process(block, params);
                    if (engine->isLearning() && previousRevision != 0)
                        oldRetained = oldRetained && engine->getAnalyzer().getLearnedProfile().revision == previousRevision;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (full) engine->finishLearn();
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (engine->isLearning() && std::chrono::steady_clock::now() < deadline)
                {
                    engine->process(empty, params);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                check(oldRetained && engine->getLearnResult() == AudioAnalyzer::LearnResult::Succeeded,
                    "Master Learn retains its prior profile until successful publication");
                return engine->getAnalyzer().getLearnedProfile();
            };
            const auto first = capture(0.012f, 0, true);
            check(first.isValid && first.hasSideEnergy && first.hasSeparateStereoProfile && !first.stereoProfileValid,
                "fresh Master Quick or Full Learn publishes its own valid stereo source without inventing Track stereo");
            const auto track = capture(0.012f, first.revision, false);
            check(track.stereoProfileValid && track.stereoWidthDb == track.widthDb,
                "Track Learn establishes its independent stereo source");
            const auto second = capture(0.06f, track.revision, true);
            check(second.isValid && second.hasSideEnergy && second.revision != track.revision
                && second.widthDb[15] > track.stereoWidthDb[15] + 8.0f
                && second.stereoSourceDb == track.stereoSourceDb
                && second.stereoWidthDb == track.stereoWidthDb
                && second.stereoSideEnergyDb == track.stereoSideEnergyDb,
                "Master source B replaces its stereo source while preserving Track source A");
            auto match = std::make_unique<MatchProcessor>();
            match->prepare(rate, 64, 2);
            ProfileManager::ReferenceProfile reference;
            juce::AudioBuffer<float> matchBlock(2, 64);
            for (const bool mode : { false, true })
            {
                matchBlock.clear();
                match->process(matchBlock, second, reference, 0.0f, 100.0f, 0.0f, mode, 0);
                check(MatchProcessorTestAccess::stereoContextWidth(*match) == (mode ? second.widthDb : track.stereoWidthDb),
                    "Master and Track consume the stereo source learned for that mode");
            }
            juce::XmlElement state("LEARNED_PROFILE");
            LearnedProfileState::write(state, engine->getLearnedProfileForState());
            const auto restored = LearnedProfileState::read(state);
            check(restored.isValid && restored.stereoProfileValid
                && restored.stereoWidthDb == second.stereoWidthDb
                && restored.stereoSourceDb == second.stereoSourceDb
                && restored.stereoSideEnergyDb == second.stereoSideEnergyDb && restored.widthDb == second.widthDb,
                "new Master stereo source survives a state round trip");
            auto reloaded = std::make_unique<BalancerEngine>();
            reloaded->prepare(rate, blockSize, 2);
            reloaded->restoreLearnedProfile(restored);
            reloaded->process(empty, params);
            const auto reloadedProfile = reloaded->getAnalyzer().getLearnedProfile();
            check(reloadedProfile.stereoProfileValid && reloadedProfile.stereoWidthDb == second.stereoWidthDb
                && reloadedProfile.widthDb == second.widthDb,
                "restored Master stereo profile is consumed coherently by the engine");
        }
}

void learnInvalidDataPreservesProfile()
{
    for (const bool full : { false, true })
    {
        constexpr double rate = 48000.0;
        constexpr int blockSize = 512;
        auto analyzer = std::make_unique<AudioAnalyzer>();
        analyzer->prepare(rate, blockSize, 2);
        AudioAnalyzer::SpectralProfile previous;
        previous.isValid = true; previous.stereoDb.fill(7.0f);
        previous.hasSeparateStereoProfile = true; previous.stereoProfileValid = true;
        previous.stereoWidthDb.fill(-12.0f);
        analyzer->restoreLearnedProfile(previous);
        juce::AudioBuffer<float> block(2, blockSize), empty(2, 0);
        analyzer->process(empty);
        const auto revision = analyzer->getLearnedProfile().revision;
        analyzer->startLearn(full, true);
        const int blocks = static_cast<int>(rate * (full ? 2.0 : 5.1) / blockSize) + 1;
        for (int n = 0; n < blocks; ++n)
        {
            for (int i = 0; i < blockSize; ++i)
            {
                const auto sample = 0.1f * std::sin(static_cast<float>((n * blockSize + i) * 0.1));
                block.setSample(0, i, sample); block.setSample(1, i, sample * 0.8f);
            }
            if (n == 30) block.setSample(0, 0, std::numeric_limits<float>::quiet_NaN());
            analyzer->process(block, true);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (full) analyzer->finishLearn();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (analyzer->isLearning() && std::chrono::steady_clock::now() < deadline)
        {
            analyzer->process(empty);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(analyzer->getLearnResult() == AudioAnalyzer::LearnResult::FailedInvalidData
            && analyzer->getLearnedProfile().revision == revision
            && analyzer->getLearnedProfile().stereoWidthDb == previous.stereoWidthDb,
            "non-finite Quick or Full input fails visibly without replacing the prior stereo profile");
    }
}

void learnOutputInvariance()
{
    for (const double rate : { 44100.0, 48000.0 })
        for (const int blockSize : { 64, 128 })
            for (const bool master : { false, true })
            {
                AudioAnalyzer::SpectralProfile profile;
                ProfileManager::ReferenceProfile reference;
                makeProfiles(profile, reference);
                profile.hasSideEnergy = true;
                profile.sideEnergyDb.fill(-40.0f);
                reference.targetWidthDb.fill(-15.0f);
                auto baseline = std::make_unique<MatchProcessor>();
                auto learning = std::make_unique<MatchProcessor>();
                baseline->prepare(rate, blockSize, 2);
                learning->prepare(rate, blockSize, 2);
                MatchProcessorTestAccess::stopControlOnly(*baseline);
                MatchProcessorTestAccess::stopControlOnly(*learning);
                juce::AudioBuffer<float> a(2, blockSize), b(2, blockSize);
                a.clear(); b.clear();
                for (auto* processor : { baseline.get(), learning.get() })
                {
                    processor->process(a, profile, reference, 75.0f, 75.0f, 0.0f, master, 0, false);
                    for (int tick = 0; tick < 5000; ++tick)
                    {
                        const bool pending = MatchProcessorTestAccess::controlStep(*processor);
                        const bool stereoPending = MatchProcessorTestAccess::stereoControlStep(*processor);
                        if (!pending && !stereoPending) break;
                    }
                }
                double maximum = 0.0, gainChange = 0.0;
                const int warmBlocks = static_cast<int>(rate / blockSize);
                for (int block = 0; block < warmBlocks + 2000; ++block)
                {
                    for (int i = 0; i < blockSize; ++i)
                    {
                        const double t = (static_cast<double>(block) * blockSize + i) / rate;
                        const float l = static_cast<float>(0.12 * std::sin(juce::MathConstants<double>::twoPi * 109.0 * t)
                            + 0.04 * std::sin(juce::MathConstants<double>::twoPi * 997.0 * t));
                        const float r = static_cast<float>(0.1 * std::sin(juce::MathConstants<double>::twoPi * 109.0 * t + 0.3)
                            + 0.035 * std::sin(juce::MathConstants<double>::twoPi * 997.0 * t + 0.6));
                        a.setSample(0, i, l); a.setSample(1, i, r);
                        b.setSample(0, i, l); b.setSample(1, i, r);
                    }
                    const bool active = block >= warmBlocks && block < warmBlocks + 1500;
                    baseline->process(a, profile, reference, 75.0f, 75.0f, 0.0f, master, 0, false);
                    learning->process(b, profile, reference, 75.0f, 75.0f, 0.0f, master, 0, active);
                    if (block >= warmBlocks)
                    {
                        for (int channel = 0; channel < 2; ++channel)
                            for (int i = 0; i < blockSize; ++i)
                                maximum = std::max(maximum, std::abs(static_cast<double>(a.getSample(channel, i) - b.getSample(channel, i))));
                        const auto ga = MatchProcessorTestAccess::smoothedStereoGains(*baseline);
                        const auto gb = MatchProcessorTestAccess::smoothedStereoGains(*learning);
                        for (size_t i = 0; i < ga.size(); ++i)
                            gainChange = std::max(gainChange, std::abs(static_cast<double>(ga[i] - gb[i])));
                    }
                }
                std::printf("LEARN_HOLD rate=%.0f block=%d master=%d outputDiff=%.9g stereoGainDiff=%.9g\n",
                    rate, blockSize, master, maximum, gainChange);
                check(maximum < 1.0e-7 && gainChange < 1.0e-7,
                    "starting and ending Learn holds settled output and stereo gains for the previous profile");
            }
}

void trackProfileTransitionRegression()
{
    for (double rate : { 44100.0, 48000.0 })
    {
        AudioAnalyzer::SpectralProfile learned;
        ProfileManager::ReferenceProfile reference;
        makeProfiles(learned, reference);
        auto match = std::make_unique<MatchProcessor>();
        match->prepare(rate, 64, 2);
        MatchProcessorTestAccess::stopControlOnly(*match);
        juce::AudioBuffer<float> block(2, 64);
        for (int step = 0; step < 700; ++step)
        {
            block.clear();
            match->process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0);
            MatchProcessorTestAccess::controlStep(*match);
        }
        Bands before{}, holding{}, after{};
        MatchProcessorTestAccess::readAppliedGains(*match, before);
        ++learned.revision;
        for (size_t band = 0; band < learned.stereoDb.size(); ++band)
            learned.stereoDb[band] += band < 16 ? 4.0f : -4.0f;
        block.clear();
        match->process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0);
        MatchProcessorTestAccess::readAppliedGains(*match, holding);
        double holdMovement = 0.0;
        for (size_t band = 0; band < before.size(); ++band)
            holdMovement = std::max(holdMovement, std::abs(static_cast<double>(holding[band] - before[band])));
        double maxStep = 0.0;
        Bands previous = holding;
        for (int step = 0; step < 700; ++step)
        {
            MatchProcessorTestAccess::controlStep(*match);
            block.clear();
            match->process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0);
            MatchProcessorTestAccess::readAppliedGains(*match, after);
            for (size_t band = 0; band < after.size(); ++band)
                maxStep = std::max(maxStep, std::abs(static_cast<double>(after[band] - previous[band])));
            previous = after;
        }
        double totalMovement = 0.0;
        for (size_t band = 0; band < before.size(); ++band)
            totalMovement = std::max(totalMovement, std::abs(static_cast<double>(after[band] - before[band])));
        std::printf("TRACK_TRANSITION rate=%.0f hold=%.6f maxStepDb=%.6f totalMovementDb=%.6f\n",
            rate, holdMovement, maxStep, totalMovement);
        check(holdMovement < 0.01 && maxStep < 1.0 && totalMovement > 0.1,
              "Track holds old gains until the new target arrives and transitions gradually");
    }
}

void weightedTrackLimitsAndSilentBandGuard()
{
    std::printf("Weighted Track Match limits and silent-band protection\n");
    AudioAnalyzer::SpectralProfile learned;
    learned.isValid = true;
    learned.hasGroupWeights = true;
    learned.groupSampleRate = 48000.0f;
    learned.revision = 1u;
    ProfileManager::ReferenceProfile reference;
    for (int band = 0; band < numBands; ++band)
    {
        const auto bandIndex = static_cast<size_t>(band);
        learned.stereoDb[bandIndex] = band == 5 ? -60.5f : -20.0f;
        const float delta = band % 2 == 0 ? 100.0f : -100.0f;
        reference.targetStereoDb[bandIndex] = learned.stereoDb[bandIndex] + delta;
        for (int group = 0; group < AudioAnalyzer::spectralGroupsPerBand; ++group)
        {
            const auto index = static_cast<size_t>(band * AudioAnalyzer::spectralGroupsPerBand + group);
            learned.groupBin[index] = group == 0
                ? AudioAnalyzer::getBandCenterFrequency(band) * AudioAnalyzer::fftSize / 48000.0f : 0.0f;
            learned.groupWeight[index] = group == 0 ? 1.0f : 0.0f;
        }
    }

    MatchProcessor mp;
    mp.prepare(48000.0, 512, 2);
    MatchProcessorTestAccess::stopControlThread(mp);
    juce::AudioBuffer<float> block(2, 512);
    for (int step = 0; step < 1000; ++step)
    {
        for (int repeat = 0; repeat < 4; ++repeat)
            mp.process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        MatchProcessorTestAccess::controlStep(mp);
        if (MatchProcessorTestAccess::jointSolverFinished(mp))
            break;
    }
    Bands gains{};
    MatchProcessorTestAccess::readAppliedGains(mp, gains);
    const auto maxGain = *std::max_element(gains.begin(), gains.end());
    const auto minGain = *std::min_element(gains.begin(), gains.end());
    check(MatchProcessorTestAccess::usesWeightedModel(mp),
          "synthetic profile exercises the energy-weighted production path");
    check(maxGain <= 15.0f && minGain >= -15.0f && maxGain > 14.0f && minGain < -14.0f,
          "weighted solution honors both hard +/-15 dB limits");
    check(gains[5] <= 0.0f,
          "weighted solution never boosts the explicitly silent Learn band");
}

void fillNoise(juce::AudioBuffer<float>& buffer, std::mt19937& rng)
{
    std::normal_distribution<float> noise(0.0f, 0.1f);
    for (int channel = 0; channel < buffer.getNumChannels(); ++channel)
        for (int sample = 0; sample < buffer.getNumSamples(); ++sample)
            buffer.setSample(channel, sample, noise(rng));
}

// The audio thread changes Match every block, so the control thread publishes
// continuously while this (UI) thread reads snapshots as fast as it can.
void snapshotConsistencyUnderConcurrentUpdates()
{
    std::printf("Snapshot consistency under concurrent control updates and UI reads\n");
    MatchProcessor mp;
    mp.prepare(48000.0, 64, 2);
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    makeProfiles(learned, reference);

    std::atomic<bool> stop{ false };
    std::thread audio([&]
    {
        juce::AudioBuffer<float> buffer(2, 64);
        std::mt19937 rng(3);
        int block = 0;
        while (!stop.load())
        {
            fillNoise(buffer, rng);
            const float amount = 50.0f + 50.0f * std::sin(0.01f * static_cast<float>(block++));
            mp.process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
        }
    });

    long reads = 0;
    long inconsistent = 0;
    uint64_t lastUpdate = 0;
    long distinctUpdates = 0;
    const auto end = juce::Time::getMillisecondCounterHiRes() + 3000.0;
    while (juce::Time::getMillisecondCounterHiRes() < end)
    {
        Snapshot snapshot;
        if (!mp.copyTrackDiagnosticsSnapshot(snapshot))
            continue;

        ++reads;
        if (snapshot.update != lastUpdate)
        {
            ++distinctUpdates;
            lastUpdate = snapshot.update;
        }

        for (const auto& band : snapshot.bands)
        {
            // Every band carries the stamp of the update it was written by, and
            // RES is derived from ACT and RESP of that same update.
            if (band.updateStamp != static_cast<uint32_t>(snapshot.update)
                || band.residualDb != band.activeTargetDb - band.normalisedResponseDb)
            {
                ++inconsistent;
                break;
            }
        }
    }
    stop = true;
    audio.join();

    char message[200];
    std::snprintf(message, sizeof message,
                  "%ld snapshots over %ld control updates, all from a single update (%ld inconsistent)",
                  reads, distinctUpdates, inconsistent);
    check(inconsistent == 0 && reads > 1000 && distinctUpdates > 20, message);
    check(lastUpdate <= 90, "rapid automation cannot exceed the bounded control-update rate");
}

// Control steps run synchronously so the test is deterministic.
void protectedBandDriftIsReported()
{
    std::printf("Legacy-only protected-band drift between two control updates\n");
    MatchProcessor mp;
    mp.prepare(48000.0, 512, 2);
    MatchProcessorTestAccess::stopControlThread(mp);
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    makeProfiles(learned, reference);

    juce::AudioBuffer<float> buffer(2, 512);
    std::mt19937 rng(5);
    const auto runBlocks = [&](float amount)
    {
        for (int i = 0; i < 400; ++i)
        {
            for (int block = 0; block < 2; ++block)
            {
                fillNoise(buffer, rng);
                mp.process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
            }
            MatchProcessorTestAccess::legacyControlStep(mp);
        }
    };
    for (const float amount : { 100.0f, 50.0f, 100.0f })
        runBlocks(amount);

    Snapshot snapshot;
    check(mp.copyTrackDiagnosticsSnapshot(snapshot), "snapshot readable after settling");

    uint32_t events = 0;
    float maxDrift = 0.0f;
    int protectedBand = -1;
    for (int band = 0; band < numBands; ++band)
    {
        const auto& diagnostics = snapshot.bands[static_cast<size_t>(band)];
        events += diagnostics.driftEvents;
        maxDrift = juce::jmax(maxDrift, diagnostics.maxDriftExcessDb);
        if (protectedBand < 0 && band >= 4 && diagnostics.lockEngaged)
            protectedBand = band;
    }

    char message[200];
    std::snprintf(message, sizeof message,
                  "no drift in normal operation 100->50->100 (max %.4f dB, %u events)", maxDrift, events);
    check(events == 0 && maxDrift <= 0.01f, message);
    check(protectedBand >= 0, "at least one band is protected");
    if (protectedBand < 0)
        return;

    // Keep the band protected through one whole update, then move its EQ.
    MatchProcessorTestAccess::legacyControlStep(mp);
    Bands applied{};
    MatchProcessorTestAccess::readAppliedGains(mp, applied);
    applied[static_cast<size_t>(protectedBand)] += 4.0f;
    MatchProcessorTestAccess::writeAppliedGains(mp, applied);
    MatchProcessorTestAccess::legacyControlStep(mp);

    check(mp.copyTrackDiagnosticsSnapshot(snapshot), "snapshot readable after drift");
    const auto& moved = snapshot.bands[static_cast<size_t>(protectedBand)];
    int distantEvents = 0;
    for (int band = 0; band < numBands; ++band)
        if (std::abs(band - protectedBand) > 1)
            distantEvents += static_cast<int>(snapshot.bands[static_cast<size_t>(band)].driftEvents);

    std::snprintf(message, sizeof message,
                  "band %d moved +4 dB EQ: drift %.2f dB outside [%.2f; %.2f], %u event(s)",
                  protectedBand, moved.driftExcessDb, moved.lockLowerDb, moved.lockUpperDb, moved.driftEvents);
    check(moved.driftExcessDb > 1.0f && moved.driftEvents == 1 && moved.maxDriftExcessDb >= moved.driftExcessDb,
          message);
    std::snprintf(message, sizeof message, "distant bands report no drift (%d events)", distantEvents);
    check(distantEvents == 0, message);
}

// A neighbour step that would push a protected band out of its interval is
// limited, and the protected band is recorded as the limiter.
void blockingBandIsRecorded()
{
    std::printf("Band that limits a candidate step is recorded\n");
    MatchProcessor mp;
    mp.prepare(48000.0, 512, 2);
    MatchProcessorTestAccess::stopControlThread(mp);

    for (const float direction : { 1.0f, -1.0f })
    {
        Bands gains{}, raw{}, normalised{}, lower{}, upper{};
        std::array<bool, numBands> engaged{};
        MatchProcessorTestAccess::response(mp, gains, raw, normalised);
        for (size_t band = 0; band < static_cast<size_t>(numBands); ++band)
        {
            lower[band] = -0.75f;
            upper[band] = 0.75f;
        }
        engaged[10] = true; // protected at a 0 dB response

        int blocker = -1;
        int limiter = -1;
        bool applied = true;
        for (int i = 0; i < 200 && applied; ++i)
            applied = MatchProcessorTestAccess::applyCandidate(mp, 11, direction * 0.75f, lower, upper, engaged,
                                                               gains, raw, normalised, blocker, limiter);

        char message[200];
        std::snprintf(message, sizeof message,
                      "neighbour %s: band 10 stays within 0.75 dB (%.3f), blocker %d, limiter %d",
                      direction > 0.0f ? "boost" : "cut", normalised[10], blocker, limiter);
        check(!applied && blocker == 10 && limiter == 10 && std::abs(normalised[10]) <= 0.7501f, message);
    }
}

// Generate BLOCK through the real control step, then move the candidate towards
// its target while compensating the blocker so its response remains unchanged.
void blockedBandWithinTolerance()
{
    constexpr int blocker = 11;
    constexpr int candidate = 10;
    using Status = MatchProcessor::TrackBandStatus;
    std::printf("Legacy-only blocked bands already within target tolerance\n");

    for (const float direction : { 1.0f, -1.0f })
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            const bool held = scenario == 0;
            const bool alreadyLocked = scenario == 2;
            const float amount = held ? 50.0f : 100.0f;
            const float difference = held ? 3.0f : 1.85f;
            MatchProcessor mp;
            mp.prepare(48000.0, 512, 2);
            MatchProcessorTestAccess::stopControlThread(mp);

            AudioAnalyzer::SpectralProfile learned;
            ProfileManager::ReferenceProfile reference;
            learned.isValid = true;
            learned.stereoDb.fill(-20.0f);
            reference.targetStereoDb.fill(-20.0f);
            reference.targetStereoDb[blocker] -= direction * difference;
            reference.targetStereoDb[candidate] += direction * difference;

            juce::AudioBuffer<float> buffer(2, 512);
            buffer.clear();
            mp.process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
            MatchProcessorTestAccess::legacyControlStep(mp);
            Bands gains{};
            MatchProcessorTestAccess::writeAppliedGains(mp, gains);
            MatchProcessorTestAccess::setUpBlock(mp, blocker, candidate, direction, alreadyLocked, 1.1f);
            MatchProcessorTestAccess::legacyControlStep(mp);

            Snapshot before;
            const bool readBefore = mp.copyTrackDiagnosticsSnapshot(before);
            const auto& blocked = before.bands[candidate];
            const auto& blocking = before.bands[blocker];
            const bool initialBlocked = readBefore
                && blocked.status == static_cast<int>(Status::BlockedByLockedBand)
                && blocked.blockedByBand == blocker && blocking.lockEngaged
                && direction * blocked.residualDb > 1.0f;
            MatchProcessorTestAccess::legacyControlStep(mp);
            Snapshot stillBlocked;
            const bool stayedBlocked = mp.copyTrackDiagnosticsSnapshot(stillBlocked)
                && stillBlocked.bands[candidate].status == static_cast<int>(Status::BlockedByLockedBand)
                && stillBlocked.bands[candidate].blockedByBand == blocker;

            // Find a pair of applied gains that moves the candidate by roughly
            // 0.5 dB while preserving the blocker's normalised response.
            gains[candidate] = direction * 0.55f;
            float lo = -2.0f, hi = 2.0f;
            Bands raw{}, normalised{};
            for (int i = 0; i < 30; ++i)
            {
                gains[blocker] = (lo + hi) * 0.5f;
                MatchProcessorTestAccess::response(mp, gains, raw, normalised);
                if (normalised[blocker] < blocking.normalisedResponseDb)
                    lo = gains[blocker];
                else
                    hi = gains[blocker];
            }
            MatchProcessorTestAccess::response(mp, gains, raw, normalised);
            const float newError = blocked.activeTargetDb - normalised[candidate];
            const bool preconditions = initialBlocked && stayedBlocked
                && direction * newError > 0.0f && std::abs(newError) <= 0.75f
                && std::abs(normalised[blocker] - blocking.normalisedResponseDb) < 0.001f;

            MatchProcessorTestAccess::writeAppliedGains(mp, gains);
            MatchProcessorTestAccess::legacyControlStep(mp);
            Snapshot after;
            const bool readAfter = mp.copyTrackDiagnosticsSnapshot(after);
            const auto& result = after.bands[candidate];
            const auto expected = held ? Status::HeldAtAmount : Status::ReferenceLocked;
            const bool passed = preconditions && readAfter
                && before.epoch == after.epoch && before.revision == after.revision
                && before.matchAmountPct == after.matchAmountPct
                && result.status == static_cast<int>(expected)
                && result.locked == !held && result.blockedByBand == -1
                && std::abs(MatchProcessorTestAccess::targetGain(mp, candidate) - gains[candidate]) < 0.0001f;
            char message[240];
            std::snprintf(message, sizeof message,
                          "%s %s: BLOCK=%d by %d, error %.3f -> %.3f, status %d, gain %.3f -> %.3f",
                          direction > 0 ? "+" : "-", held ? "HELD" : alreadyLocked ? "already LOCK" : "LOCK",
                          blocked.status, blocked.blockedByBand, blocked.residualDb, newError, result.status,
                          gains[candidate], MatchProcessorTestAccess::targetGain(mp, candidate));
            check(passed, message);
        }
    }
}

// The supplied template is input data, not a measured OUT. These counterfactual
// cases use production response/candidate helpers, not the full control worker
// or audio-thread smoothing.
struct TemplateBand
{
    int hz;
    float input;
    float reference;
    bool uncertain;
};

constexpr std::array<TemplateBand, numBands> trackTemplate{{
    {25, 1.7f, -3.3f, false}, {31, -128.8f, 11.7f, true},
    {38, 11.1f, 20.0f, false}, {47, 18.2f, 14.3f, false},
    {58, 22.0f, 15.8f, false}, {72, 24.5f, 19.0f, true},
    {89, 24.8f, 16.9f, true}, {110, 18.7f, 13.3f, true},
    {137, 11.3f, 8.6f, false}, {169, 8.6f, 11.5f, false},
    {209, 15.8f, 16.7f, false}, {258, 9.9f, 7.4f, false},
    {319, 44.2f, 5.4f, true}, {395, -0.5f, 1.4f, true},
    {488, 1.8f, 2.8f, true}, {603, 1.5f, -2.3f, false},
    {746, 2.6f, -3.0f, false}, {922, -0.8f, -4.3f, false},
    {1100, -0.3f, -4.8f, false}, {1400, -1.6f, -4.3f, false},
    {1700, -2.1f, -3.1f, false}, {2200, -1.0f, -2.4f, true},
    {2700, 2.4f, -4.8f, false}, {3300, 4.6f, -7.7f, false},
    {4100, 1.5f, -6.1f, false}, {5000, 1.2f, -5.8f, false},
    {6200, 0.7f, -7.3f, false}, {7700, 0.2f, -9.7f, false},
    {9500, -3.2f, -14.4f, false}, {11800, -8.6f, -19.5f, false},
    {14600, -13.9f, -25.5f, true}, {18000, -26.5f, -36.7f, false}
}};

struct TrackMatchCaseResult
{
    double meanErr = 0.0;
    float maxAbsErr = 0.0f;
    int blockedAttempts = 0;
    int maskedBands = 0;
    int measuredBands = 0;
};

enum class TrackMatchScenario
{
    baseline100Pct,
    maskInvalid31Hz,
    noBlockLock,
    noBlockRelaxedCaps
};

const char* scenarioName(TrackMatchScenario scenario)
{
    switch (scenario)
    {
        case TrackMatchScenario::baseline100Pct: return "baseline_100pct";
        case TrackMatchScenario::maskInvalid31Hz: return "mask_invalid_31hz";
        case TrackMatchScenario::noBlockLock: return "no_block_lock";
        case TrackMatchScenario::noBlockRelaxedCaps: return "no_block_relaxed_caps";
    }
    return "unknown";
}

TrackMatchCaseResult runCase(TrackMatchScenario scenario, int controlUpdates,
                             const std::array<TemplateBand, numBands>& bands = trackTemplate)
{
    MatchProcessor mp;
    mp.prepare(48000.0, 64, 2);
    MatchProcessorTestAccess::stopControlThread(mp);

    Bands learned{}, reference{}, fullDifference{}, amountTarget{}, activeTarget{};
    std::array<bool, numBands> included{}, hasSignal{}, locked{}, blocked{};
    std::array<int, numBands> blockedBy{};
    Bands blockerResponseAtBlock{}, errorAtBlock{};
    blockedBy.fill(-1);

    const bool maskUncertain = scenario != TrackMatchScenario::baseline100Pct;
    int differenceCount = 0;
    for (int band = 0; band < numBands; ++band)
    {
        const auto index = static_cast<size_t>(band);
        const auto& entry = bands[index];
        learned[index] = entry.input;
        reference[index] = entry.reference;
        included[index] = !maskUncertain || !entry.uncertain;
        hasSignal[index] = included[index] && learned[index] > -60.0f;
        differenceCount += included[index] ? 1 : 0;
    }

    // The baseline seeds existing zero-response locks across the high region,
    // modelling a protected profile state without claiming these are observed
    // Studio One lock values. The two no-block cases distinguish retaining the
    // permanent target cap from relaxing it.
    for (int band = 0; band < numBands; ++band)
        if (included[static_cast<size_t>(band)]
            && bands[static_cast<size_t>(band)].hz >= 2700)
            locked[static_cast<size_t>(band)] = true;

    float differenceSum = 0.0f;
    for (int band = 0; band < numBands; ++band)
    {
        const auto index = static_cast<size_t>(band);
        const float difference = included[index]
            ? MatchProcessorTestAccess::tolerance(reference[index] - learned[index]) : 0.0f;
        fullDifference[index] = difference;
        if (included[index])
            differenceSum += difference;
    }
    const float differenceMean = differenceSum / static_cast<float>(differenceCount);
    for (int band = 0; band < numBands; ++band)
    {
        const auto index = static_cast<size_t>(band);
        fullDifference[index] = included[index] ? fullDifference[index] - differenceMean : 0.0f;
        amountTarget[index] = fullDifference[index];
        activeTarget[index] = hasSignal[index] ? amountTarget[index] : 0.0f;
        if (locked[index])
            activeTarget[index] = scenario == TrackMatchScenario::noBlockRelaxedCaps
                ? amountTarget[index]
                : MatchProcessorTestAccess::lockedTarget(amountTarget[index], 0.0f);
    }

    Bands gains{}, raw{}, response{};
    MatchProcessorTestAccess::response(mp, gains, raw, response);
    TrackMatchCaseResult result;
    result.maskedBands = numBands - differenceCount;
    for (int update = 0; update < controlUpdates; ++update)
    {
        Bands lower{}, upper{};
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            lower[index] = std::min(activeTarget[index], 0.0f) - 0.75f;
            upper[index] = std::max(activeTarget[index], 0.0f) + 0.75f;
        }

        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            if (!hasSignal[index] || std::abs(activeTarget[index] - response[index]) <= 0.75f)
                continue;

            const float error = activeTarget[index] - response[index];
            if (blocked[index])
            {
                const int blocker = blockedBy[index];
                if (scenario != TrackMatchScenario::baseline100Pct
                    && scenario != TrackMatchScenario::maskInvalid31Hz)
                    blocked[index] = false;
                else if (blocker >= 0
                    && std::abs(response[static_cast<size_t>(blocker)]
                                - blockerResponseAtBlock[index]) <= 0.05f
                    && error * errorAtBlock[index] > 0.0f)
                    continue;
                else
                    blocked[index] = false;
            }

            const float step = MatchProcessorTestAccess::requestedStep(mp, band, gains[index], error);

            auto candidateLocks = locked;
            if (scenario == TrackMatchScenario::noBlockLock
                || scenario == TrackMatchScenario::noBlockRelaxedCaps)
                candidateLocks.fill(false);
            int blocker = -1, limiter = -1;
            const bool applied = MatchProcessorTestAccess::applyCandidate(mp, band, step, lower, upper,
                candidateLocks, gains, raw, response, blocker, limiter, true, activeTarget[index]);
            if (!applied && blocker >= 0)
            {
                blocked[index] = true;
                blockedBy[index] = blocker;
                blockerResponseAtBlock[index] = response[static_cast<size_t>(blocker)];
                errorAtBlock[index] = error;
                ++result.blockedAttempts;
            }
        }
    }

    Bands inputShape = learned, referenceShape = reference, outputShape{};
    const auto normalise = [&included, differenceCount](Bands& curve)
    {
        float mean = 0.0f;
        for (size_t band = 0; band < curve.size(); ++band)
            if (included[band])
                mean += curve[band];
        mean /= static_cast<float>(differenceCount);
        for (size_t band = 0; band < curve.size(); ++band)
            if (included[band])
                curve[band] -= mean;
    };
    normalise(inputShape);
    normalise(referenceShape);
    for (int band = 0; band < numBands; ++band)
        outputShape[static_cast<size_t>(band)] = inputShape[static_cast<size_t>(band)]
            + response[static_cast<size_t>(band)];
    normalise(outputShape);

    for (int band = 0; band < numBands; ++band)
    {
        const auto index = static_cast<size_t>(band);
        if (!included[index] || bands[index].hz < 2700 || bands[index].hz > 18000)
            continue;
        const float error = outputShape[index] - referenceShape[index];
        result.meanErr += error;
        result.maxAbsErr = juce::jmax(result.maxAbsErr, std::abs(error));
        ++result.measuredBands;
    }
    result.meanErr /= static_cast<double>(result.measuredBands);
    return result;
}

void trackMatchSyntheticSensitivityCases()
{
    std::printf("Template Track Match sensitivity cases (modeled RESP, not measured OUT)\n");
    std::printf("  Masked uncertain nominal frequencies (Hz):");
    for (const auto& band : trackTemplate)
        if (band.uncertain)
            std::printf(" %d", band.hz);
    std::printf("\n");
    constexpr std::array<TrackMatchScenario, 4> scenarios{
        TrackMatchScenario::baseline100Pct,
        TrackMatchScenario::maskInvalid31Hz,
        TrackMatchScenario::noBlockLock,
        TrackMatchScenario::noBlockRelaxedCaps
    };
    std::array<std::array<TrackMatchCaseResult, 2>, scenarios.size()> results{};
    constexpr std::array<int, 2> updates{ 118, 500 };
    for (size_t scenario = 0; scenario < scenarios.size(); ++scenario)
        for (size_t count = 0; count < updates.size(); ++count)
        {
            results[scenario][count] = runCase(scenarios[scenario], updates[count]);
            std::printf("  %s updates=%d meanErr=%+.3f dB maxAbsErr=%.3f dB blocked=%d masked=%d highBands=%d\n",
                scenarioName(scenarios[scenario]), updates[count],
                results[scenario][count].meanErr, results[scenario][count].maxAbsErr,
                results[scenario][count].blockedAttempts, results[scenario][count].maskedBands,
                results[scenario][count].measuredBands);
        }

    const std::array<int, 9> expectedMaskedHz{31, 72, 89, 110, 319, 395, 488, 2200, 14600};
    size_t maskIndex = 0;
    bool maskMatches = true;
    for (const auto& band : trackTemplate)
        if (band.uncertain)
        {
            maskMatches = maskMatches && maskIndex < expectedMaskedHz.size()
                && band.hz == expectedMaskedHz[maskIndex];
            ++maskIndex;
        }
    check(maskMatches && maskIndex == expectedMaskedHz.size(),
          "all and only the nine uncertain template frequencies are marked for masking");
    bool countsMatch = true;
    for (size_t scenario = 0; scenario < scenarios.size(); ++scenario)
        for (size_t count = 0; count < updates.size(); ++count)
            countsMatch = countsMatch
                && results[scenario][count].maskedBands == (scenario == 0 ? 0 : 9)
                && results[scenario][count].measuredBands == (scenario == 0 ? 10 : 9);
    check(countsMatch, "baseline includes 32 bands and 10 high bands; masked cases include 23 and 9");
    check(results[2][0].blockedAttempts == 0
          && results[3][0].blockedAttempts == 0,
          "counterfactual no-block modes remove candidate blocking");
    check(results[1][0].meanErr != results[0][0].meanErr,
          "masking uncertain bands changes the centered target and modelled error");

    auto changedUncertain = trackTemplate;
    for (auto& band : changedUncertain)
        if (band.uncertain)
        {
            band.input += 20.0f;
            band.reference -= 10.0f;
        }
    bool maskIndependent = true;
    for (size_t scenario = 1; scenario < scenarios.size(); ++scenario)
    {
        const auto changed = runCase(scenarios[scenario], updates[0], changedUncertain);
        maskIndependent = maskIndependent
            && changed.meanErr == results[scenario][0].meanErr
            && changed.maxAbsErr == results[scenario][0].maxAbsErr
            && changed.blockedAttempts == results[scenario][0].blockedAttempts;
    }
    const auto changedBaseline = runCase(scenarios[0], updates[0], changedUncertain);
    check(maskIndependent && changedBaseline.meanErr != results[0][0].meanErr,
          "uncertain values affect baseline but not any masked scenario");
}

void relaxedHighBandCutUsesActualTrackControl()
{
    constexpr int highBand = 28;
    constexpr int lowBand = 10;
    constexpr int controlUpdates = 180;
    constexpr int blockSize = 512;
    std::printf("Legacy-only opt-in high-band cut and audio smoothing\n");

    struct Result { float gain; float error; int status; };
    const auto run = [](bool relaxed)
    {
        MatchProcessor mp;
        mp.prepare(48000.0, blockSize, 2);
        MatchProcessorTestAccess::stopControlThread(mp);
        if (relaxed)
            MatchProcessorTestAccess::enableRelaxedHighBandCut(mp);

        AudioAnalyzer::SpectralProfile learned;
        ProfileManager::ReferenceProfile reference;
        learned.isValid = true;
        learned.stereoDb.fill(-80.0f);
        reference.targetStereoDb.fill(-80.0f);
        learned.stereoDb[highBand] = -20.0f;
        reference.targetStereoDb[highBand] = -50.0f;

        juce::AudioBuffer<float> buffer(2, blockSize);
        for (int step = 0; step < controlUpdates; ++step)
        {
            buffer.clear();
            mp.process(buffer, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
            MatchProcessorTestAccess::legacyControlStep(mp);
        }
        buffer.clear();
        mp.process(buffer, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        MatchProcessorTestAccess::legacyControlStep(mp);
        Snapshot snapshot;
        const bool gotSnapshot = mp.copyTrackDiagnosticsSnapshot(snapshot);
        Bands gains{};
        MatchProcessorTestAccess::readAppliedGains(mp, gains);
        check(gotSnapshot, "Track control snapshot available");
        const auto& d = snapshot.bands[highBand];
        return Result{ gains[highBand], std::abs(d.residualDb), d.status };
    };

    MatchProcessor limits;
    limits.prepare(48000.0, blockSize, 2);
    MatchProcessorTestAccess::stopControlThread(limits);
    check(MatchProcessorTestAccess::minimumGain(limits, highBand) == -15.0f
          && MatchProcessorTestAccess::minimumGain(limits, lowBand) == -15.0f,
          "default cut limit is -15 dB at low and high frequencies");
    MatchProcessorTestAccess::enableRelaxedHighBandCut(limits);
    check(MatchProcessorTestAccess::minimumGain(limits, highBand) == -30.0f
          && MatchProcessorTestAccess::minimumGain(limits, 22) == -30.0f
          && MatchProcessorTestAccess::minimumGain(limits, 31) == -30.0f
          && MatchProcessorTestAccess::minimumGain(limits, 21) == -15.0f
          && MatchProcessorTestAccess::minimumGain(limits, lowBand) == -15.0f,
          "opt-in changes only 2.7k-18k displayed bands");

    const auto normal = run(false);
    const auto repeatedDefault = run(false);
    const auto relaxed = run(true);
    std::printf("  default gain=%.3f dB residual=%.3f dB status=%d; opt-in gain=%.3f dB residual=%.3f dB status=%d\n",
                normal.gain, normal.error, normal.status, relaxed.gain, relaxed.error, relaxed.status);
    check(normal.gain == repeatedDefault.gain && normal.error == repeatedDefault.error
          && normal.status == repeatedDefault.status,
          "unmodified default is deterministic across independent instances");
    check(normal.gain >= -15.0001f && normal.gain < -14.9f
          && relaxed.gain < -15.1f && relaxed.gain >= -30.0001f
          && relaxed.error < normal.error,
          "opt-in passes both real Track clamps and lowers control residual");
}

struct OfflineResult
{
    Bands gains{}, response{}, full{}, active{}, caps{};
    std::array<int, numBands> status{}, blocker{};
    std::array<bool, numBands> locked{};
    int updates = 0;
    bool stable = false;
};

struct ErrorStats
{
    double rms = 0.0, roughness = 0.0;
    float maxAbs = 0.0f;
};

ErrorStats offlineStats(const Bands& response, const Bands& target, const Bands& gains)
{
    ErrorStats result;
    for (size_t i = 0; i < gains.size(); ++i)
    {
        const float error = response[i] - target[i];
        result.rms += error * error;
        result.maxAbs = std::max(result.maxAbs, std::abs(error));
        if (i != 0)
        {
            const float difference = gains[i] - gains[i - 1];
            result.roughness += difference * difference;
        }
    }
    result.rms = std::sqrt(result.rms / numBands);
    result.roughness = std::sqrt(result.roughness / (numBands - 1));
    return result;
}

bool loadOfflineProfiles(const char* path, AudioAnalyzer::SpectralProfile& learned,
                         ProfileManager::ReferenceProfile& reference)
{
    const auto xml = juce::XmlDocument::parse(juce::File(juce::String::fromUTF8(path)));
    if (xml == nullptr || !xml->hasTagName("BALANCER_USER_PROFILES"))
        return false;
    bool foundLearned = false, foundReference = false;
    for (const auto* node : xml->getChildIterator())
    {
        const auto name = node->getStringAttribute("name");
        const bool isLearned = name == juce::String::fromUTF8("v\xc3\xa5ran trrack");
        const bool isReference = name == "THrone Drums";
        if (!node->hasTagName("PROFILE") || (!isLearned && !isReference))
            continue;
        if ((isLearned && foundLearned) || (isReference && foundReference))
            return false;
        for (int band = 0; band < numBands; ++band)
        {
            const auto stereoName = "stereo" + juce::String(band);
            const auto widthName = "width" + juce::String(band);
            if (!node->hasAttribute(stereoName) || !node->hasAttribute(widthName))
                return false;
            const auto stereo = static_cast<float>(node->getDoubleAttribute(stereoName));
            const auto width = static_cast<float>(node->getDoubleAttribute(widthName));
            if (!std::isfinite(stereo) || !std::isfinite(width))
                return false;
            const auto index = static_cast<size_t>(band);
            if (isLearned)
            {
                learned.stereoDb[index] = stereo;
                learned.widthDb[index] = width;
            }
            else
            {
                reference.targetStereoDb[index] = stereo;
                reference.targetWidthDb[index] = width;
            }
        }
        foundLearned = foundLearned || isLearned;
        foundReference = foundReference || isReference;
    }
    learned.isValid = foundLearned;
    return foundLearned && foundReference;
}

OfflineResult runOfflineController(const AudioAnalyzer::SpectralProfile& learned,
                                   const ProfileManager::ReferenceProfile& reference,
                                   float amount, bool releaseLocks, bool relaxedCut,
                                   bool legacy = false)
{
    constexpr int blockSize = 512;
    MatchProcessor mp;
    mp.prepare(48000.0, blockSize, 2);
    MatchProcessorTestAccess::stopControlThread(mp);
    if (relaxedCut)
        MatchProcessorTestAccess::enableRelaxedHighBandCut(mp);
    juce::AudioBuffer<float> buffer(2, blockSize);
    OfflineResult result;
    Bands previous{};
    int stableSteps = 0;
    for (int step = 0; step < 1000; ++step)
    {
        for (int block = 0; block < 4; ++block)
        {
            buffer.clear();
            mp.process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
        }
        if (releaseLocks && step > 0)
            MatchProcessorTestAccess::releaseLocksForExperiment(mp);
        if (legacy)
            MatchProcessorTestAccess::legacyControlStep(mp);
        else
            MatchProcessorTestAccess::controlStep(mp);
        MatchProcessorTestAccess::readAppliedGains(mp, result.gains);
        float maxChange = 0.0f;
        for (size_t band = 0; band < result.gains.size(); ++band)
            maxChange = std::max(maxChange, std::abs(result.gains[band] - previous[band]));
        stableSteps = maxChange < 0.0001f ? stableSteps + 1 : 0;
        previous = result.gains;
        result.updates = step + 1;
        if (stableSteps >= 60 && (legacy || MatchProcessorTestAccess::jointSolverFinished(mp)))
        {
            result.stable = true;
            break;
        }
    }
    MatchProcessorTestAccess::refreshTrackSnapshot(mp, legacy);
    Snapshot snapshot;
    check(mp.copyTrackDiagnosticsSnapshot(snapshot), "offline Track snapshot is readable");
    Bands raw{};
    MatchProcessorTestAccess::response(mp, result.gains, raw, result.response);
    for (size_t band = 0; band < result.gains.size(); ++band)
    {
        const auto& d = snapshot.bands[band];
        result.full[band] = d.fullDifferenceDb;
        result.active[band] = d.activeTargetDb;
        result.caps[band] = d.permanentCapDb;
        result.status[band] = d.status;
        result.blocker[band] = d.blockedByBand;
        result.locked[band] = d.locked;
    }
    return result;
}

OfflineResult runOfflineSolver(const AudioAnalyzer::SpectralProfile& learned,
                               const ProfileManager::ReferenceProfile& reference, float amount)
{
    MatchProcessor mp;
    mp.prepare(48000.0, 64, 2);
    MatchProcessorTestAccess::stopControlThread(mp);
    OfflineResult result;
    Bands target{}, raw{};
    float mean = 0.0f;
    for (size_t band = 0; band < target.size(); ++band)
    {
        target[band] = reference.targetStereoDb[band] - learned.stereoDb[band];
        mean += target[band];
    }
    mean /= numBands;
    for (auto& value : target)
        value = (value - mean) * amount * 0.01f;

    constexpr double smoothPenalty = 0.01;
    const auto objective = [&](const Bands& gains)
    {
        Bands response{}, scratch{};
        MatchProcessorTestAccess::response(mp, gains, scratch, response);
        double cost = 0.0;
        for (size_t band = 0; band < gains.size(); ++band)
        {
            const double error = response[band] - target[band];
            cost += error * error;
            if (band != 0)
            {
                const double change = gains[band] - gains[band - 1];
                cost += smoothPenalty * change * change;
            }
        }
        return cost;
    };
    double cost = objective(result.gains);
    float stepSize = 2.0f;
    for (int iteration = 0; iteration < 200; ++iteration)
    {
        bool improved = false;
        for (size_t band = 0; band < result.gains.size(); ++band)
        {
            const float original = result.gains[band];
            float best = original;
            const float maximum = learned.stereoDb[band] > -60.0f ? 15.0f : 0.0f;
            for (float direction : { -1.0f, 1.0f })
            {
                result.gains[band] = juce::jlimit(-15.0f, maximum, original + direction * stepSize);
                const double candidate = objective(result.gains);
                if (candidate + 1.0e-8 < cost)
                {
                    cost = candidate;
                    best = result.gains[band];
                }
            }
            result.gains[band] = best;
            improved = improved || best != original;
        }
        result.updates = iteration + 1;
        if (!improved)
        {
            stepSize *= 0.5f;
            if (stepSize < 0.002f)
            {
                result.stable = true;
                break;
            }
        }
    }
    MatchProcessorTestAccess::response(mp, result.gains, raw, result.response);
    result.full = target;
    return result;
}

void measureProfileShapedSignal(const AudioAnalyzer::SpectralProfile& learned,
                                const ProfileManager::ReferenceProfile& reference)
{
    constexpr int blockSize = 512;
    constexpr double rate = 48000.0;
    constexpr double twoPi = 2.0 * juce::MathConstants<double>::pi;
    constexpr int fftSize = AudioAnalyzer::fftSize;
    std::array<int, numBands> counts{}, toneBins{};
    std::array<double, numBands> weights{}, cosine{}, sine{}, cosStep{}, sinStep{}, sideRatio{};
    for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
    {
        const auto frequency = static_cast<float>(bin * rate / fftSize);
        int best = 0;
        float distance = std::abs(std::log2(std::max(1.0f, frequency)
            / AudioAnalyzer::getBandCenterFrequency(0)));
        for (int band = 1; band < numBands; ++band)
        {
            const float candidate = std::abs(std::log2(std::max(1.0f, frequency)
                / AudioAnalyzer::getBandCenterFrequency(band)));
            if (candidate < distance) { distance = candidate; best = band; }
        }
        ++counts[static_cast<size_t>(best)];
    }

    double weightSum = 0.0;
    for (int band = 0; band < numBands; ++band)
    {
        const auto i = static_cast<size_t>(band);
        toneBins[i] = juce::roundToInt(AudioAnalyzer::getBandCenterFrequency(band) * fftSize / rate);
        const double phase = band * 1.618033988749895;
        cosine[i] = std::cos(phase);
        sine[i] = std::sin(phase);
        const double increment = twoPi * toneBins[i] / fftSize;
        cosStep[i] = std::cos(increment);
        sinStep[i] = std::sin(increment);
        sideRatio[i] = std::pow(10.0, learned.widthDb[i] / 20.0);
        weights[i] = std::sqrt(static_cast<double>(counts[i]))
            * std::pow(10.0, learned.stereoDb[i] / 20.0)
            / std::sqrt(1.0 + sideRatio[i] * sideRatio[i]);
        weightSum += weights[i] * (1.0 + sideRatio[i]);
    }

    MatchProcessor mp;
    mp.prepare(rate, blockSize, 2);
    MatchProcessorTestAccess::stopControlOnly(mp);
    juce::AudioBuffer<float> buffer(2, blockSize);
    for (int step = 0; step < 150; ++step)
    {
        for (int block = 0; block < 4; ++block)
        {
            buffer.clear();
            mp.process(buffer, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        }
        MatchProcessorTestAccess::controlStep(mp);
    }
    mp.setTonalMeasurementEnabled(true);
    for (int block = 0; block < 480; ++block)
    {
        for (int sample = 0; sample < blockSize; ++sample)
        {
            double mid = 0.0, side = 0.0;
            for (size_t band = 0; band < weights.size(); ++band)
            {
                mid += weights[band] * sine[band];
                side += weights[band] * sideRatio[band] * cosine[band];
                const double nextCosine = cosine[band] * cosStep[band] - sine[band] * sinStep[band];
                sine[band] = sine[band] * cosStep[band] + cosine[band] * sinStep[band];
                cosine[band] = nextCosine;
            }
            const float left = static_cast<float>(0.6 * (mid + side) / weightSum);
            const float right = static_cast<float>(0.6 * (mid - side) / weightSum);
            buffer.setSample(0, sample, left);
            buffer.setSample(1, sample, right);
        }
        mp.process(buffer, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    TonalMeasurement::Snapshot measured;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (mp.copyTonalMeasurement(measured) && measured.ready && measured.elapsedSeconds >= 5.0)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const bool ready = measured.ready && !measured.interrupted && measured.elapsedSeconds >= 5.0;
    check(ready, "profile-shaped synthetic audio measured without queue interruption");
    if (ready)
    {
        Bands inputTarget = learned.stereoDb, outputError{}, predictedOutput{}, raw{}, response{}, gains{};
        float mean = 0.0f;
        for (const float v : inputTarget) mean += v;
        mean /= numBands;
        for (auto& v : inputTarget) v -= mean;
        MatchProcessorTestAccess::readAppliedGains(mp, gains);
        MatchProcessorTestAccess::response(mp, gains, raw, response);
        for (size_t i = 0; i < gains.size(); ++i)
        {
            outputError[i] = measured.outputDb[i] - measured.referenceDb[i];
            predictedOutput[i] = measured.inputDb[i] + response[i];
        }
        float predictedMean = 0.0f;
        for (const float v : predictedOutput) predictedMean += v;
        predictedMean /= numBands;
        double inputSq = 0.0, outputSq = 0.0, modelGapSq = 0.0;
        float inputMax = 0.0f, outputMax = 0.0f;
        std::printf("  measured synthetic Hz IN-source OUT-REF OUT-model\n");
        for (int band = 0; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            const float inputError = measured.inputDb[i] - inputTarget[i];
            const float modelGap = measured.outputDb[i] - (predictedOutput[i] - predictedMean);
            inputSq += inputError * inputError;
            outputSq += outputError[i] * outputError[i];
            modelGapSq += modelGap * modelGap;
            inputMax = std::max(inputMax, std::abs(inputError));
            outputMax = std::max(outputMax, std::abs(outputError[i]));
            std::printf("  %7.1f %7.3f %7.3f %7.3f\n",
                AudioAnalyzer::getBandCenterFrequency(band), inputError, outputError[i], modelGap);
        }
        std::printf("  synthetic frames=%llu time=%.2f input-shape RMS=%.3f max=%.3f; "
                    "OUT-REF RMS=%.3f max=%.3f; OUT-model RMS=%.3f\n",
                    static_cast<unsigned long long>(measured.frames), measured.elapsedSeconds,
                    std::sqrt(inputSq / numBands), inputMax, std::sqrt(outputSq / numBands),
                    outputMax, std::sqrt(modelGapSq / numBands));
    }
    mp.setTonalMeasurementEnabled(false);
}

void jointControlRegression()
{
    std::printf("Joint Track control: convergence, bounds and context changes\n");
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    makeProfiles(learned, reference);
    const auto first = runOfflineController(learned, reference, 100.0f, false, false);
    const auto second = runOfflineController(learned, reference, 100.0f, false, false);
    bool deterministic = first.stable && second.stable;
    for (size_t i = 0; i < first.gains.size(); ++i)
        deterministic = deterministic && first.gains[i] == second.gains[i]
            && first.status[i] != static_cast<int>(MatchProcessor::TrackBandStatus::BlockedByLockedBand)
            && !first.locked[i];
    check(deterministic, "independent runs converge deterministically without Track locks or blocks");

    MatchProcessor smooth;
    smooth.prepare(48000.0, 512, 2);
    MatchProcessorTestAccess::stopControlThread(smooth);
    juce::AudioBuffer<float> initial(2, 512), shortBlock(2, 64);
    initial.clear();
    shortBlock.clear();
    smooth.process(initial, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
    MatchProcessorTestAccess::controlStep(smooth);
    int largest = 0;
    for (int i = 1; i < numBands; ++i)
        if (std::abs(MatchProcessorTestAccess::targetGain(smooth, i))
            > std::abs(MatchProcessorTestAccess::targetGain(smooth, largest)))
            largest = i;
    const float requested = MatchProcessorTestAccess::targetGain(smooth, largest);
    smooth.process(shortBlock, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
    Bands initialApplied{};
    MatchProcessorTestAccess::readAppliedGains(smooth, initialApplied);
    const float applied = initialApplied[static_cast<size_t>(largest)];
    check(std::abs(requested) > 0.1f && applied * requested > 0.0f
          && std::abs(applied) < std::abs(requested),
          "audio-thread filter gains move smoothly toward published targets");

    MatchProcessor mp;
    mp.prepare(48000.0, 512, 2);
    MatchProcessorTestAccess::stopControlThread(mp);
    juce::AudioBuffer<float> buffer(2, 512);
    double maxSweepMs = 0.0, sumSweepMs = 0.0;
    int sweepCount = 0;
    const auto settle = [&](float amount, int profile)
    {
        int stable = 0;
        Bands prior{};
        for (int step = 0; step < 1000; ++step)
        {
            for (int block = 0; block < 4; ++block)
            {
                buffer.clear();
                mp.process(buffer, learned, reference, amount, 0.0f, 0.0f, false, profile, false);
            }
            const auto start = std::chrono::steady_clock::now();
            MatchProcessorTestAccess::controlStep(mp);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            maxSweepMs = std::max(maxSweepMs, ms);
            sumSweepMs += ms;
            ++sweepCount;
            Bands now{};
            MatchProcessorTestAccess::readAppliedGains(mp, now);
            float change = 0.0f;
            for (size_t i = 0; i < now.size(); ++i)
                change = std::max(change, std::abs(now[i] - prior[i]));
            stable = change < 0.0001f ? stable + 1 : 0;
            prior = now;
            if (stable >= 60 && MatchProcessorTestAccess::jointSolverFinished(mp))
                return true;
        }
        return false;
    };

    check(settle(100.0f, 0), "initial profile converges");
    Snapshot before{}, after{};
    const bool readBefore = mp.copyTrackDiagnosticsSnapshot(before);
    for (size_t i = 0; i < reference.targetStereoDb.size(); ++i)
        reference.targetStereoDb[i] = -40.0f - reference.targetStereoDb[i];
    check(settle(100.0f, 1), "changed profile converges");
    const bool readAfter = mp.copyTrackDiagnosticsSnapshot(after);
    check(readBefore && readAfter && before.epoch != after.epoch
          && before.bands[0].amountTargetDb > 1.0f && after.bands[0].amountTargetDb < -1.0f,
          "profile change publishes a new epoch and reversed target");
    check(settle(0.0f, 1), "Match movement to zero converges");
    Bands gains{};
    MatchProcessorTestAccess::readAppliedGains(mp, gains);
    float maxNeutral = 0.0f;
    for (float gain : gains)
        maxNeutral = std::max(maxNeutral, std::abs(gain));
    check(maxNeutral < 0.05f, "zero Match returns all applied filter gains near zero");

    learned.stereoDb[9] = -70.0f;
    for (size_t i = 0; i < reference.targetStereoDb.size(); ++i)
        reference.targetStereoDb[i] = (i % 2 == 0 ? 80.0f : -80.0f);
    reference.targetStereoDb[9] = 100.0f;
    check(settle(100.0f, 2), "large bounded target converges");
    MatchProcessorTestAccess::readAppliedGains(mp, gains);
    bool withinBounds = true;
    bool hitsBound = false;
    for (float gain : gains)
    {
        withinBounds = withinBounds && std::isfinite(gain) && gain >= -15.001f && gain <= 15.001f;
        hitsBound = hitsBound || std::abs(gain) >= 14.99f;
    }
    check(withinBounds && hitsBound, "large requests remain in +/-15 dB and reach a gain limit");
    check(gains[9] <= 0.001f && MatchProcessorTestAccess::targetGain(mp, 9) <= 0.0f,
          "silent band's filter is not boosted");
    std::printf("  control call timing: mean=%.3f ms max=%.3f ms across %d calls (offline, not host CPU)\n",
                sumSweepMs / sweepCount, maxSweepMs, sweepCount);
}

void resetRebuildsCachedCoefficients()
{
    std::printf("Reset rebuilds previously non-neutral filter coefficients\n");
    auto resetProcessor = std::make_unique<MatchProcessor>();
    auto freshProcessor = std::make_unique<MatchProcessor>();
    resetProcessor->prepare(48000.0, 512, 2);
    freshProcessor->prepare(48000.0, 512, 2);
    MatchProcessorTestAccess::stopControlOnly(*resetProcessor);
    MatchProcessorTestAccess::stopControlOnly(*freshProcessor);
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    makeProfiles(learned, reference);
    juce::AudioBuffer<float> processed(2, 512), fresh(2, 512);
    processed.clear();
    resetProcessor->process(processed, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
    Bands gains{};
    gains[10] = 9.0f;
    MatchProcessorTestAccess::publishBenchmarkTarget(*resetProcessor, gains);
    for (int i = 0; i < 128; ++i)
    {
        processed.clear();
        resetProcessor->process(processed, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
    }
    Bands applied{};
    MatchProcessorTestAccess::readAppliedGains(*resetProcessor, applied);
    check(applied[10] > 8.9f, "non-neutral filter is active before reset");
    resetProcessor->reset();
    std::mt19937 rng(808);
    bool identical = true;
    for (int block = 0; block < 4; ++block)
    {
        fillNoise(processed, rng);
        for (int channel = 0; channel < 2; ++channel)
            fresh.copyFrom(channel, 0, processed, channel, 0, 512);
        resetProcessor->process(processed, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        freshProcessor->process(fresh, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        for (int channel = 0; channel < 2; ++channel)
            for (int sample = 0; sample < 512; ++sample)
                identical = identical && processed.getSample(channel, sample) == fresh.getSample(channel, sample);
    }
    check(identical, "first blocks after reset match fresh neutral filters sample-for-sample");
}

void controlSleepsAndReactsToNewAmount()
{
    std::printf("Control thread idles and observes new context without audio-thread wake locks\n");
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(48000.0, 512, 2);
    AudioAnalyzer::SpectralProfile learned;
    learned.isValid = true;
    learned.stereoDb.fill(-20.0f);
    ProfileManager::ReferenceProfile reference;
    reference.targetStereoDb.fill(-20.0f);
    juce::AudioBuffer<float> buffer(2, 512);
    buffer.clear();
    mp->process(buffer, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    Snapshot settled{}, idle{}, changed{};
    bool settledRead = mp->copyTrackDiagnosticsSnapshot(settled);
    bool idleRead = false;
    const auto settleDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    do
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(240));
        idleRead = mp->copyTrackDiagnosticsSnapshot(idle);
        if (settledRead && idleRead && settled.update > 0 && settled.update == idle.update) break;
        settled = idle;
        settledRead = idleRead;
    } while (std::chrono::steady_clock::now() < settleDeadline);
    check(settledRead && idleRead && settled.update > 0 && settled.update == idle.update,
          "converged controller stops publishing unchanged snapshots");
    buffer.clear();
    mp->process(buffer, learned, reference, 50.0f, 0.0f, 0.0f, false, 0, false);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool seen = false;
    do
    {
        seen = mp->copyTrackDiagnosticsSnapshot(changed)
            && changed.revision != idle.revision && changed.matchAmountPct == 50.0f;
        if (!seen) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (!seen && std::chrono::steady_clock::now() < deadline);
    check(seen, "new Match amount wakes via bounded polling and publishes the new revision");
}

void suppliedProfilesOfflineComparison()
{
    const char* path = std::getenv("BALANCER_TRACK_PROFILE_XML");
    if (path == nullptr || *path == '\0')
    {
        std::printf("Offline profile comparison skipped: set BALANCER_TRACK_PROFILE_XML\n");
        return;
    }
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    const bool loaded = loadOfflineProfiles(path, learned, reference);
    check(loaded, "supplied XML contains both complete finite user profiles");
    if (!loaded)
        return;

    Bands ideal{};
    float idealMean = 0.0f;
    for (size_t band = 0; band < ideal.size(); ++band)
    {
        ideal[band] = reference.targetStereoDb[band] - learned.stereoDb[band];
        idealMean += ideal[band];
    }
    idealMean /= numBands;
    for (auto& value : ideal)
        value -= idealMean;

    std::printf("Offline profile comparison: source=vaaran trrack; reference=THrone Drums; 48 kHz\n");
    for (float amount : { 25.0f, 50.0f, 75.0f, 100.0f })
    {
        auto current = runOfflineController(learned, reference, amount, false, false);
        auto legacy = runOfflineController(learned, reference, amount, false, false, true);
        auto solver = runOfflineSolver(learned, reference, amount);
        Bands target = ideal;
        for (auto& value : target)
            value *= amount * 0.01f;
        const auto currentStats = offlineStats(current.response, target, current.gains);
        const auto legacyStats = offlineStats(legacy.response, target, legacy.gains);
        const auto solverStats = offlineStats(solver.response, target, solver.gains);
        double legacyHighSquared = 0.0, currentHighSquared = 0.0;
        float legacyHighMax = 0.0f, currentHighMax = 0.0f;
        for (size_t band = 22; band < target.size(); ++band)
        {
            const float le = legacy.response[band] - target[band];
            const float ce = current.response[band] - target[band];
            legacyHighSquared += le * le;
            currentHighSquared += ce * ce;
            legacyHighMax = std::max(legacyHighMax, std::abs(le));
            currentHighMax = std::max(currentHighMax, std::abs(ce));
        }
        std::printf("  %3.0f%% legacy rms=%.3f max=%.3f rough=%.3f; current rms=%.3f max=%.3f rough=%.3f passes=%d stable=%d; "
                    "solver rms=%.3f max=%.3f rough=%.3f passes=%d stable=%d\n",
                    amount, legacyStats.rms, legacyStats.maxAbs, legacyStats.roughness,
                    currentStats.rms, currentStats.maxAbs, currentStats.roughness,
                    current.updates, current.stable, solverStats.rms, solverStats.maxAbs,
                    solverStats.roughness, solver.updates, solver.stable);
        std::printf("         2.7k-18k legacy rms=%.3f max=%.3f; current rms=%.3f max=%.3f\n",
                    std::sqrt(legacyHighSquared / 10.0), legacyHighMax,
                    std::sqrt(currentHighSquared / 10.0), currentHighMax);
        check(current.stable && solver.stable && std::isfinite(currentStats.rms)
              && std::isfinite(solverStats.rms), "offline controller and solver settle with finite error");
        std::printf("  per-band ideal error (Hz current solver)\n");
        for (int band = 0; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            std::printf("  %7.1f %7.3f %7.3f\n", AudioAnalyzer::getBandCenterFrequency(band),
                        current.response[i] - target[i], solver.response[i] - target[i]);
        }
        if (amount == 100.0f)
        {
            double tolSq = 0.0, rawResidualSq = 0.0;
            int blocked = 0, locked = 0, gainLimited = 0, inactive = 0, bestFit = 0;
            std::printf("  band Hz FULL ACT RESP CAP LOCK STATUS BLK RESP-FULL RESP-IDEAL\n");
            for (int band = 0; band < numBands; ++band)
            {
                const auto i = static_cast<size_t>(band);
                const float toleranceBias = current.full[i] - ideal[i];
                const float residual = current.response[i] - current.full[i];
                tolSq += toleranceBias * toleranceBias;
                rawResidualSq += residual * residual;
                blocked += current.status[i] == static_cast<int>(MatchProcessor::TrackBandStatus::BlockedByLockedBand);
                locked += current.locked[i];
                gainLimited += std::abs(current.gains[i]) >= 14.99f;
                inactive += learned.stereoDb[i] <= -60.0f;
                bestFit += current.status[i] == static_cast<int>(MatchProcessor::TrackBandStatus::BestFit);
                std::printf("  %2d %7.1f %7.3f %7.3f %7.3f %7.3f %d %d %2d %7.3f %7.3f\n",
                    band, AudioAnalyzer::getBandCenterFrequency(band), current.full[i], current.active[i],
                    current.response[i], current.caps[i], current.locked[i] ? 1 : 0,
                    current.status[i], current.blocker[i], residual, current.response[i] - ideal[i]);
            }
            std::printf("  full-target error rms=%.3f; tolerance-vs-ideal rms=%.3f; blocked=%d locked=%d gain-limit=%d silent=%d\n",
                        std::sqrt(rawResidualSq / numBands), std::sqrt(tolSq / numBands),
                        blocked, locked, gainLimited, inactive);
            check(currentStats.rms < legacyStats.rms && currentStats.roughness < solverStats.roughness
                  && blocked == 0 && locked == 0 && bestFit > 0,
                  "joint fit improves error, reduces prototype roughness, and reports residual without locks");
            const auto noLocks = runOfflineController(learned, reference, amount, true, false, true);
            const auto moreCut = runOfflineController(learned, reference, amount, false, true, true);
            const auto noLockStats = offlineStats(noLocks.response, ideal, noLocks.gains);
            const auto moreCutStats = offlineStats(moreCut.response, ideal, moreCut.gains);
            std::printf("  counterfactual forced-unlock rms=%.3f max=%.3f stable=%d; "
                        "test-cut rms=%.3f max=%.3f stable=%d\n",
                        noLockStats.rms, noLockStats.maxAbs, noLocks.stable,
                        moreCutStats.rms, moreCutStats.maxAbs, moreCut.stable);
        }
    }
    measureProfileShapedSignal(learned, reference);
}

void measuredSignalFollowsTonalFiltersWithoutChangingAudio()
{
    std::printf("Measured signal is captured after tonal EQ without changing audio\n");
    MatchProcessor measured, baseline;
    measured.prepare(48000.0, 512, 2);
    baseline.prepare(48000.0, 512, 2);
    measured.setTonalMeasurementEnabled(true);

    AudioAnalyzer::SpectralProfile learned;
    learned.isValid = true;
    ProfileManager::ReferenceProfile reference;
    constexpr int boostedBand = 18;
    reference.targetStereoDb[boostedBand] = 8.0f;
    juce::AudioBuffer<float> input(2, 512), comparison(2, 512);
    std::mt19937 rng(193);
    bool identical = true;
    for (int block = 0; block < 256; ++block)
    {
        fillNoise(input, rng);
        for (int channel = 0; channel < 2; ++channel)
            comparison.copyFrom(channel, 0, input, channel, 0, 512);
        measured.process(input, learned, reference, 100.0f, 0.0f, 0.0f, true, 0);
        baseline.process(comparison, learned, reference, 100.0f, 0.0f, 0.0f, true, 0);
        for (int channel = 0; channel < 2; ++channel)
            for (int sample = 0; sample < 512; ++sample)
                identical = identical && input.getSample(channel, sample) == comparison.getSample(channel, sample);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    TonalMeasurement::Snapshot result;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (measured.copyTonalMeasurement(result) && result.ready)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const float transfer = result.outputDb[boostedBand] - result.inputDb[boostedBand];
    check(result.ready && transfer > 1.0f, "captured OUT reflects the boosted tonal filter");
    check(identical, "enabling measurement does not change any output sample");
    measured.setTonalMeasurementEnabled(false);
}

struct ShortTermBandStats
{
    float p50 = 0.0f, p90 = 0.0f, p99 = 0.0f;
};

std::array<ShortTermBandStats, numBands> shortTermStats(const juce::AudioBuffer<float>& audio,
                                                       double rate, int& accepted)
{
    constexpr int order = 12, size = 1 << order, hop = size / 2;
    juce::dsp::FFT fft(order);
    juce::dsp::WindowingFunction<float> window(size, juce::dsp::WindowingFunction<float>::hann, false);
    std::array<int, size / 2> mapping{};
    std::array<int, numBands> counts{};
    for (int bin = 1; bin < size / 2; ++bin)
    {
        const float frequency = static_cast<float>(bin * rate / size);
        int best = 0;
        float distance = std::numeric_limits<float>::max();
        for (int band = 0; band < numBands; ++band)
        {
            const float d = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
            if (d < distance) { distance = d; best = band; }
        }
        mapping[static_cast<size_t>(bin)] = best;
        ++counts[static_cast<size_t>(best)];
    }

    double totalPower = 0.0;
    for (int i = 0; i < audio.getNumSamples(); ++i)
    {
        const double left = audio.getSample(0, i), right = audio.getSample(1, i);
        totalPower += (left * left + right * right) * 0.5;
    }
    const double levelDb = 10.0 * std::log10(std::max(1.0e-20,
        totalPower / static_cast<double>(audio.getNumSamples())));
    std::array<std::vector<float>, numBands> values;
    std::array<float, size * 2> mid{}, side{};
    accepted = 0;
    for (int start = 0; start + size <= audio.getNumSamples(); start += hop)
    {
        double energy = 0.0;
        for (int i = 0; i < size; ++i)
        {
            const float left = audio.getSample(0, start + i), right = audio.getSample(1, start + i);
            mid[static_cast<size_t>(i)] = 0.5f * (left + right);
            side[static_cast<size_t>(i)] = 0.5f * (left - right);
            energy += 0.5 * (left * left + right * right);
        }
        if (energy / size < 3.16e-7)
            continue;
        ++accepted;
        std::fill(mid.begin() + size, mid.end(), 0.0f);
        std::fill(side.begin() + size, side.end(), 0.0f);
        window.multiplyWithWindowingTable(mid.data(), size);
        window.multiplyWithWindowingTable(side.data(), size);
        fft.performRealOnlyForwardTransform(mid.data(), true);
        fft.performRealOnlyForwardTransform(side.data(), true);
        std::array<double, numBands> power{};
        for (int bin = 1; bin < size / 2; ++bin)
        {
            const auto i = static_cast<size_t>(2 * bin);
            power[static_cast<size_t>(mapping[static_cast<size_t>(bin)])] +=
                static_cast<double>(mid[i] * mid[i] + mid[i + 1] * mid[i + 1]
                                    + side[i] * side[i] + side[i + 1] * side[i + 1]);
        }
        for (int band = 22; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            const double p = power[i] / (static_cast<double>(counts[i]) * size * size);
            values[i].push_back(static_cast<float>(10.0 * std::log10(std::max(1.0e-20, p)) - levelDb));
        }
    }
    std::array<ShortTermBandStats, numBands> result{};
    for (int band = 22; band < numBands; ++band)
    {
        auto& v = values[static_cast<size_t>(band)];
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        const auto percentile = [&](double q)
        {
            const double pos = q * static_cast<double>(v.size() - 1);
            const auto lo = static_cast<size_t>(pos);
            const auto hi = std::min(lo + 1, v.size() - 1);
            return static_cast<float>(v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo)));
        };
        result[static_cast<size_t>(band)] = { percentile(0.5), percentile(0.9), percentile(0.99) };
    }
    return result;
}

struct DiagnosticSpectra
{
    std::vector<int> mapping;
    std::vector<double> firstPower, wholePower;
    int firstFrames = 0, wholeFrames = 0;
};

DiagnosticSpectra collectDiagnosticSpectra(const juce::AudioBuffer<float>& audio, double rate)
{
    constexpr int size = AudioAnalyzer::fftSize, bins = AudioAnalyzer::numBins;
    juce::dsp::FFT fft(AudioAnalyzer::fftOrder);
    juce::dsp::WindowingFunction<float> window(size, juce::dsp::WindowingFunction<float>::hann, false);
    DiagnosticSpectra result;
    result.mapping.resize(bins);
    result.firstPower.resize(bins);
    result.wholePower.resize(bins);
    std::vector<float> mid(size * 2), side(size * 2);
    for (int bin = 1; bin < bins; ++bin)
    {
        const float frequency = static_cast<float>(bin * rate / size);
        float distance = std::numeric_limits<float>::max();
        for (int band = 0; band < numBands; ++band)
        {
            const float d = std::abs(std::log2(std::max(1.0f, frequency)
                / AudioAnalyzer::getBandCenterFrequency(band)));
            if (d < distance) { distance = d; result.mapping[static_cast<size_t>(bin)] = band; }
        }
    }
    for (int start = 0; start + size <= audio.getNumSamples(); start += AudioAnalyzer::hopSize)
    {
        double energy = 0.0;
        for (int i = 0; i < size; ++i)
        {
            const float left = audio.getSample(0, start + i), right = audio.getSample(1, start + i);
            mid[static_cast<size_t>(i)] = 0.5f * (left + right);
            side[static_cast<size_t>(i)] = 0.5f * (left - right);
            energy += static_cast<double>(mid[static_cast<size_t>(i)] * mid[static_cast<size_t>(i)]
                + side[static_cast<size_t>(i)] * side[static_cast<size_t>(i)]);
        }
        if (energy / size < 3.16e-7) continue;
        const bool first = start + size <= static_cast<int>(rate * 5.0);
        ++result.wholeFrames;
        result.firstFrames += first;
        std::fill(mid.begin() + size, mid.end(), 0.0f);
        std::fill(side.begin() + size, side.end(), 0.0f);
        window.multiplyWithWindowingTable(mid.data(), size);
        window.multiplyWithWindowingTable(side.data(), size);
        fft.performRealOnlyForwardTransform(mid.data(), true);
        fft.performRealOnlyForwardTransform(side.data(), true);
        for (int bin = 1; bin < bins; ++bin)
        {
            const auto j = static_cast<size_t>(bin * 2);
            const double power = static_cast<double>(mid[j] * mid[j] + mid[j + 1] * mid[j + 1]
                + side[j] * side[j] + side[j + 1] * side[j + 1]);
            result.wholePower[static_cast<size_t>(bin)] += power;
            if (first) result.firstPower[static_cast<size_t>(bin)] += power;
        }
    }
    return result;
}

void compareRealBinWeights(MatchProcessor& model, const Bands& gains,
                           const DiagnosticSpectra& spectra, const TonalMeasurement::Snapshot& measured)
{
    Bands transfer{};
    for (size_t i = 0; i < transfer.size(); ++i)
        transfer[i] = measured.outputDb[i] - measured.inputDb[i];
    std::printf("BINMODEL 32768 Hann frames learn=%d whole=%d (oracle not available to production)\n",
                spectra.firstFrames, spectra.wholeFrames);
    check(MatchProcessorTestAccess::compareBinWeightedResponses(
              model, gains, spectra.firstPower, spectra.wholePower, spectra.mapping, transfer),
          "real Learn-bin energy predicts measured top-band transfer more accurately than band centers");
}

void compactSpectrumSyntheticCases()
{
    std::printf("Compact energy representation: adversarial spectra and sample rates\n");
    bool allAccurate = true;
    for (const double rate : { 40000.0, 44100.0, 48000.0, 88200.0, 96000.0, 192000.0, 384000.0 })
    {
        MatchProcessor model;
        model.prepare(rate, 512, 2);
        MatchProcessorTestAccess::stopControlOnly(model);
        std::vector<int> mapping(AudioAnalyzer::numBins);
        std::array<int, numBands> first{}, last{};
        first.fill(AudioAnalyzer::numBins);
        for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
        {
            const float frequency = static_cast<float>(bin * rate / AudioAnalyzer::fftSize);
            float distance = std::numeric_limits<float>::max();
            for (int band = 0; band < numBands; ++band)
            {
                const float d = std::abs(std::log2(std::max(1.0f, frequency)
                    / AudioAnalyzer::getBandCenterFrequency(band)));
                if (d < distance) { distance = d; mapping[static_cast<size_t>(bin)] = band; }
            }
            const auto band = static_cast<size_t>(mapping[static_cast<size_t>(bin)]);
            first[band] = std::min(first[band], bin);
            last[band] = bin;
        }
        int missingBands = 0;
        for (int band = 0; band < numBands; ++band)
            missingBands += first[static_cast<size_t>(band)] > last[static_cast<size_t>(band)];
        if (missingBands != 0)
        {
            std::vector<double> power(AudioAnalyzer::numBins, 1.0);
            const auto nodes = MatchProcessorTestAccess::makeCompactNodes(power, mapping, compactGroups);
            std::printf("COMPACT_SYNTH rate=%.0f missing-bands=%d unsupported-fallback=%d\n",
                        rate, missingBands, nodes.empty());
            allAccurate = allAccurate && nodes.empty();
            continue;
        }
        float rateMax = 0.0f;
        int worstBand = 0;
        std::mt19937 rng(173);
        for (int spectrum = 0; spectrum < 2; ++spectrum)
        {
            std::vector<double> power(AudioAnalyzer::numBins, spectrum == 0 ? 1.0 : 1.0e-12);
            if (spectrum == 1)
                for (int band = 0; band < numBands; ++band)
                    for (int group = 0; group < compactGroups; ++group)
                    {
                        const int count = last[static_cast<size_t>(band)] - first[static_cast<size_t>(band)] + 1;
                        const int lo = first[static_cast<size_t>(band)]
                            + (group * count + compactGroups - 1) / compactGroups;
                        const int hi = first[static_cast<size_t>(band)]
                            + ((group + 1) * count + compactGroups - 1) / compactGroups - 1;
                        if (lo <= hi && lo < AudioAnalyzer::numBins)
                        {
                            power[static_cast<size_t>(lo)] = 1.0;
                            power[static_cast<size_t>(hi)] = 1.0;
                        }
                    }
            const auto nodes = MatchProcessorTestAccess::makeCompactNodes(power, mapping, compactGroups);
            if (nodes.empty()) { allAccurate = false; continue; }
            for (int trial = 0; trial < 5; ++trial)
            {
                Bands gains{};
                for (size_t band = 0; band < gains.size(); ++band)
                    gains[band] = trial == 0 ? (band % 2 == 0 ? -15.0f : 15.0f)
                        : static_cast<float>(static_cast<int>(rng() % 301) - 150) / 10.0f;
                const auto compact = MatchProcessorTestAccess::compactResponse(model, gains, nodes);
                const auto exact = MatchProcessorTestAccess::exactBinResponse(model, gains, power, mapping);
                for (size_t band = 0; band < gains.size(); ++band)
                    if (const float error = std::abs(compact[band] - exact[band]); error > rateMax)
                    {
                        rateMax = error;
                        worstBand = static_cast<int>(band);
                    }
            }
        }
        std::printf("COMPACT_SYNTH groups=%d rate=%.0f max-abs-approx=%.4f dB band=%d\n",
                    compactGroups, rate, rateMax, worstBand);
        allAccurate = allAccurate && rateMax < 0.1f;
    }
    check(allAccurate, "compact approximation remains within 0.1 dB for synthetic stress cases");
}

bool renderWithFixedGains(const juce::AudioBuffer<float>& input, double rate,
                          const AudioAnalyzer::SpectralProfile& learned,
                          const ProfileManager::ReferenceProfile& reference, float amount,
                          const Bands& gains, TonalMeasurement::Snapshot& snapshot)
{
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(rate, 512, 2);
    MatchProcessorTestAccess::stopControlOnly(*mp);
    juce::AudioBuffer<float> block(2, 512);
    block.clear();
    mp->process(block, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
    MatchProcessorTestAccess::publishBenchmarkTarget(*mp, gains);
    for (int i = 0; i < 256; ++i)
    {
        block.clear();
        mp->process(block, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
    }
    Bands applied{};
    MatchProcessorTestAccess::readAppliedGains(*mp, applied);
    for (size_t i = 0; i < gains.size(); ++i)
        if (std::abs(applied[i] - gains[i]) > 0.001f) return false;
    mp->setTonalMeasurementEnabled(true);
    bool captured = true;
    for (int offset = 0; offset < input.getNumSamples(); offset += 512)
    {
        const int count = std::min(512, input.getNumSamples() - offset);
        block.setSize(2, count, false, false, true);
        for (int channel = 0; channel < 2; ++channel)
            block.copyFrom(channel, 0, input, channel, offset, count);
        mp->process(block, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
        if (((offset / 512) % 8 == 7) || offset + count == input.getNumSamples())
        {
            const double expected = static_cast<double>((offset + count) / 256 * 256) / rate;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline)
            {
                mp->copyTonalMeasurement(snapshot);
                if (snapshot.elapsedSeconds + 1.0e-8 >= expected) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (snapshot.elapsedSeconds + 1.0e-8 < expected || snapshot.interrupted)
            {
                captured = false;
                break;
            }
        }
    }
    mp->setTonalMeasurementEnabled(false);
    return captured && snapshot.ready && !snapshot.interrupted;
}

void compactExperiment(MatchProcessor& model, const juce::AudioBuffer<float>& input, double rate,
                       const AudioAnalyzer::SpectralProfile& firstLearn,
                       const AudioAnalyzer::SpectralProfile& wholeLearn,
                       const ProfileManager::ReferenceProfile& reference,
                       const DiagnosticSpectra& spectra)
{
    for (int source = 0; source < 2; ++source)
    {
        const auto& learn = source == 0 ? firstLearn : wholeLearn;
        const auto& weights = source == 0 ? spectra.firstPower : spectra.wholePower;
        const auto nodes = MatchProcessorTestAccess::makeCompactNodes(weights, spectra.mapping, compactGroups);
        check(!nodes.empty(), "compact spectrum has usable nodes for every band");
        if (nodes.empty()) return;
        for (int amountIndex = 0; amountIndex < 3; ++amountIndex)
        {
            const float amount = 50.0f + 25.0f * amountIndex;
            Bands target{};
            float mean = 0.0f;
            for (size_t i = 0; i < target.size(); ++i)
            {
                target[i] = reference.targetStereoDb[i] - learn.stereoDb[i];
                mean += target[i];
            }
            mean /= numBands;
            for (auto& value : target) value = (value - mean) * amount * 0.01f;
            double p99Ms = 0.0;
            int sweeps = 0;
#if JUCE_WINDOWS
            FILETIME creation{}, exit{}, kernelBefore{}, userBefore{}, kernelAfter{}, userAfter{};
            const bool haveCpuStart = GetThreadTimes(GetCurrentThread(), &creation, &exit, &kernelBefore, &userBefore) != 0;
#endif
            const auto gains = MatchProcessorTestAccess::solveCompact(model, target, learn.stereoDb,
                                                                       nodes, p99Ms, sweeps);
#if JUCE_WINDOWS
            const bool haveCpuEnd = GetThreadTimes(GetCurrentThread(), &creation, &exit, &kernelAfter, &userAfter) != 0;
            const auto timeValue = [](FILETIME t) { return (static_cast<uint64_t>(t.dwHighDateTime) << 32)
                                                        | static_cast<uint64_t>(t.dwLowDateTime); };
            const double cpuMs = haveCpuStart && haveCpuEnd
                ? (timeValue(kernelAfter) - timeValue(kernelBefore) + timeValue(userAfter) - timeValue(userBefore)) * 0.0001
                : -1.0;
#else
            const double cpuMs = -1.0;
#endif
            const auto approx = MatchProcessorTestAccess::compactResponse(model, gains, nodes);
            const auto exact = MatchProcessorTestAccess::exactBinResponse(model, gains, weights, spectra.mapping);
            float approximationMax = 0.0f;
            double approximationSq = 0.0, roughSq = 0.0;
            float roughMax = 0.0f, maxGain = 0.0f;
            for (size_t i = 0; i < gains.size(); ++i)
            {
                const float delta = approx[i] - exact[i];
                approximationMax = std::max(approximationMax, std::abs(delta));
                approximationSq += delta * delta;
                maxGain = std::max(maxGain, std::abs(gains[i]));
                if (i > 0)
                {
                    const float difference = gains[i] - gains[i - 1];
                    roughSq += difference * difference;
                    roughMax = std::max(roughMax, std::abs(difference));
                }
            }
            TonalMeasurement::Snapshot output;
            const bool captured = renderWithFixedGains(input, rate, learn, reference, amount, gains, output);
            check(captured, "compact test-only solver renders the real WAV without measurement gaps");
            if (!captured) continue;
            double fullSq = 0.0, topSq = 0.0;
            float fullMax = 0.0f, topMax = 0.0f;
            for (size_t i = 0; i < gains.size(); ++i)
            {
                const float error = output.outputDb[i] - output.referenceDb[i];
                fullSq += error * error;
                fullMax = std::max(fullMax, std::abs(error));
                if (i >= 22) { topSq += error * error; topMax = std::max(topMax, std::abs(error)); }
            }
            std::printf("COMPACT %s %.0f%% nodes=%zu sweeps=%d p99-wall-ms=%.3f thread-cpu-ms=%.3f exact-rms/max=%.4f/%.4f "
                        "OUT-REF full=%.3f/%.3f top=%.3f/%.3f rough=%.3f/%.3f maxgain=%.3f\n",
                        source == 0 ? "first5" : "whole14", amount, nodes.size(), sweeps, p99Ms, cpuMs,
                        std::sqrt(approximationSq / numBands), approximationMax,
                        std::sqrt(fullSq / numBands), fullMax, std::sqrt(topSq / 10.0), topMax,
                        std::sqrt(roughSq / (numBands - 1)), roughMax, maxGain);
            check(sweeps < 1000 && approximationMax < 0.1f,
                  "compact test-only solver converges and approximates exact bin integration within 0.1 dB");
            const auto baseline = runOfflineController(learn, reference, amount, false, false);
            TonalMeasurement::Snapshot baselineOutput;
            const bool baselineCaptured = baseline.stable
                && renderWithFixedGains(input, rate, learn, reference, amount, baseline.gains, baselineOutput);
            check(baselineCaptured, "baseline production controller renders real WAV with the same Learn profile");
            if (baselineCaptured)
            {
                double baselineFull = 0.0, baselineTop = 0.0, baselineRough = 0.0;
                float baselineFullMax = 0.0f, baselineTopMax = 0.0f, baselineRoughMax = 0.0f;
                for (size_t i = 0; i < baseline.gains.size(); ++i)
                {
                    const float error = baselineOutput.outputDb[i] - baselineOutput.referenceDb[i];
                    baselineFull += error * error;
                    baselineFullMax = std::max(baselineFullMax, std::abs(error));
                    if (i >= 22) { baselineTop += error * error; baselineTopMax = std::max(baselineTopMax, std::abs(error)); }
                    if (i > 0)
                    {
                        const float difference = baseline.gains[i] - baseline.gains[i - 1];
                        baselineRough += difference * difference;
                        baselineRoughMax = std::max(baselineRoughMax, std::abs(difference));
                    }
                }
                std::printf("COMPACT_BASE %s %.0f%% OUT-REF full=%.3f/%.3f top=%.3f/%.3f rough=%.3f/%.3f\n",
                            source == 0 ? "first5" : "whole14", amount, std::sqrt(baselineFull / numBands),
                            baselineFullMax, std::sqrt(baselineTop / 10.0), baselineTopMax,
                            std::sqrt(baselineRough / (numBands - 1)), baselineRoughMax);
                if (amountIndex == 2)
                    for (int band = 27; band < numBands; ++band)
                    {
                        const auto i = static_cast<size_t>(band);
                        std::printf("COMPACT_BAND %s %.0f base=%+.3f compact=%+.3f\n",
                                    source == 0 ? "first5" : "whole14",
                                    AudioAnalyzer::getBandCenterFrequency(band),
                                    baselineOutput.outputDb[i] - baselineOutput.referenceDb[i],
                                    output.outputDb[i] - output.referenceDb[i]);
                    }
            }
        }
    }
}

void compareRealWavControllers()
{
    const char* sourcePath = std::getenv("BALANCER_TRACK_WAV");
    const char* referencePath = std::getenv("BALANCER_REFERENCE_WAV");
    if (sourcePath == nullptr && referencePath == nullptr)
    {
        std::printf("Real WAV comparison skipped: set BALANCER_TRACK_WAV and BALANCER_REFERENCE_WAV\n");
        return;
    }
    if (sourcePath == nullptr || referencePath == nullptr)
    {
        check(false, "both real WAV paths must be specified");
        return;
    }

    juce::File sourceFile(juce::String::fromUTF8(sourcePath));
    juce::File referenceFile(juce::String::fromUTF8(referencePath));
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> source(formats.createReaderFor(sourceFile));
    std::unique_ptr<juce::AudioFormatReader> refReader(formats.createReaderFor(referenceFile));
    if (source == nullptr || refReader == nullptr || source->numChannels != 2
        || source->lengthInSamples < static_cast<juce::int64>(source->sampleRate * 5.0)
        || source->lengthInSamples > std::numeric_limits<int>::max())
    {
        check(false, "real WAVs are readable and source has two channels and five seconds");
        return;
    }
    const int total = static_cast<int>(source->lengthInSamples);
    const double rate = source->sampleRate;
    juce::AudioBuffer<float> decoded(2, total);
    if (!source->read(&decoded, 0, total, 0, true, true))
    {
        check(false, "read the complete source WAV");
        return;
    }

    juce::Array<juce::File> profileFiles;
    profileFiles.add(sourceFile);
    profileFiles.add(referenceFile);
    const auto profiles = ProfileAnalyzer::analyzeFiles(profileFiles);
    if (!profiles.isValid || profiles.tracks.size() != 2
        || !profiles.tracks[0].isValid || !profiles.tracks[1].isValid)
    {
        check(false, "analyze both real WAV profiles");
        return;
    }
    auto analyzer = std::make_unique<AudioAnalyzer>();
    analyzer->prepare(rate, 512, 2);
    analyzer->startLearn();
    juce::AudioBuffer<float> learnBlock(2, 512);
    for (int offset = 0; offset + 512 <= total && !analyzer->hasLearnedProfile(); offset += 512)
    {
        for (int channel = 0; channel < 2; ++channel)
            learnBlock.copyFrom(channel, 0, decoded, channel, offset, 512);
        analyzer->process(learnBlock);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto learnDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (analyzer->isLearning() && std::chrono::steady_clock::now() < learnDeadline)
    {
        analyzer->process(learnBlock);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto learned = analyzer->getLearnedProfile();
    check(learned.isValid, "five-second Learn succeeds on the real source WAV");
    check(learned.hasGroupWeights && std::abs(learned.groupSampleRate - static_cast<float>(rate)) < 0.1f,
          "five-second Learn publishes sample-rate-qualified spectral group weights");
    if (!learned.isValid)
        return;
    ProfileManager::ReferenceProfile reference;
    reference.targetStereoDb = profiles.tracks[1].stereoDb;
    reference.targetWidthDb = profiles.tracks[1].widthDb;
    double learnDifferenceSq = 0.0;
    for (size_t i = 0; i < learned.stereoDb.size(); ++i)
    {
        const double difference = learned.stereoDb[i] - profiles.tracks[0].stereoDb[i];
        learnDifferenceSq += difference * difference;
    }
    std::printf("Real WAV comparison: source %.0f Hz %.3f s; REF %.0f Hz %.3f s; "
                "source Learn=first 5 s; REF=whole reference file, %d active frames; "
                "Learn vs whole source RMS=%.3f dB\n",
                rate, total / rate, refReader->sampleRate,
                refReader->lengthInSamples / refReader->sampleRate,
                profiles.tracks[1].analyzedFrames, std::sqrt(learnDifferenceSq / numBands));
    if (const char* xmlPath = std::getenv("BALANCER_TRACK_PROFILE_XML"))
    {
        AudioAnalyzer::SpectralProfile xmlSource;
        ProfileManager::ReferenceProfile xmlReference;
        if (loadOfflineProfiles(xmlPath, xmlSource, xmlReference))
        {
            double sq = 0.0;
            float maxError = 0.0f;
            for (size_t i = 0; i < reference.targetStereoDb.size(); ++i)
            {
                const float d = reference.targetStereoDb[i] - xmlReference.targetStereoDb[i];
                sq += d * d;
                maxError = std::max(maxError, std::abs(d));
            }
            std::printf("  WAV REF vs XML THrone Drums: RMS=%.3f max=%.3f dB\n",
                        std::sqrt(sq / numBands), maxError);
        }
    }

    struct RealResult
    {
        TonalMeasurement::Snapshot measured;
        Bands gains{};
        bool ok = false;
        double correctionProjection = 0.0, transferRms = 0.0;
    };
    std::array<RealResult, 6> results{};
    std::vector<double> weightedAudioBlockUs;
    std::vector<double> weightedControlTickUs;
    const bool topDiagnostic = std::getenv("BALANCER_TOP_DIAG") != nullptr;
    juce::AudioBuffer<float> diagnosticOutput;
    if (topDiagnostic)
        diagnosticOutput.setSize(2, total);
    const float weakThreshold = *std::max_element(learned.stereoDb.begin(), learned.stereoDb.end()) - 30.0f;
    std::printf("  weak-band reporting: Learn shape <= %.2f dB (30 dB below strongest); "
                "no-boost guard: Learn shape <= -60 dB (relative, not dBFS)\n", weakThreshold);

    for (int mode = 0; mode < 2; ++mode)
    {
        for (int amountIndex = 0; amountIndex < 3; ++amountIndex)
        {
            const float amount = 50.0f + 25.0f * static_cast<float>(amountIndex);
            auto& result = results[static_cast<size_t>(mode * 3 + amountIndex)];
            auto mp = std::make_unique<MatchProcessor>();
            mp->prepare(rate, 512, 2);
            MatchProcessorTestAccess::stopControlOnly(*mp);
            juce::AudioBuffer<float> buffer(2, 512);
            Bands previous{};
            int stable = 0, warmSteps = 0;
            for (; warmSteps < 1000; ++warmSteps)
            {
                for (int block = 0; block < 4; ++block)
                {
                    buffer.clear();
                    mp->process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
                }
                const auto controlStart = std::chrono::steady_clock::now();
                if (mode == 0) MatchProcessorTestAccess::legacyControlStep(*mp);
                else MatchProcessorTestAccess::controlStep(*mp);
                if (mode == 1)
                    weightedControlTickUs.push_back(std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - controlStart).count());
                Bands gains{};
                MatchProcessorTestAccess::readAppliedGains(*mp, gains);
                float movement = 0.0f;
                for (size_t i = 0; i < gains.size(); ++i)
                    movement = std::max(movement, std::abs(gains[i] - previous[i]));
                stable = movement < 0.0001f ? stable + 1 : 0;
                previous = gains;
                if (stable >= 60 && (mode == 0 || MatchProcessorTestAccess::jointSolverFinished(*mp)))
                    break;
            }
            if (warmSteps == 1000)
            {
                check(false, "real WAV controller converges before capture");
                continue;
            }
            if (mode == 1)
            {
                const auto nodes = MatchProcessorTestAccess::weightedNodeCount(*mp);
                std::printf("  weighted production path: %s, %zu active Learn-bin groups, "
                            "2 filter bands/control tick, converged in %d ticks\n",
                            MatchProcessorTestAccess::usesWeightedModel(*mp) ? "enabled" : "fallback",
                            nodes, warmSteps);
                check(MatchProcessorTestAccess::usesWeightedModel(*mp) && nodes > 0,
                      "real five-second Learn activates the weighted production response model");
            }
            Bands previousTarget{};
            for (int band = 0; band < numBands; ++band)
                previousTarget[static_cast<size_t>(band)] = MatchProcessorTestAccess::targetGain(*mp, band);
            int changedPublications = 0, controlCalls = 0;
            float maxAppliedMovement = 0.0f, maxTargetMovement = 0.0f;
            mp->setTonalMeasurementEnabled(true);
            bool captured = true;
            for (int offset = 0; offset < total; offset += 512)
            {
                const int count = std::min(512, total - offset);
                buffer.setSize(2, count, false, false, true);
                for (int channel = 0; channel < 2; ++channel)
                    buffer.copyFrom(channel, 0, decoded, channel, offset, count);
                const auto audioStart = std::chrono::steady_clock::now();
                mp->process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
                if (mode == 1)
                    weightedAudioBlockUs.push_back(std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - audioStart).count());
                if (topDiagnostic && mode == 1 && amountIndex == 2)
                    for (int channel = 0; channel < 2; ++channel)
                        diagnosticOutput.copyFrom(channel, offset, buffer, channel, 0, count);
                if ((offset / 512) % 4 == 3)
                {
                    const auto controlStart = std::chrono::steady_clock::now();
                    if (mode == 0) MatchProcessorTestAccess::legacyControlStep(*mp);
                    else MatchProcessorTestAccess::controlStep(*mp);
                    if (mode == 1)
                        weightedControlTickUs.push_back(std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - controlStart).count());
                    ++controlCalls;
                    Bands gains{};
                    MatchProcessorTestAccess::readAppliedGains(*mp, gains);
                    float targetMovement = 0.0f;
                    for (int band = 0; band < numBands; ++band)
                    {
                        const auto i = static_cast<size_t>(band);
                        const float targetGain = MatchProcessorTestAccess::targetGain(*mp, band);
                        targetMovement = std::max(targetMovement, std::abs(targetGain - previousTarget[i]));
                        previousTarget[i] = targetGain;
                        maxAppliedMovement = std::max(maxAppliedMovement, std::abs(gains[i] - previous[i]));
                    }
                    previous = gains;
                    maxTargetMovement = std::max(maxTargetMovement, targetMovement);
                    changedPublications += targetMovement > 0.0001f;
                }
                if (((offset / 512) % 8 == 7) || offset + count == total)
                {
                    const double expected = static_cast<double>((offset + count) / 256 * 256) / rate;
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (std::chrono::steady_clock::now() < deadline)
                    {
                        mp->copyTonalMeasurement(result.measured);
                        if (result.measured.elapsedSeconds + 1.0e-8 >= expected)
                            break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    if (result.measured.elapsedSeconds + 1.0e-8 < expected || result.measured.interrupted)
                    {
                        captured = false;
                        break;
                    }
                }
            }
            mp->setTonalMeasurementEnabled(false);
            MatchProcessorTestAccess::readAppliedGains(*mp, result.gains);
            result.ok = captured && result.measured.ready && !result.measured.interrupted;
            check(result.ok, "real WAV paired tonal capture is complete and uninterrupted");
            if (!result.ok)
                continue;

            double fullSq = 0.0, highSq = 0.0, roughSq = 0.0, dot = 0.0, targetSq = 0.0, transferSq = 0.0;
            float fullMax = 0.0f, highMax = 0.0f, roughMax = 0.0f, gainMax = 0.0f;
            for (size_t i = 0; i < result.gains.size(); ++i)
            {
                const float err = result.measured.outputDb[i] - result.measured.referenceDb[i];
                const float transfer = result.measured.outputDb[i] - result.measured.inputDb[i];
                const float desired = result.measured.referenceDb[i] - result.measured.inputDb[i];
                fullSq += err * err;
                fullMax = std::max(fullMax, std::abs(err));
                if (i >= 22) { highSq += err * err; highMax = std::max(highMax, std::abs(err)); }
                if (i > 0)
                {
                    const float diff = result.gains[i] - result.gains[i - 1];
                    roughSq += diff * diff;
                    roughMax = std::max(roughMax, std::abs(diff));
                }
                gainMax = std::max(gainMax, std::abs(result.gains[i]));
                dot += transfer * desired;
                targetSq += desired * desired;
                transferSq += transfer * transfer;
            }
            result.correctionProjection = targetSq > 0.0 ? dot / targetSq : 0.0;
            result.transferRms = std::sqrt(transferSq / numBands);
            std::printf("  %s %3.0f%%: OUT-REF full RMS/max=%.3f/%.3f high=%.3f/%.3f dB; "
                        "adjacent RMS/max=%.3f/%.3f max|gain|=%.3f; "
                        "transfer RMS=%.3f projection=%.1f%%; frames=%llu duration=%.3f s; "
                        "post-settle changed-target=%d/%d max-target-move=%.6f max-applied-move=%.6f dB\n",
                        mode == 0 ? "legacy" : "joint ", amount, std::sqrt(fullSq / numBands), fullMax,
                        std::sqrt(highSq / 10.0), highMax, std::sqrt(roughSq / (numBands - 1)),
                        roughMax, gainMax, result.transferRms, result.correctionProjection * 100.0,
                        static_cast<unsigned long long>(result.measured.frames), result.measured.elapsedSeconds,
                        changedPublications, controlCalls, maxTargetMovement, maxAppliedMovement);
            std::printf("    weak bands Hz:Learn:gain:TRANSFER");
            bool anyWeak = false;
            for (size_t i = 0; i < result.gains.size(); ++i)
                if (learned.stereoDb[i] <= weakThreshold || learned.stereoDb[i] <= -60.0f)
                {
                    anyWeak = true;
                    std::printf(" %.0f:%.2f:%+.2f:%+.2f%s",
                                AudioAnalyzer::getBandCenterFrequency(static_cast<int>(i)),
                                learned.stereoDb[i], result.gains[i],
                                result.measured.outputDb[i] - result.measured.inputDb[i],
                                learned.stereoDb[i] <= -60.0f ? "*" : "");
                }
            if (!anyWeak) std::printf(" none");
            std::printf("  (* = no-boost guard)\n");
        }
    }
    if (!weightedAudioBlockUs.empty() && !weightedControlTickUs.empty())
    {
        std::sort(weightedAudioBlockUs.begin(), weightedAudioBlockUs.end());
        std::sort(weightedControlTickUs.begin(), weightedControlTickUs.end());
        const auto percentile = [](const std::vector<double>& values, double p)
        {
            return values[static_cast<size_t>(p * static_cast<double>(values.size() - 1))];
        };
        const double blockBudgetUs = 512.0 * 1000000.0 / rate;
        const double audioMean = std::accumulate(weightedAudioBlockUs.begin(), weightedAudioBlockUs.end(), 0.0)
            / static_cast<double>(weightedAudioBlockUs.size());
        const double controlTotalMs = std::accumulate(weightedControlTickUs.begin(), weightedControlTickUs.end(), 0.0) / 1000.0;
        std::printf("  weighted real-WAV benchmark: audio process mean/p99=%.2f/%.2f us "
                    "(%.2f/%.2f%% of %.1f us block), control tick p99=%.2f us, "
                    "cumulative control CPU=%.2f ms; nAudio=%zu nControl=%zu\n",
                    audioMean, percentile(weightedAudioBlockUs, 0.99),
                    audioMean * 100.0 / blockBudgetUs,
                    percentile(weightedAudioBlockUs, 0.99) * 100.0 / blockBudgetUs,
                    blockBudgetUs, percentile(weightedControlTickUs, 0.99), controlTotalMs,
                    weightedAudioBlockUs.size(), weightedControlTickUs.size());
    }
    if (topDiagnostic && results[5].ok)
    {
        const auto& base = results[5];
        auto laterAnalyzer = std::make_unique<AudioAnalyzer>();
        laterAnalyzer->prepare(rate, 512, 2);
        laterAnalyzer->startLearn();
        const int laterStart = static_cast<int>(rate * 5.0);
        for (int offset = laterStart; offset + 512 <= total && !laterAnalyzer->hasLearnedProfile(); offset += 512)
        {
            for (int channel = 0; channel < 2; ++channel)
                learnBlock.copyFrom(channel, 0, decoded, channel, offset, 512);
            laterAnalyzer->process(learnBlock);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto laterLearnDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (laterAnalyzer->isLearning() && std::chrono::steady_clock::now() < laterLearnDeadline)
        {
            laterAnalyzer->process(learnBlock);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto laterLearned = laterAnalyzer->getLearnedProfile();
        check(laterLearned.isValid, "next five seconds provide a valid separate Learn profile");
        MatchProcessor model;
        model.prepare(rate, 512, 2);
        MatchProcessorTestAccess::stopControlOnly(model);
        juce::AudioBuffer<float> benchmarkBlock(2, 512);
        benchmarkBlock.clear();
        model.process(benchmarkBlock, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        double sweepTotalMs = 0.0, sweepMaxMs = 0.0;
        int sweepCount = 0;
        do
        {
            const auto begin = std::chrono::steady_clock::now();
            MatchProcessorTestAccess::controlStep(model);
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            sweepTotalMs += elapsed;
            sweepMaxMs = std::max(sweepMaxMs, elapsed);
            ++sweepCount;
        } while (!MatchProcessorTestAccess::jointSolverFinished(model) && sweepCount < 1000);
        std::printf("BINMODEL weighted-production ticks=%d mean-wall-ms=%.4f max-wall-ms=%.4f\n",
                    sweepCount, sweepTotalMs / sweepCount, sweepMaxMs);
        Bands target{}, raw{}, response{}, altRaw{}, altResponse{};
        float targetMean = 0.0f, learnedMean = 0.0f, laterMean = 0.0f, wholeMean = 0.0f, referenceMean = 0.0f;
        for (size_t i = 0; i < target.size(); ++i)
        {
            target[i] = reference.targetStereoDb[i] - learned.stereoDb[i];
            targetMean += target[i];
            learnedMean += learned.stereoDb[i];
            laterMean += laterLearned.stereoDb[i];
            wholeMean += profiles.tracks[0].stereoDb[i];
            referenceMean += reference.targetStereoDb[i];
        }
        targetMean /= numBands;
        learnedMean /= numBands;
        laterMean /= numBands;
        wholeMean /= numBands;
        referenceMean /= numBands;
        for (auto& value : target) value -= targetMean;
        MatchProcessorTestAccess::response(model, base.gains, raw, response);
        const Bands checkGains = MatchProcessorTestAccess::jointSolverGains(model);
        const Bands altGains = MatchProcessorTestAccess::solveWithHighPenalty(model, target, learned.stereoDb, 0.03f);
        MatchProcessorTestAccess::response(model, altGains, altRaw, altResponse);
        float solverDifference = 0.0f, maxGain = 0.0f;
        int silentBands = 0, limits = 0;
        for (size_t i = 0; i < target.size(); ++i)
        {
            solverDifference = std::max(solverDifference, std::abs(checkGains[i] - base.gains[i]));
            maxGain = std::max(maxGain, std::abs(base.gains[i]));
            silentBands += learned.stereoDb[i] <= -60.0f;
            limits += std::abs(base.gains[i]) >= 14.999f;
        }
        std::printf("TOPDIAG production-model max-gain-diff=%.4f max-gain=%.4f bound-count=%d no-boost-bands=%d\n",
                    solverDifference, maxGain, limits, silentBands);
        check(solverDifference < 0.001f, "weighted production solver converges deterministically for the same real profile");
        float excludedMean = 0.0f;
        for (size_t i = 0; i < 30; ++i)
            excludedMean += reference.targetStereoDb[i] - learned.stereoDb[i];
        excludedMean /= 30.0f;
        std::printf("TOPDIAG target means all=%.4f excluding-last-two=%.4f delta-target=%+.4f\n",
                    targetMean, excludedMean, targetMean - excludedMean);
        float responseMean = 0.0f;
        for (const auto value : raw) responseMean += value;
        responseMean /= numBands;
        for (const float frequency : { 14558.0f, 16000.0f, 18000.0f, 20000.0f, 22000.0f, 23500.0f })
            std::printf("TOPCURVE %.0f %+.3f\n", frequency,
                        MatchProcessorTestAccess::rawResponseAt(model, base.gains, frequency) - responseMean);
        const auto spectra = collectDiagnosticSpectra(decoded, rate);
        compareRealBinWeights(model, base.gains, spectra, base.measured);
        AudioAnalyzer::SpectralProfile wholeLearn;
        wholeLearn.stereoDb = profiles.tracks[0].stereoDb;
        wholeLearn.widthDb = profiles.tracks[0].widthDb;
        wholeLearn.isValid = true;
        compactExperiment(model, decoded, rate, learned, wholeLearn, reference, spectra);

        auto alt = std::make_unique<MatchProcessor>();
        alt->prepare(rate, 512, 2);
        MatchProcessorTestAccess::stopControlOnly(*alt);
        juce::AudioBuffer<float> block(2, 512);
        block.clear();
        alt->process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        MatchProcessorTestAccess::publishBenchmarkTarget(*alt, altGains);
        for (int i = 0; i < 256; ++i)
        {
            block.clear();
            alt->process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
        }
        Bands appliedAlt{};
        MatchProcessorTestAccess::readAppliedGains(*alt, appliedAlt);
        float altDifference = 0.0f;
        for (size_t i = 0; i < target.size(); ++i)
            altDifference = std::max(altDifference, std::abs(appliedAlt[i] - altGains[i]));
        check(altDifference < 0.001f, "weaker-penalty render uses settled alternate gains");
        alt->setTonalMeasurementEnabled(true);
        TonalMeasurement::Snapshot altMeasured;
        bool altCaptured = true;
        for (int offset = 0; offset < total; offset += 512)
        {
            const int count = std::min(512, total - offset);
            block.setSize(2, count, false, false, true);
            for (int channel = 0; channel < 2; ++channel)
                block.copyFrom(channel, 0, decoded, channel, offset, count);
            alt->process(block, learned, reference, 100.0f, 0.0f, 0.0f, false, 0, false);
            if (((offset / 512) % 8 == 7) || offset + count == total)
            {
                const double expected = static_cast<double>((offset + count) / 256 * 256) / rate;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (std::chrono::steady_clock::now() < deadline)
                {
                    alt->copyTonalMeasurement(altMeasured);
                    if (altMeasured.elapsedSeconds + 1.0e-8 >= expected) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (altMeasured.elapsedSeconds + 1.0e-8 < expected || altMeasured.interrupted)
                {
                    altCaptured = false;
                    break;
                }
            }
        }
        alt->setTonalMeasurementEnabled(false);
        check(altCaptured && altMeasured.ready && !altMeasured.interrupted,
              "weaker-penalty real audio measurement is complete");

        juce::AudioBuffer<float> referenceAudio(2, static_cast<int>(refReader->lengthInSamples));
        const bool refRead = refReader->numChannels == 2 && refReader->sampleRate == rate
            && refReader->lengthInSamples <= std::numeric_limits<int>::max()
            && refReader->read(&referenceAudio, 0, referenceAudio.getNumSamples(), 0, true, true);
        check(refRead, "reference decoded at source rate for short-time comparison");
        int sourceFrames = 0, outFrames = 0, refFrames = 0;
        const auto sourceStats = shortTermStats(decoded, rate, sourceFrames);
        const auto outStats = shortTermStats(diagnosticOutput, rate, outFrames);
        const auto refStats = refRead ? shortTermStats(referenceAudio, rate, refFrames)
                                      : std::array<ShortTermBandStats, numBands>{};
        std::printf("TOPDIAG short-window 4096 Hann hop=2048, gate=-65 dBFS, levels relative to whole-file broadband RMS; frames source=%d out=%d ref=%d\n",
                    sourceFrames, outFrames, refFrames);
        std::printf("TOPDIAG columns Hz OUT-REF ALT-OUT-REF learn-minus-whole model-err alt-model-err model-transfer-gap REF gain learn-minus-next5\n");
        for (int band = 22; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            const float transfer = base.measured.outputDb[i] - base.measured.inputDb[i];
            std::printf("TOPBAND %.0f %+.3f %+.3f %+.3f %+.3f %+.3f %+.3f %+.3f %+.3f %+.3f\n",
                        AudioAnalyzer::getBandCenterFrequency(band),
                        base.measured.outputDb[i] - base.measured.referenceDb[i],
                        altMeasured.outputDb[i] - altMeasured.referenceDb[i],
                        (learned.stereoDb[i] - learnedMean) - (profiles.tracks[0].stereoDb[i] - wholeMean),
                        response[i] - target[i], altResponse[i] - target[i], transfer - response[i],
                        reference.targetStereoDb[i] - referenceMean, base.gains[i],
                        (learned.stereoDb[i] - learnedMean) - (laterLearned.stereoDb[i] - laterMean));
            const auto& s = sourceStats[i];
            const auto& o = outStats[i];
            const auto& r = refStats[i];
            std::printf("TOPDYNAMIC %.0f SRC %.2f %.2f %.2f OUT %.2f %.2f %.2f REF %.2f %.2f %.2f\n",
                        AudioAnalyzer::getBandCenterFrequency(band),
                        s.p50, s.p90, s.p99, o.p50, o.p90, o.p99, r.p50, r.p90, r.p99);
        }
    }

    bool sameInput = results[0].ok;
    for (size_t run = 1; run < results.size(); ++run)
    {
        sameInput = sameInput && results[run].ok
            && results[run].measured.frames == results[0].measured.frames
            && results[run].measured.elapsedSeconds == results[0].measured.elapsedSeconds;
        for (size_t band = 0; band < results[run].measured.inputDb.size(); ++band)
            sameInput = sameInput && std::abs(results[run].measured.inputDb[band]
                - results[0].measured.inputDb[band]) < 0.001f;
    }
    check(sameInput, "all six modes measure the same real source windows and input curve");
}

int realtimeBenchmark()
{
    std::printf("BENCH: non-hosted MatchProcessor process(), representative settled gains; "
                "steady_clock wall times, not a dropout or DAW test\n");
    juce::ScopedNoDenormals noDenormals;
    for (double rate : { 44100.0, 48000.0, 96000.0 })
    {
        for (int blockSize : { 64, 128, 512 })
        {
            for (bool measurementEnabled : { false, true })
            {
                auto mp = std::make_unique<MatchProcessor>();
                mp->prepare(rate, blockSize, 2);
                MatchProcessorTestAccess::stopControlOnly(*mp);
                AudioAnalyzer::SpectralProfile learned;
                ProfileManager::ReferenceProfile reference;
                makeProfiles(learned, reference);
                juce::AudioBuffer<float> buffer(2, blockSize), input(2, blockSize);
                for (int i = 0; i < blockSize; ++i)
                {
                    input.setSample(0, i, 0.1f * std::sin(i * 0.073f) + 0.03f * std::sin(i * 0.31f));
                    input.setSample(1, i, 0.08f * std::sin(i * 0.071f + 0.5f));
                }
                buffer.makeCopyOf(input);
                mp->process(buffer, learned, reference, 100.0f, 50.0f, 0.0f, false, 0, false);
                Bands gains{};
                for (size_t i = 0; i < gains.size(); ++i)
                    gains[i] = 6.0f * std::sin(static_cast<float>(i) * 0.23f);
                MatchProcessorTestAccess::publishBenchmarkTarget(*mp, gains);
                for (int i = 0; i < 256; ++i)
                {
                    for (int channel = 0; channel < 2; ++channel)
                        buffer.copyFrom(channel, 0, input, channel, 0, blockSize);
                    mp->process(buffer, learned, reference, 100.0f, 50.0f, 0.0f, false, 0, false);
                }
                if (measurementEnabled)
                    mp->setTonalMeasurementEnabled(true);
                constexpr int blocks = 2048;
                std::vector<double> times;
                times.reserve(blocks);
                bool workerOk = true;
                TonalMeasurement::Snapshot measured;
                for (int block = 0; block < blocks; ++block)
                {
                    for (int channel = 0; channel < 2; ++channel)
                        buffer.copyFrom(channel, 0, input, channel, 0, blockSize);
                    const auto begin = std::chrono::steady_clock::now();
                    mp->process(buffer, learned, reference, 100.0f, 50.0f, 0.0f, false, 0, false);
                    const auto end = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                    const int capturedSamples = (block + 1) * blockSize;
                    if (measurementEnabled && capturedSamples % 8192 == 0)
                    {
                        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                        const double expected = capturedSamples / rate;
                        do
                        {
                            mp->copyTonalMeasurement(measured);
                            if (measured.elapsedSeconds + 1.0e-8 >= expected) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        } while (std::chrono::steady_clock::now() < deadline);
                        if (measured.interrupted || measured.elapsedSeconds + 1.0e-8 < expected)
                        {
                            workerOk = false;
                            break;
                        }
                    }
                }
                if (measurementEnabled)
                {
                    workerOk = workerOk && measured.ready;
                    mp->setTonalMeasurementEnabled(false);
                }
                double mean = 0.0;
                for (const double value : times) mean += value;
                mean /= static_cast<double>(times.size());
                std::sort(times.begin(), times.end());
                const auto percentile = [&](double p)
                {
                    return times[static_cast<size_t>(p * static_cast<double>(times.size() - 1))];
                };
                const double budget = blockSize * 1000000.0 / rate;
                std::printf("BENCH rate=%.0f block=%d diag=%s mean=%.2f us (%.2f%%) "
                            "p99=%.2f us (%.2f%%) p999=%.2f max=%.2f samples=%zu worker=%s\n",
                            rate, blockSize, measurementEnabled ? "on" : "off",
                            mean, mean * 100.0 / budget, percentile(0.99),
                            percentile(0.99) * 100.0 / budget, percentile(0.999),
                            times.back(), times.size(), workerOk ? "ok" : "overflow");
                if (!workerOk) ++failures;
            }
        }
    }
    for (int blockSize : { 64, 128, 512 })
    {
        for (bool autoGain : { false, true })
        {
            auto engine = std::make_unique<BalancerEngine>();
            engine->prepare(48000.0, blockSize, 2);
            AudioAnalyzer::SpectralProfile learned;
            ProfileManager::ReferenceProfile reference;
            makeProfiles(learned, reference);
            engine->restoreLearnedProfile(learned);
            BalancerProcessParams params;
            params.matchAmount = 100.0f;
            params.stereoMatch = 50.0f;
            params.autoGain = autoGain;
            juce::AudioBuffer<float> buffer(2, blockSize), input(2, blockSize);
            for (int i = 0; i < blockSize; ++i)
            {
                input.setSample(0, i, 0.1f * std::sin(i * 0.073f) + 0.03f * std::sin(i * 0.31f));
                input.setSample(1, i, 0.08f * std::sin(i * 0.071f + 0.5f));
            }
            const auto processOne = [&]
            {
                for (int channel = 0; channel < 2; ++channel)
                    buffer.copyFrom(channel, 0, input, channel, 0, blockSize);
                engine->process(buffer, params);
            };
            for (int i = 0; i < 200; ++i)
            {
                processOne();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            std::vector<double> times;
            times.reserve(2048);
            for (int i = 0; i < 2048; ++i)
            {
                for (int channel = 0; channel < 2; ++channel)
                    buffer.copyFrom(channel, 0, input, channel, 0, blockSize);
                const auto begin = std::chrono::steady_clock::now();
                engine->process(buffer, params);
                times.push_back(std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - begin).count());
            }
            double mean = 0.0;
            for (double value : times) mean += value;
            mean /= static_cast<double>(times.size());
            std::sort(times.begin(), times.end());
            const double p99 = times[static_cast<size_t>(0.99 * (times.size() - 1))];
            const double budget = blockSize * 1000000.0 / 48000.0;
            std::printf("BENCH engine=full rate=48000 block=%d diag=off autogain=%s "
                        "mean=%.2f us (%.2f%%) p99=%.2f us (%.2f%%) max=%.2f\n",
                        blockSize, autoGain ? "on" : "off", mean, mean * 100.0 / budget,
                        p99, p99 * 100.0 / budget, times.back());
        }
    }
#if JUCE_WINDOWS
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(48000.0, 512, 2);
    const auto id = static_cast<DWORD>(reinterpret_cast<uintptr_t>(MatchProcessorTestAccess::controlThreadId(*mp)));
    HANDLE handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
    if (handle == nullptr)
    {
        std::printf("BENCH control CPU unavailable: OpenThread failed (%lu)\n", GetLastError());
        return 1;
    }
    const auto cpuSeconds = [handle]()
    {
        FILETIME created{}, exited{}, kernel{}, user{};
        if (!GetThreadTimes(handle, &created, &exited, &kernel, &user)) return -1.0;
        ULARGE_INTEGER k{}, u{};
        k.LowPart = kernel.dwLowDateTime; k.HighPart = kernel.dwHighDateTime;
        u.LowPart = user.dwLowDateTime; u.HighPart = user.dwHighDateTime;
        return static_cast<double>(k.QuadPart + u.QuadPart) * 1.0e-7;
    };
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    makeProfiles(learned, reference);
    juce::AudioBuffer<float> buffer(2, 512);
    const auto runPhase = [&](const char* name, double seconds, bool changeAmount)
    {
        const auto start = std::chrono::steady_clock::now();
        const double before = cpuSeconds();
        int block = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds)
        {
            buffer.clear();
            const float amount = changeAmount ? 50.0f + 40.0f * std::sin(block * 0.13f) : 100.0f;
            mp->process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
            ++block;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double after = cpuSeconds();
        if (before < 0.0 || after < 0.0)
        {
            std::printf("BENCH control=%s CPU time unavailable\n", name);
            ++failures;
            return;
        }
        std::printf("BENCH control=%s elapsed=%.3f s cpu=%.3f ms/s (%.3f%% one core) blocks=%d\n",
                    name, elapsed, (after - before) * 1000.0 / elapsed,
                    (after - before) * 100.0 / elapsed, block);
    };
    runPhase("initial", 2.0, false);
    runPhase("settling", 3.0, false);
    runPhase("idle", 2.0, false);
    runPhase("automation", 2.0, true);
    CloseHandle(handle);
#else
    std::printf("BENCH control CPU unavailable on this platform\n");
#endif
    return failures == 0 ? 0 : 1;
}

bool captureAudioRegression(const char* path)
{
    std::ofstream output(path, std::ios::binary);
    if (!output) return false;
    juce::ScopedNoDenormals noDenormals;
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(48000.0, 128, 2);
    MatchProcessorTestAccess::stopControlOnly(*mp);
    AudioAnalyzer::SpectralProfile learned;
    ProfileManager::ReferenceProfile reference;
    makeProfiles(learned, reference);
    juce::AudioBuffer<float> buffer(2, 128);
    Bands gains{};
    for (int block = 0; block < 700; ++block)
    {
        for (int sample = 0; sample < 128; ++sample)
        {
            const float t = static_cast<float>(block * 128 + sample);
            buffer.setSample(0, sample, 0.1f * std::sin(t * 0.027f) + 0.05f * std::sin(t * 0.19f));
            buffer.setSample(1, sample, 0.1f * std::sin(t * 0.031f + 0.7f));
        }
        if (block == 1 || block == 180 || block == 400)
        {
            for (size_t i = 0; i < gains.size(); ++i)
                gains[i] = block == 400 ? 0.0f
                    : (block == 1 ? 6.0f : -5.0f) * std::sin(static_cast<float>(i) * 0.23f);
            MatchProcessorTestAccess::publishBenchmarkTarget(*mp, gains);
        }
        if (block == 100) mp->setTonalMeasurementEnabled(true);
        if (block == 500) mp->setTonalMeasurementEnabled(false);
        const float stereo = block < 350 ? 50.0f : 20.0f;
        const float tilt = block < 250 ? 0.0f : block < 500 ? 3.0f : -2.0f;
        mp->process(buffer, learned, reference, 100.0f, stereo, tilt, false, 0, false);
        for (int channel = 0; channel < 2; ++channel)
            output.write(reinterpret_cast<const char*>(buffer.getReadPointer(channel)),
                         static_cast<std::streamsize>(128 * sizeof(float)));
    }
    return output.good();
}

template <typename Analyzer, typename ToCurrentProfile>
void benchmarkLearnCallbacks(const char* label, int blockSize, ToCurrentProfile toCurrentProfile,
                             double sampleRate = 48000.0)
{
    const int learnSamples = static_cast<int>(sampleRate * 5.0);
    constexpr double pi = 3.14159265358979323846;

    auto analyzer = std::make_unique<Analyzer>();
    analyzer->prepare(sampleRate, blockSize, 2);
    const bool fullStudy = std::getenv("BALANCER_FULL_WORKER_STUDY") != nullptr;
    analyzer->startLearn(fullStudy, !fullStudy);

    auto match = std::make_unique<MatchProcessor>();
    if (std::getenv("BALANCER_STEREO_BASELINE") != nullptr)
        MatchProcessorTestAccess::stereoVariant(*match, 0);
    match->prepare(sampleRate, blockSize, 2);
    auto gain = std::make_unique<GainProcessor>();
    gain->prepare(sampleRate, blockSize, 2);
    auto profiles = std::make_unique<ProfileManager>();
    const bool repeatedMaster = std::getenv("BALANCER_MASTER_WORKER_STUDY") != nullptr || fullStudy;
    const auto& reference = profiles->getProfile(repeatedMaster, 0);
    juce::AudioBuffer<float> buffer(2, blockSize);
#if JUCE_WINDOWS
    const auto toWindowsThreadId = [](juce::Thread::ThreadID id)
    {
        return static_cast<DWORD>(reinterpret_cast<uintptr_t>(id));
    };
    HANDLE analysisThread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE,
        toWindowsThreadId(AudioAnalyzerTestAccess::workerThreadId(*analyzer)));
    HANDLE controlThread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE,
        toWindowsThreadId(MatchProcessorTestAccess::controlThreadId(*match)));
    const double analysisCpuStart = threadCpuSeconds(analysisThread);
    const double controlCpuStart = threadCpuSeconds(controlThread);
#endif
    const auto benchmarkStart = std::chrono::steady_clock::now();

    std::vector<double> allUs;
    std::vector<double> allCycles;
    double maxOverrunCycles = 0.0;
    std::vector<double> frameUs;
    std::vector<double> completionUs;
    std::vector<double> publicationUs;
    std::vector<double> postLearnUs;
    const auto expectedBlocks = static_cast<size_t>(learnSamples / blockSize + 16);
    allUs.reserve(expectedBlocks);
    frameUs.reserve(expectedBlocks / 20);
    completionUs.reserve(1);
    publicationUs.reserve(1);
    postLearnUs.reserve(16);
    int overruns = 0;
    int frameOverruns = 0;
    int completionOverruns = 0;
    int publicationOverruns = 0;
    double previousLast = 0.0;
    double previousDelta = 0.0;
    double maxBoundaryKink = 0.0;
    double maxPostLearnUs = 0.0;
    int postLearnBlocks = 0;
    uint32_t peakQueued = 0;

    const bool stereoStress = std::getenv("BALANCER_STEREO_LEARN_BENCHMARK") != nullptr;
    const int cycleBlocks = static_cast<int>(sampleRate * 6.0) / blockSize;
    const int finishBlock = static_cast<int>(sampleRate * 12.0) / blockSize;
    const int totalBlocks = fullStudy ? static_cast<int>(sampleRate * 13.0) / blockSize
        : repeatedMaster ? cycleBlocks * 3
        : learnSamples / blockSize + (stereoStress ? static_cast<int>(sampleRate * 2.0) / blockSize : 16);
    int completedBeforeRestart = 0;
    for (int block = 0; block < totalBlocks; ++block)
    {
        if (fullStudy && block == finishBlock)
            analyzer->finishLearn();
        if (repeatedMaster && !fullStudy && block > 0 && block % cycleBlocks == 0)
        {
            if (analyzer->getLearnResult() == Analyzer::LearnResult::Succeeded) ++completedBeforeRestart;
            analyzer->startLearn();
        }
        const int firstSample = block * blockSize;
        for (int i = 0; i < blockSize; ++i)
        {
            const double t = static_cast<double>(firstSample + i) / sampleRate;
            const float left = 0.06f * static_cast<float>(std::sin(2.0 * pi * 110.0 * t)
                + 0.45 * std::sin(2.0 * pi * 997.0 * t)
                + 0.25 * std::sin(2.0 * pi * 6301.0 * t));
            const float right = 0.06f * static_cast<float>(std::sin(2.0 * pi * 110.0 * t + 0.2)
                + 0.45 * std::sin(2.0 * pi * 997.0 * t + 0.4)
                + 0.25 * std::sin(2.0 * pi * 6301.0 * t + 0.7));
            buffer.setSample(0, i, left);
            buffer.setSample(1, i, right);
        }

        const int samplesBefore = (repeatedMaster && !fullStudy ? block % cycleBlocks : block) * blockSize;
        const bool finishedBefore = !analyzer->isLearning();
        const bool profileReadyBefore = analyzer->hasLearnedProfile();
        const bool completesHere = fullStudy ? block == finishBlock
            : !finishedBefore && samplesBefore + blockSize >= learnSamples;
        const bool hasFftWindowHere = samplesBefore + blockSize >= Analyzer::fftSize
            && (samplesBefore + blockSize - Analyzer::fftSize) % Analyzer::hopSize == 0;

#if JUCE_WINDOWS
        ULONG64 cyclesBefore = 0, cyclesAfter = 0;
        const bool haveCycles = QueryThreadCycleTime(GetCurrentThread(), &cyclesBefore) != 0;
#endif
        const auto started = std::chrono::steady_clock::now();
        gain->captureInput(buffer);
        analyzer->process(buffer);
        const auto learned = toCurrentProfile(*analyzer);
        const float stereoAmount = !stereoStress || firstSample < learnSamples ? 50.0f
            : firstSample < learnSamples + sampleRate ? 75.0f : 100.0f;
        match->process(buffer, learned, reference, 100.0f, repeatedMaster ? 0.0f : stereoAmount,
                       0.0f, repeatedMaster, 0, analyzer->isLearning());
        gain->process(buffer, 0.0f, false, false);
        const auto ended = std::chrono::steady_clock::now();
        peakQueued = std::max(peakQueued, AudioAnalyzerTestAccess::queueSize(*analyzer));
        const double elapsedUs = std::chrono::duration<double, std::micro>(ended - started).count();
        const double deadlineUs = static_cast<double>(blockSize) * 1.0e6 / sampleRate;
        const bool overDeadline = elapsedUs > deadlineUs;
#if JUCE_WINDOWS
        if (haveCycles && QueryThreadCycleTime(GetCurrentThread(), &cyclesAfter))
        {
            const double cycles = static_cast<double>(cyclesAfter - cyclesBefore);
            allCycles.push_back(cycles);
            if (overDeadline) maxOverrunCycles = std::max(maxOverrunCycles, cycles);
        }
#endif
        const bool publishesProfileHere = !profileReadyBefore && analyzer->hasLearnedProfile();

        allUs.push_back(elapsedUs);
        overruns += overDeadline ? 1 : 0;
        if (hasFftWindowHere)
        {
            frameUs.push_back(elapsedUs);
            frameOverruns += overDeadline ? 1 : 0;
        }
        if (completesHere)
        {
            completionUs.push_back(elapsedUs);
            completionOverruns += overDeadline ? 1 : 0;
        }
        if (publishesProfileHere)
        {
            publicationUs.push_back(elapsedUs);
            publicationOverruns += overDeadline ? 1 : 0;
        }
        if (finishedBefore)
        {
            postLearnUs.push_back(elapsedUs);
            maxPostLearnUs = juce::jmax(maxPostLearnUs, elapsedUs);
            ++postLearnBlocks;
        }

        if (block > 0)
        {
            const double currentFirst = buffer.getSample(0, 0);
            const double currentDelta = currentFirst - previousLast;
            maxBoundaryKink = juce::jmax(maxBoundaryKink, std::abs(currentDelta - previousDelta));
            previousDelta = currentDelta;
        }
        previousLast = buffer.getSample(0, blockSize - 1);
        std::this_thread::sleep_until(benchmarkStart + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(static_cast<double>((block + 1) * blockSize) / sampleRate)));
    }

    const auto percentile = [](std::vector<double> values, double p)
    {
        if (values.empty())
            return 0.0;
        std::sort(values.begin(), values.end());
        const auto index = static_cast<size_t>(std::min<double>(values.size() - 1, std::floor(p * values.size())));
        return values[index];
    };
    const double deadlineUs = static_cast<double>(blockSize) * 1.0e6 / sampleRate;
    const double maxUs = allUs.empty() ? 0.0 : *std::max_element(allUs.begin(), allUs.end());
    const double frameMaxUs = frameUs.empty() ? 0.0 : *std::max_element(frameUs.begin(), frameUs.end());
    const double completionMaxUs = completionUs.empty() ? 0.0 : *std::max_element(completionUs.begin(), completionUs.end());
    const double publicationMaxUs = publicationUs.empty() ? 0.0 : *std::max_element(publicationUs.begin(), publicationUs.end());
    std::printf("LEARN_BENCH %s rate=%.0f block=%d deadline=%.1fus callbacks=%zu p99=%.1fus max=%.1fus overruns=%d frames=%zu frameMax=%.1fus frameOverruns=%d captureFinalMax=%.1fus captureFinalOverruns=%d publishMax=%.1fus publishOverruns=%d postMax=%.1fus postBlocks=%d boundaryKink=%.6f\n",
        label, sampleRate, blockSize, deadlineUs, allUs.size(), percentile(allUs, 0.99), maxUs, overruns,
        frameUs.size(), frameMaxUs, frameOverruns, completionMaxUs, completionOverruns,
        publicationMaxUs, publicationOverruns, maxPostLearnUs, postLearnBlocks, maxBoundaryKink);
    std::printf("LEARN_CALLBACK_CYCLES block=%d p99=%.0f max=%.0f maxOverrun=%.0f priority=%s\n", blockSize,
        percentile(allCycles, 0.99), allCycles.empty() ? 0.0 : *std::max_element(allCycles.begin(), allCycles.end()),
        maxOverrunCycles, std::getenv("BALANCER_BENCH_HIGH_PRIORITY") != nullptr ? "highest" : "normal");
    if (fullStudy)
        std::printf("FULL_QUEUE peak=%u capacity=%u activeSeconds=%.3f result=%d\n", peakQueued,
            AudioAnalyzer::sampleQueueCapacity, analyzer->getActiveLearnSeconds(),
            static_cast<int>(analyzer->getLearnResult()));
    check(analyzer->hasLearnedProfile() && !analyzer->isLearning(), "Paced Learn completes while Stereo/control processing remains active");
    if (repeatedMaster && !fullStudy)
        check(completedBeforeRestart == 2 && analyzer->getLearnResult() == Analyzer::LearnResult::Succeeded,
              "all three separately restarted Master Learn jobs succeed");
#if JUCE_WINDOWS
    const double benchmarkSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - benchmarkStart).count();
    const double analysisCpuEnd = threadCpuSeconds(analysisThread);
    const double controlCpuEnd = threadCpuSeconds(controlThread);
    if (analysisCpuStart >= 0.0 && analysisCpuEnd >= 0.0 && controlCpuStart >= 0.0 && controlCpuEnd >= 0.0)
        std::printf("LEARN_WORKER_CPU block=%d analysis=%.3f ms/s control=%.3f ms/s over %.3f s\n",
            blockSize, (analysisCpuEnd - analysisCpuStart) * 1000.0 / benchmarkSeconds,
            (controlCpuEnd - controlCpuStart) * 1000.0 / benchmarkSeconds, benchmarkSeconds);
    else
        std::printf("LEARN_WORKER_CPU block=%d unavailable\n", blockSize);
    if (analysisThread != nullptr) CloseHandle(analysisThread);
    if (controlThread != nullptr) CloseHandle(controlThread);
#endif
}

int learnMappingBenchmark()
{
    auto analyzer = std::make_unique<AudioAnalyzer>();
    auto fresh = std::make_unique<AudioAnalyzer>();
    uint32_t epoch = 0;
    for (const double rate : { 44100.0, 48000.0, 44100.0 })
    {
        double firstUs = 0.0, repeatSumUs = 0.0, repeatMaxUs = 0.0;
        for (int repeat = 0; repeat < 20; ++repeat)
        {
            const auto start = std::chrono::steady_clock::now();
            AudioAnalyzerTestAccess::resetForRate(*analyzer, rate, ++epoch);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (repeat == 0) firstUs = us;
            else
            {
                repeatSumUs += us;
                repeatMaxUs = std::max(repeatMaxUs, us);
            }
        }
        AudioAnalyzerTestAccess::resetForRate(*fresh, rate, epoch);
        check(AudioAnalyzerTestAccess::mappingFingerprint(*analyzer) == AudioAnalyzerTestAccess::mappingFingerprint(*fresh),
              "repeated Learn reset keeps the mapping for the current sample rate");
        std::printf("LEARN_MAPPING rate=%.0f rateChangeUs=%.1f repeatedMeanUs=%.1f repeatedMaxUs=%.1f\n",
            rate, firstUs, repeatSumUs / 19.0, repeatMaxUs);
    }
    return failures == 0 ? 0 : 1;
}

int activeLearnEngineBenchmark()
{
#if JUCE_WINDOWS
    const auto toWindowsThreadId = [](juce::Thread::ThreadID id)
    {
        return static_cast<DWORD>(reinterpret_cast<uintptr_t>(id));
    };
#endif
    for (const int instances : { 1, 4 })
        for (const double rate : { 44100.0, 48000.0 })
            for (const int blockSize : { 64, 128 })
                for (const bool master : { false, true })
                    for (const bool full : { false, true })
                    {
                        if (instances == 4 && (rate != 48000.0 || blockSize != 64 || !master || !full)) continue;
                        constexpr double duration = 7.5, startAt = 0.8, pauseAt = 3.0, resumeAt = 3.4, finishAt = 6.4;
                        const int count = static_cast<int>(duration * rate / blockSize);
                        std::vector<std::unique_ptr<BalancerEngine>> engines;
                        std::vector<std::unique_ptr<juce::AudioBuffer<float>>> buffers;
#if JUCE_WINDOWS
                        std::vector<HANDLE> workers;
                        std::vector<double> workerStart;
#endif
                        for (int n = 0; n < instances; ++n)
                        {
                            auto engine = std::make_unique<BalancerEngine>();
                            engine->prepare(rate, blockSize, 2);
                            AudioAnalyzer::SpectralProfile profile;
                            ProfileManager::ReferenceProfile unused;
                            makeProfiles(profile, unused);
                            profile.hasSideEnergy = true;
                            profile.sideEnergyDb.fill(-40.0f);
                            engine->restoreLearnedProfile(profile);
#if JUCE_WINDOWS
                            const auto id = AudioAnalyzerTestAccess::workerThreadId(engine->getAnalyzer());
                            HANDLE worker = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, toWindowsThreadId(id));
                            workers.push_back(worker);
                            workerStart.push_back(threadCpuSeconds(worker));
#endif
                            engines.push_back(std::move(engine));
                            buffers.push_back(std::make_unique<juce::AudioBuffer<float>>(2, blockSize));
                        }
                        struct Phase { double maxUs = 0.0, maxLateUs = 0.0; uint64_t maxCycles = 0, maxOverCycles = 0; int over = 0, late = 0, blocks = 0; };
                        std::array<Phase, 3> phases{};
                        uint32_t peakQueue = 0;
                        const double deadlineUs = blockSize * 1.0e6 / rate;
                        BalancerProcessParams params;
                        params.isMasterMode = master;
                        params.matchAmount = 75.0f;
                        params.stereoMatch = 75.0f;
                        params.autoGain = false;
                        bool startedLearn = false, finishedLearn = false;
                        const auto start = std::chrono::steady_clock::now();
                        juce::ScopedNoDenormals noDenormals;
                        for (int block = 0; block < count; ++block)
                        {
                            const double seconds = block * static_cast<double>(blockSize) / rate;
                            const double previousSeconds = (block - 1) * static_cast<double>(blockSize) / rate;
                            const auto scheduled = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(seconds));
                            std::this_thread::sleep_until(scheduled);
                            if (!startedLearn && seconds >= startAt)
                            {
                                for (auto& engine : engines)
                                    if (full) engine->startFullLearn(!master);
                                    else engine->startLearn(!master);
                                startedLearn = true;
                            }
                            if (full && !finishedLearn && seconds >= finishAt)
                            {
                                for (auto& engine : engines) engine->finishLearn();
                                finishedLearn = true;
                            }
                            params.transportPlaying = !(full && seconds >= pauseAt && seconds < resumeAt);
                            const auto begin = std::chrono::steady_clock::now();
                            const double lateUs = std::max(0.0, std::chrono::duration<double, std::micro>(begin - scheduled).count());
                            for (int n = 0; n < instances; ++n)
                            {
                                auto& buffer = *buffers[static_cast<size_t>(n)];
                                for (int i = 0; i < blockSize; ++i)
                                {
                                    const double t = (static_cast<double>(block) * blockSize + i) / rate;
                                    const float l = static_cast<float>(0.12 * std::sin(juce::MathConstants<double>::twoPi * 109.0 * t)
                                        + 0.04 * std::sin(juce::MathConstants<double>::twoPi * 997.0 * t));
                                    const float r = static_cast<float>(0.1 * std::sin(juce::MathConstants<double>::twoPi * 109.0 * t + 0.3)
                                        + 0.035 * std::sin(juce::MathConstants<double>::twoPi * 997.0 * t + 0.6));
                                    buffer.setSample(0, i, l); buffer.setSample(1, i, r);
                                }
                            }
                            const auto callbackStart = std::chrono::steady_clock::now();
                            const bool wasLearning = engines.front()->isLearning();
#if JUCE_WINDOWS
                            ULONG64 cyclesBefore = 0, cyclesAfter = 0;
                            const bool haveCycles = QueryThreadCycleTime(GetCurrentThread(), &cyclesBefore) != 0;
#endif
                            for (int n = 0; n < instances; ++n)
                                engines[static_cast<size_t>(n)]->process(*buffers[static_cast<size_t>(n)], params);
#if JUCE_WINDOWS
                            if (haveCycles) QueryThreadCycleTime(GetCurrentThread(), &cyclesAfter);
#endif
                            const double elapsedUs = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - callbackStart).count();
                            auto& phase = phases[seconds < startAt ? 0u : (seconds < (full ? finishAt : 6.0) ? 1u : 2u)];
                            ++phase.blocks;
                            phase.maxUs = std::max(phase.maxUs, elapsedUs);
                            phase.over += elapsedUs > deadlineUs ? 1 : 0;
#if JUCE_WINDOWS
                            if (haveCycles && cyclesAfter >= cyclesBefore)
                            {
                                const uint64_t cycles = cyclesAfter - cyclesBefore;
                                phase.maxCycles = std::max(phase.maxCycles, cycles);
                                if (elapsedUs > deadlineUs)
                                    phase.maxOverCycles = std::max(phase.maxOverCycles, cycles);
                            }
#endif
                            phase.maxLateUs = std::max(phase.maxLateUs, lateUs);
                            phase.late += lateUs > deadlineUs ? 1 : 0;
                            const char* event = nullptr;
                            if (previousSeconds < startAt && seconds >= startAt) event = "start";
                            else if (full && previousSeconds < pauseAt && seconds >= pauseAt) event = "pause";
                            else if (full && previousSeconds < resumeAt && seconds >= resumeAt) event = "resume";
                            else if (full && previousSeconds < finishAt && seconds >= finishAt) event = "finish-request";
                            else if (wasLearning && !engines.front()->isLearning()) event = "profile-publish";
                            if (event != nullptr)
                                std::printf("LEARN_ENGINE_EVENT rate=%.0f block=%d mode=%s kind=%s instances=%d event=%s us=%.1f lateUs=%.1f\n",
                                    rate, blockSize, master ? "master" : "track", full ? "full" : "quick", instances,
                                    event, elapsedUs, lateUs);
                            for (auto& engine : engines)
                                peakQueue = std::max(peakQueue, AudioAnalyzerTestAccess::queueSize(engine->getAnalyzer()));
                        }
                        for (size_t phase = 0; phase < phases.size(); ++phase)
                            std::printf("LEARN_ENGINE rate=%.0f block=%d mode=%s kind=%s instances=%d phase=%zu maxUs=%.1f over=%d/%d lateMaxUs=%.1f late=%d budgetUs=%.1f peakQueue=%u maxCycles=%llu maxOverCycles=%llu\n",
                                rate, blockSize, master ? "master" : "track", full ? "full" : "quick", instances,
                                phase, phases[phase].maxUs, phases[phase].over, phases[phase].blocks,
                                phases[phase].maxLateUs, phases[phase].late, deadlineUs, peakQueue,
                                static_cast<unsigned long long>(phases[phase].maxCycles),
                                static_cast<unsigned long long>(phases[phase].maxOverCycles));
                        for (size_t n = 0; n < engines.size(); ++n)
                        {
                            std::printf("LEARN_ENGINE_RESULT instance=%zu result=%d active=%.3f\n", n,
                                static_cast<int>(engines[n]->getLearnResult()), engines[n]->getActiveLearnSeconds());
                            check(engines[n]->getLearnResult() == AudioAnalyzer::LearnResult::Succeeded,
                                  "paced engine Learn succeeds");
#if JUCE_WINDOWS
                            const double elapsed = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start).count();
                            const double end = threadCpuSeconds(workers[n]);
                            std::printf("LEARN_ENGINE_WORKER instance=%zu cpuMsPerSec=%.3f\n", n,
                                workerStart[n] < 0.0 || end < 0.0 ? -1.0 : (end - workerStart[n]) * 1000.0 / elapsed);
                            if (workers[n] != nullptr) CloseHandle(workers[n]);
#endif
                        }
                    }
    return failures == 0 ? 0 : 1;
}

int learnCallbackBenchmark()
{
#if JUCE_WINDOWS
    const int previousPriority = GetThreadPriority(GetCurrentThread());
    const bool highPriority = std::getenv("BALANCER_BENCH_HIGH_PRIORITY") != nullptr;
    if (highPriority && !SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST)) return 1;
#endif
    const auto toCurrentProfile = [](const auto& analyzer)
    {
        const auto source = analyzer.getLearnedProfile();
        AudioAnalyzer::SpectralProfile result;
        result.stereoDb = source.stereoDb;
        result.widthDb = source.widthDb;
        result.isValid = source.isValid;
        if constexpr (std::is_same_v<std::decay_t<decltype(analyzer)>, AudioAnalyzer>)
        {
            result.groupBin = source.groupBin;
            result.groupWeight = source.groupWeight;
            result.groupSampleRate = source.groupSampleRate;
            result.hasGroupWeights = source.hasGroupWeights;
            result.revision = source.revision;
            result.hasSideEnergy = source.hasSideEnergy;
            result.sideEnergyDb = source.sideEnergyDb;
            result.hasSeparateStereoProfile = source.hasSeparateStereoProfile;
            result.stereoProfileValid = source.stereoProfileValid;
            result.stereoProfileHasSideEnergy = source.stereoProfileHasSideEnergy;
            result.stereoSourceDb = source.stereoSourceDb;
            result.stereoWidthDb = source.stereoWidthDb;
            result.stereoSideEnergyDb = source.stereoSideEnergyDb;
        }
        return result;
    };

    if (std::getenv("BALANCER_MASTER_WORKER_STUDY") != nullptr
        || std::getenv("BALANCER_FULL_WORKER_STUDY") != nullptr)
    {
        for (const double rate : { 44100.0, 48000.0 })
            for (const int blockSize : { 64, 128 })
                benchmarkLearnCallbacks<AudioAnalyzer>(std::getenv("BALANCER_FULL_WORKER_STUDY") != nullptr
                    ? "full-master" : "repeated-master", blockSize, toCurrentProfile, rate);
    }
    else for (const int blockSize : { 64, 128 })
    {
        benchmarkLearnCallbacks<AudioAnalyzer>(std::getenv("BALANCER_STEREO_BASELINE") != nullptr
            ? "balanced-stereo-baseline" : "weighted-bass-stereo", blockSize, toCurrentProfile);
    }
#if JUCE_WINDOWS
    if (highPriority && !SetThreadPriority(GetCurrentThread(), previousPriority)) return 1;
#endif
    return failures == 0 ? 0 : 1;
}

int masterProfileTransitionStudy()
{
    constexpr double rate = 48000.0;
    constexpr int blockSize = 64;
    constexpr int switchBlock = 750;
    constexpr int blocks = 1500;
    ProfileManager profiles;
    const auto& reference = profiles.getProfile(true, 0);
    AudioAnalyzer::SpectralProfile before, after;
    before.isValid = after.isValid = true;
    before.stereoDb = reference.targetStereoDb;
    after.stereoDb = before.stereoDb;
    for (size_t band = 0; band < after.stereoDb.size(); ++band)
        after.stereoDb[band] += band < 16 ? 9.0f : -9.0f;
    auto changed = std::make_unique<MatchProcessor>();
    auto control = std::make_unique<MatchProcessor>();
    changed->prepare(rate, blockSize, 2);
    control->prepare(rate, blockSize, 2);
    juce::AudioBuffer<float> a(2, blockSize), b(2, blockSize);
    double previousDifference = 0.0, maxDifferenceSlope = 0.0, maxDifference = 0.0;
    double firstDifference = 0.0, maxSwitchSlope = 0.0, maxControlSlope = 0.0;
    double peakOutput = 0.0, slopeFirst20ms = 0.0;
    int peakDifferenceSlopeSample = 0;
    double previousA = 0.0, previousB = 0.0;
    bool finite = true;
    for (int block = 0; block < blocks; ++block)
    {
        for (int sample = 0; sample < blockSize; ++sample)
        {
            const double time = (block * blockSize + sample) / rate;
            const float value = 0.16f * static_cast<float>(std::sin(juce::MathConstants<double>::twoPi * 997.0 * time))
                + 0.08f * static_cast<float>(std::sin(juce::MathConstants<double>::twoPi * 110.0 * time));
            a.setSample(0, sample, value); a.setSample(1, sample, value);
            b.setSample(0, sample, value); b.setSample(1, sample, value);
        }
        changed->process(a, block < switchBlock ? before : after, reference, 100.0f, 0.0f, 0.0f, true, 0);
        control->process(b, before, reference, 100.0f, 0.0f, 0.0f, true, 0);
        if (block >= switchBlock)
        {
            for (int sample = 0; sample < blockSize; ++sample)
            {
                const double av = a.getSample(0, sample), bv = b.getSample(0, sample);
                const double difference = av - bv;
                finite = finite && std::isfinite(av) && std::isfinite(bv);
                if (block == switchBlock && sample == 0) firstDifference = std::abs(difference);
                maxDifference = std::max(maxDifference, std::abs(difference));
                const double differenceSlope = std::abs(difference - previousDifference);
                if (differenceSlope > maxDifferenceSlope)
                {
                    maxDifferenceSlope = differenceSlope;
                    peakDifferenceSlopeSample = (block - switchBlock) * blockSize + sample;
                }
                if ((block - switchBlock) * blockSize + sample < 960)
                    slopeFirst20ms = std::max(slopeFirst20ms, differenceSlope);
                maxSwitchSlope = std::max(maxSwitchSlope, std::abs(av - previousA));
                maxControlSlope = std::max(maxControlSlope, std::abs(bv - previousB));
                peakOutput = std::max(peakOutput, std::abs(av));
                previousDifference = difference; previousA = av; previousB = bv;
            }
        }
        else
        {
            previousA = a.getSample(0, blockSize - 1);
            previousB = b.getSample(0, blockSize - 1);
        }
    }
    std::printf("MASTER_TRANSITION rate=48000 block=64 firstDifference=%.9f maxDifference=%.9f maxDifferenceSlope=%.9f slopeFirst20ms=%.9f peakSlopeTimeMs=%.3f switchedSlope=%.9f staticSlope=%.9f peakOutput=%.9f finite=%d\n",
        firstDifference, maxDifference, maxDifferenceSlope, slopeFirst20ms,
        peakDifferenceSlopeSample * 1000.0 / rate, maxSwitchSlope, maxControlSlope, peakOutput, finite);
    check(finite && maxDifference > 0.001 && peakOutput < 1.0 && slopeFirst20ms < 0.045,
          "synthetic Master profile change is finite and smoother during the first 20 ms");
    return failures == 0 ? 0 : 1;
}

void stereoProfileTransitionRegression()
{
    for (const double rate : { 44100.0, 48000.0 })
        for (const int blockSize : { 64, 128 })
        {
            AudioAnalyzer::SpectralProfile before, after;
            ProfileManager::ReferenceProfile reference;
            makeProfiles(before, reference);
            before.hasSeparateStereoProfile = before.stereoProfileValid = before.stereoProfileHasSideEnergy = true;
            before.hasSideEnergy = true;
            before.widthDb.fill(-22.0f);
            before.sideEnergyDb.fill(-40.0f);
            before.stereoSourceDb = before.stereoDb;
            before.stereoWidthDb.fill(-22.0f);
            before.stereoSideEnergyDb.fill(-40.0f);
            reference.targetWidthDb.fill(-12.0f);
            after = before;
            ++after.revision;
            after.widthDb.fill(-5.0f);
            for (size_t band = 0; band < after.stereoDb.size(); ++band)
                after.stereoDb[band] += band < 16 ? 7.0f : -7.0f;
            after.stereoSourceDb = after.stereoDb;
            auto changed = std::make_unique<MatchProcessor>();
            auto control = std::make_unique<MatchProcessor>();
            changed->prepare(rate, blockSize, 2); control->prepare(rate, blockSize, 2);
            MatchProcessorTestAccess::stopControlOnly(*changed);
            MatchProcessorTestAccess::stopControlOnly(*control);
            juce::AudioBuffer<float> a(2, blockSize), b(2, blockSize);
            const int switchBlock = static_cast<int>(rate * 2.0 / blockSize);
            const int endBlock = switchBlock * 2;
            double previousDifference[2]{}, maxSlope = 0.0, firstDifference = 0.0, maxDifference = 0.0;
            bool finite = true;
            for (int block = 0; block < endBlock; ++block)
            {
                for (int i = 0; i < blockSize; ++i)
                {
                    const double time = (static_cast<double>(block) * blockSize + i) / rate;
                    const float mid = static_cast<float>(0.12 * std::sin(juce::MathConstants<double>::twoPi * 109.0 * time)
                        + 0.05 * std::sin(juce::MathConstants<double>::twoPi * 997.0 * time));
                    const float side = static_cast<float>(0.06 * std::cos(juce::MathConstants<double>::twoPi * 443.0 * time));
                    a.setSample(0, i, mid + side); a.setSample(1, i, mid - side);
                    b.setSample(0, i, mid + side); b.setSample(1, i, mid - side);
                }
                changed->process(a, block < switchBlock ? before : after, reference, 100.0f, 100.0f, 0.0f, true, 0);
                control->process(b, before, reference, 100.0f, 100.0f, 0.0f, true, 0);
                MatchProcessorTestAccess::stereoControlStep(*changed);
                MatchProcessorTestAccess::stereoControlStep(*control);
                for (int channel = 0; channel < 2; ++channel)
                    for (int i = 0; i < blockSize; ++i)
                    {
                        const double av = a.getSample(channel, i), bv = b.getSample(channel, i);
                        finite = finite && std::isfinite(av) && std::isfinite(bv);
                        const double difference = av - bv;
                        if (block == switchBlock && i == 0)
                            firstDifference = std::max(firstDifference, std::abs(difference));
                        if (block >= switchBlock)
                        {
                            maxDifference = std::max(maxDifference, std::abs(difference));
                            maxSlope = std::max(maxSlope, std::abs(difference - previousDifference[channel]));
                        }
                        previousDifference[channel] = difference;
                    }
            }
            std::printf("MASTER_STEREO_TRANSITION rate=%.0f block=%d firstDiff=%.9f maxDiff=%.9f maxDiffSlope=%.9f finite=%d\n",
                rate, blockSize, firstDifference, maxDifference, maxSlope, finite);
            check(finite && firstDifference < 0.01 && maxDifference > 0.001 && maxSlope < 0.1,
                  "Master tonal and Stereo profile transition remains finite without a large instantaneous step");
        }
}

struct StereoSpectrum
{
    Bands width{}, correlation{}, monoDb{}, tonal{};
    std::vector<double> midBins, sideBins;
    int frames = 0;
};

StereoSpectrum measureStereoSpectrum(const juce::AudioBuffer<float>& audio, double rate,
                                    const juce::AudioBuffer<float>* gateInput = nullptr)
{
    constexpr int size = AudioAnalyzer::fftSize, bins = AudioAnalyzer::numBins;
    StereoSpectrum result;
    result.midBins.resize(bins);
    result.sideBins.resize(bins);
    juce::dsp::FFT fft(AudioAnalyzer::fftOrder);
    juce::dsp::WindowingFunction<float> window(size, juce::dsp::WindowingFunction<float>::hann, false);
    std::vector<float> mid(2 * size), side(2 * size);
    std::vector<int> mapping(bins);
    std::array<int, numBands> counts{};
    std::array<double, numBands> m{}, s{}, l{}, r{};
    for (int bin = 1; bin < bins; ++bin)
    {
        const float frequency = static_cast<float>(bin * rate / size);
        int best = 0;
        float distance = std::numeric_limits<float>::max();
        for (int band = 0; band < numBands; ++band)
        {
            const float d = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
            if (d < distance) { distance = d; best = band; }
        }
        mapping[static_cast<size_t>(bin)] = best;
        ++counts[static_cast<size_t>(best)];
    }
    for (int start = 0; start + size <= audio.getNumSamples(); start += AudioAnalyzer::hopSize)
    {
        double energy = 0.0;
        std::fill(mid.begin(), mid.end(), 0.0f);
        std::fill(side.begin(), side.end(), 0.0f);
        for (int i = 0; i < size; ++i)
        {
            const float left = audio.getSample(0, start + i), right = audio.getSample(1, start + i);
            mid[static_cast<size_t>(i)] = 0.5f * (left + right);
            side[static_cast<size_t>(i)] = 0.5f * (left - right);
            if (gateInput == nullptr)
                energy += mid[static_cast<size_t>(i)] * mid[static_cast<size_t>(i)]
                    + side[static_cast<size_t>(i)] * side[static_cast<size_t>(i)];
            else
            {
                const double l = gateInput->getSample(0, start + i), r = gateInput->getSample(1, start + i);
                energy += 0.5 * (l * l + r * r);
            }
        }
        if (energy / size < 3.16e-7) continue;
        ++result.frames;
        window.multiplyWithWindowingTable(mid.data(), size);
        window.multiplyWithWindowingTable(side.data(), size);
        fft.performRealOnlyForwardTransform(mid.data(), true);
        fft.performRealOnlyForwardTransform(side.data(), true);
        for (int bin = 1; bin < bins; ++bin)
        {
            const auto index = static_cast<size_t>(2 * bin);
            const double mr = mid[index], mi = mid[index + 1], sr = side[index], si = side[index + 1];
            const double mp = mr * mr + mi * mi, sp = sr * sr + si * si;
            const auto b = static_cast<size_t>(mapping[static_cast<size_t>(bin)]);
            m[b] += mp; s[b] += sp;
            l[b] += (mr + sr) * (mr + sr) + (mi + si) * (mi + si);
            r[b] += (mr - sr) * (mr - sr) + (mi - si) * (mi - si);
            result.midBins[static_cast<size_t>(bin)] += mp;
            result.sideBins[static_cast<size_t>(bin)] += sp;
        }
    }
    double mean = 0.0;
    for (size_t b = 0; b < m.size(); ++b)
    {
        result.width[b] = static_cast<float>(10.0 * std::log10(std::max(1.0e-30, s[b]) / std::max(1.0e-30, m[b])));
        result.correlation[b] = static_cast<float>((m[b] - s[b]) / std::sqrt(std::max(1.0e-60, l[b] * r[b])));
        result.monoDb[b] = static_cast<float>(10.0 * std::log10(std::max(1.0e-30, m[b]) / std::max(1.0e-30, m[b] + s[b])));
        result.tonal[b] = static_cast<float>(10.0 * std::log10(std::max(1.0e-30, (m[b] + s[b]) / std::max(1, counts[b]))));
        mean += result.tonal[b];
    }
    for (auto& value : result.tonal) value -= static_cast<float>(mean / numBands);
    return result;
}

struct StereoRender
{
    juce::AudioBuffer<float> output;
    Bands model{}, integratedModel{};
    std::array<float, 4> gains{};
    double p99Us = 0.0, maxUs = 0.0, postGainMove = 0.0;
    int deadlineMisses = 0;
    int controlTicks = 0;
    double controlUs = 0.0, controlMaxUs = 0.0;
    double controlP99Us = 0.0;
    int stereoControlTicks = 0;
    double gainRoughRms = 0.0, gainRoughMax = 0.0;
};

StereoRender renderStereoDiagnosis(const juce::AudioBuffer<float>& input, double rate,
    const AudioAnalyzer::SpectralProfile& learned, const ProfileManager::ReferenceProfile& reference,
    float matchAmount, float stereoAmount, const StereoSpectrum& inputSpectrum, int blockSize = 128,
    bool legacy = false, int variant = 2, bool masterMode = false)
{
    auto mp = std::make_unique<MatchProcessor>();
    MatchProcessorTestAccess::stereoVariant(*mp, variant);
    mp->prepare(rate, blockSize, 2);
    MatchProcessorTestAccess::stopControlOnly(*mp);
    MatchProcessorTestAccess::LegacyStereo old;
    old.prepare(*mp, learned, reference, stereoAmount);
    const float productionAmount = legacy ? 0.0f : stereoAmount;
    StereoRender result;
    std::vector<double> controlTiming;
    juce::AudioBuffer<float> block(2, blockSize);
    for (int tick = 0; tick < 4000; ++tick)
    {
        block.clear();
        mp->process(block, learned, reference, matchAmount, productionAmount, 0.0f, masterMode, 0, false);
        MatchProcessorTestAccess::controlStep(*mp);
        const auto start = std::chrono::steady_clock::now();
        const bool pending = MatchProcessorTestAccess::stereoControlStep(*mp);
        const double cost = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        result.controlUs += cost; result.controlMaxUs = std::max(result.controlMaxUs, cost);
        controlTiming.push_back(cost);
        if (pending) result.stereoControlTicks = tick + 1;
        result.controlTicks = tick + 1;
        if (tick > 200 && (masterMode || MatchProcessorTestAccess::jointSolverFinished(*mp)) && !pending) break;
    }
    for (int warm = 0; warm < 1000; ++warm)
    {
        block.clear();
        mp->process(block, learned, reference, matchAmount, productionAmount, 0.0f, masterMode, 0, false);
    }
    result.gains = legacy ? old.gains : MatchProcessorTestAccess::stereoGains(*mp);
    std::sort(controlTiming.begin(), controlTiming.end());
    result.controlP99Us = controlTiming[static_cast<size_t>(0.99 * (controlTiming.size() - 1))];
    const auto allGainsBefore = MatchProcessorTestAccess::allStereoGains(*mp);
    const auto smoothedBefore = MatchProcessorTestAccess::smoothedStereoGains(*mp);
    if (!legacy)
    {
        const auto gains = MatchProcessorTestAccess::allStereoGains(*mp);
        int previous = 0, differences = 0;
        for (size_t i = 1; i + 1 < gains.size(); ++i)
        {
            if (!MatchProcessorTestAccess::stereoShapeActive(*mp, static_cast<int>(i))) continue;
            const double difference = gains[i] - gains[static_cast<size_t>(previous)];
            result.gainRoughRms += difference * difference;
            result.gainRoughMax = std::max(result.gainRoughMax, std::abs(difference));
            previous = static_cast<int>(i);
            ++differences;
        }
        result.gainRoughRms = std::sqrt(result.gainRoughRms / std::max(1, differences));
    }
    result.output.setSize(2, input.getNumSamples());
    GainProcessor gain;
    gain.prepare(rate, blockSize, 2);
    std::vector<double> timing;
    for (int offset = 0; offset < input.getNumSamples(); offset += blockSize)
    {
        const int count = std::min(blockSize, input.getNumSamples() - offset);
        block.setSize(2, count, false, false, true);
        for (int channel = 0; channel < 2; ++channel) block.copyFrom(channel, 0, input, channel, offset, count);
        const auto start = std::chrono::steady_clock::now();
        gain.captureInput(block);
        mp->process(block, learned, reference, matchAmount, productionAmount, 0.0f, masterMode, 0, false);
        if (legacy) old.process(block);
        gain.process(block, 0.0f, false, false);
        const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        timing.push_back(elapsed);
        if (elapsed > count * 1.0e6 / rate) ++result.deadlineMisses;
        for (int channel = 0; channel < 2; ++channel) result.output.copyFrom(channel, offset, block, channel, 0, count);
    }
    std::sort(timing.begin(), timing.end());
    result.p99Us = timing[static_cast<size_t>(0.99 * (timing.size() - 1))];
    result.maxUs = timing.back();
    const auto after = legacy ? old.gains : MatchProcessorTestAccess::stereoGains(*mp);
    for (size_t i = 0; i < after.size(); ++i)
        result.postGainMove = std::max(result.postGainMove, static_cast<double>(std::abs(after[i] - result.gains[i])));
    if (!legacy)
    {
        const auto allGainsAfter = MatchProcessorTestAccess::allStereoGains(*mp);
        const auto smoothedAfter = MatchProcessorTestAccess::smoothedStereoGains(*mp);
        for (size_t i = 0; i < allGainsAfter.size(); ++i)
            result.postGainMove = std::max(result.postGainMove, static_cast<double>(std::max(
                std::abs(allGainsAfter[i] - allGainsBefore[i]), std::abs(smoothedAfter[i] - smoothedBefore[i]))));
    }
    for (int band = 0; band < numBands; ++band)
        result.model[static_cast<size_t>(band)] = legacy ? old.response(AudioAnalyzer::getBandCenterFrequency(band))
            : MatchProcessorTestAccess::stereoResponse(*mp, AudioAnalyzer::getBandCenterFrequency(band));
    std::array<double, numBands> sidePower{}, midPower{};
    for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
    {
        const float frequency = static_cast<float>(bin * rate / AudioAnalyzer::fftSize);
        int best = 0; float distance = std::numeric_limits<float>::max();
        for (int band = 0; band < numBands; ++band)
        {
            const float d = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
            if (d < distance) { distance = d; best = band; }
        }
        const auto b = static_cast<size_t>(best), k = static_cast<size_t>(bin);
        sidePower[b] += inputSpectrum.sideBins[k] * std::pow(10.0,
            (legacy ? old.response(frequency) : MatchProcessorTestAccess::stereoResponse(*mp, frequency)) / 10.0);
        midPower[b] += inputSpectrum.midBins[k];
    }
    for (size_t b = 0; b < sidePower.size(); ++b)
        result.integratedModel[b] = static_cast<float>(10.0 * std::log10(std::max(1.0e-30, sidePower[b]) / std::max(1.0e-30, midPower[b])));
    return result;
}

void stereoModelCounterfactuals(double rate, const AudioAnalyzer::SpectralProfile& learned,
    const Bands& wholeWidth, const Bands& referenceWidth)
{
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(rate, 128, 2); MatchProcessorTestAccess::stopControlOnly(*mp);
    const auto basis = MatchProcessorTestAccess::stereoBasis(*mp);
    for (int variant = 0; variant < 5; ++variant)
    {
        // Test-only coordinate descent on the production unit-shelf basis.
        // Variant 4 adds broadband Side gain; this is a model, not rendered audio.
        const bool broadband = variant == 4;
        const bool wholeLearn = variant >= 3;
        const bool clipDelta = variant < 2;
        const bool bounded = variant != 1;
        std::array<double, 3> gains{};
        const int dimensions = broadband ? 3 : 2;
        Bands desired{};
        for (size_t b = 0; b < desired.size(); ++b)
        {
            const float d = referenceWidth[b] - (wholeLearn ? wholeWidth[b] : learned.widthDb[b]);
            desired[b] = clipDelta ? juce::jlimit(-24.0f, 18.0f, d) : d;
        }
        const auto feature = [&](int dimension, size_t b) -> double
        {
            return dimension == 2 ? 1.0 : basis[static_cast<size_t>(dimension)][b];
        };
        for (int sweep = 0; sweep < 200; ++sweep)
            for (int dimension = 0; dimension < dimensions; ++dimension)
            {
                double numerator = 0.0, denominator = 0.0;
                for (size_t b = 0; b < desired.size(); ++b)
                {
                    double residual = desired[b];
                    for (int other = 0; other < dimensions; ++other)
                        if (other != dimension) residual -= gains[static_cast<size_t>(other)] * feature(other, b);
                    numerator += feature(dimension, b) * residual;
                    denominator += feature(dimension, b) * feature(dimension, b);
                }
                gains[static_cast<size_t>(dimension)] = denominator > 0.0 ? numerator / denominator : 0.0;
                if (bounded)
                    gains[static_cast<size_t>(dimension)] = juce::jlimit(
                        dimension == 0 ? -18.0 : -12.0, 12.0, gains[static_cast<size_t>(dimension)]);
            }
        double sq = 0.0, maxError = 0.0, midSq = 0.0;
        for (size_t b = 0; b < desired.size(); ++b)
        {
            double correction = 0.0;
            for (int dimension = 0; dimension < dimensions; ++dimension)
                correction += gains[static_cast<size_t>(dimension)] * feature(dimension, b);
            const double error = wholeWidth[b] + correction - referenceWidth[b];
            sq += error * error; maxError = std::max(maxError, std::abs(error));
            if (b >= 12 && b < 22) midSq += error * error;
        }
        std::printf("STEREO_MODEL variant=%d clipDelta=%d caps=%d wholeLearn=%d broadband=%d gains=%.4f/%.4f/%.4f RMS=%.4f max=%.4f midRMS=%.4f\n",
            variant, clipDelta, bounded, wholeLearn, broadband, gains[0], gains[1], gains[2],
            std::sqrt(sq / 32), maxError, std::sqrt(midSq / 10));
    }
}

int stereoMatchDiagnosis()
{
    const char* trackPath = std::getenv("BALANCER_TRACK_WAV");
    const char* refPath = std::getenv("BALANCER_REFERENCE_WAV");
    const char* xmlPath = std::getenv("BALANCER_TRACK_PROFILE_XML");
    if (trackPath == nullptr || refPath == nullptr || xmlPath == nullptr)
    {
        std::printf("Stereo diagnosis requires BALANCER_TRACK_WAV, BALANCER_REFERENCE_WAV and BALANCER_TRACK_PROFILE_XML\n");
        return 1;
    }
    juce::AudioFormatManager formats; formats.registerBasicFormats();
    const auto read = [&](const char* path, double& rate)
    {
        juce::AudioBuffer<float> audio;
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(juce::File(juce::String::fromUTF8(path))));
        if (reader == nullptr || reader->numChannels != 2 || reader->lengthInSamples > std::numeric_limits<int>::max()) return audio;
        rate = reader->sampleRate;
        audio.setSize(2, static_cast<int>(reader->lengthInSamples));
        if (!reader->read(&audio, 0, audio.getNumSamples(), 0, true, true)) audio.setSize(0, 0);
        return audio;
    };
    double rate = 0.0, refRate = 0.0;
    const auto input = read(trackPath, rate), referenceAudio = read(refPath, refRate);
    AudioAnalyzer::SpectralProfile xmlLearned;
    ProfileManager::ReferenceProfile reference;
    if (input.getNumSamples() < rate * 5.0 || referenceAudio.getNumSamples() == 0
        || rate != refRate || !loadOfflineProfiles(xmlPath, xmlLearned, reference)) return 1;
    auto analyzer = std::make_unique<AudioAnalyzer>();
    analyzer->prepare(rate, 512, 2); analyzer->startLearn();
    juce::AudioBuffer<float> learnBlock(2, 512);
    for (int offset = 0; offset < rate * 5.0; offset += 512)
    {
        for (int channel = 0; channel < 2; ++channel) learnBlock.copyFrom(channel, 0, input, channel, offset, 512);
        analyzer->process(learnBlock);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (analyzer->isLearning() && std::chrono::steady_clock::now() < deadline)
    {
        analyzer->process(learnBlock); std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto learned = analyzer->getLearnedProfile();
    check(learned.isValid && learned.hasGroupWeights, "Stereo diagnosis obtains actual five-second weighted Learn");
    if (!learned.isValid) return 1;
    const auto in = measureStereoSpectrum(input, rate), ref = measureStereoSpectrum(referenceAudio, rate);
    const auto reliability = MatchProcessorTestAccess::stereoWeights(learned);
    stereoModelCounterfactuals(rate, learned, in.width, reference.targetWidthDb);
    std::array<StereoSpectrum, 3> paired;
    std::array<Bands, 3> balancedWidths{}, weightedOnlyWidths{};
    std::array<double, 3> legacyRms{};
    std::array<Bands, 3> pairedModel{};
    const auto rms = [](const Bands& a, const Bands& b, int start, int end)
    {
        double sq = 0.0;
        for (int band = start; band < end; ++band) { const double d = a[static_cast<size_t>(band)] - b[static_cast<size_t>(band)]; sq += d * d; }
        return std::sqrt(sq / (end - start));
    };
    const auto weightedRms = [&](const Bands& a, const Bands& b)
    {
        double square = 0, total = 0;
        for (size_t band = 0; band < a.size(); ++band)
        {
            const double error = a[band] - b[band];
            square += reliability[band] * error * error; total += reliability[band];
        }
        return total > 0 ? std::sqrt(square / total) : 0.0;
    };
    std::printf("STEREO_UNCORRECTED RMS=%.4f weighted=%.4f\n",
        rms(in.width, ref.width, 0, 32), weightedRms(in.width, ref.width));
    std::printf("STEREO_INPUT rate=%.0f samples=%d frames=%d refFrames=%d ref=THrone Drums XML; width un-clipped S/M power dB\n", rate, input.getNumSamples(), in.frames, ref.frames);
    std::printf("STEREO_PROFILE width RMS Learn-whole=%.4f XMLref-WAVref=%.4f XMLsource-Learn=%.4f\n",
        rms(learned.widthDb, in.width, 0, 32), rms(reference.targetWidthDb, ref.width, 0, 32), rms(xmlLearned.widthDb, learned.widthDb, 0, 32));
    for (int mi = 0; mi < 3; ++mi)
    {
        const float match = 50.0f + 25.0f * mi;
        const auto oldRender = renderStereoDiagnosis(input, rate, learned, reference, match, match, in, 128, true);
        const auto oldOut = measureStereoSpectrum(oldRender.output, rate);
        legacyRms[static_cast<size_t>(mi)] = rms(oldOut.width, ref.width, 0, 32);
        std::printf("STEREO_LEGACY match=%.0f stereo=%.0f widthRMS=%.4f p99=%.2f max=%.2f\n",
            match, match, legacyRms[static_cast<size_t>(mi)], oldRender.p99Us, oldRender.maxUs);
        const auto baselineRender = renderStereoDiagnosis(input, rate, learned, reference, match, 0.0f, in);
        const auto baseline = measureStereoSpectrum(baselineRender.output, rate);
        std::printf("STEREO_BASE match=%.0f widthRMS=%.4f tonalREF=%.4f p99=%.2fus max=%.2fus misses=%d\n",
            match, rms(baseline.width, ref.width, 0, 32), rms(baseline.tonal, ref.tonal, 0, 32),
            baselineRender.p99Us, baselineRender.maxUs, baselineRender.deadlineMisses);
        for (int si = 0; si < 3; ++si)
        {
            const float stereo = 50.0f + 25.0f * si;
            const auto render = renderStereoDiagnosis(input, rate, learned, reference, match, stereo, baseline);
            const auto out = measureStereoSpectrum(render.output, rate);
            if (mi == 2)
            {
                for (int variant = 0; variant < 2; ++variant)
                {
                    const auto balanced = renderStereoDiagnosis(input, rate, learned, reference, match, stereo, baseline, 128, false, variant);
                    const auto balancedOut = measureStereoSpectrum(balanced.output, rate);
                    if (variant == 0) balancedWidths[static_cast<size_t>(si)] = balancedOut.width;
                    else weightedOnlyWidths[static_cast<size_t>(si)] = balancedOut.width;
                    std::printf("STEREO_BASS_COMPARE variant=%d stereo=%.0f RMS=%.4f weighted=%.4f rough=%.4f/%.4f p99=%.2f max=%.2f ticks=%d controlMax=%.2f\n",
                        variant, stereo, rms(balancedOut.width, ref.width, 0, 32), weightedRms(balancedOut.width, ref.width),
                        balanced.gainRoughRms, balanced.gainRoughMax, balanced.p99Us, balanced.maxUs,
                        balanced.controlTicks, balanced.controlMaxUs);
                }
                std::printf("STEREO_BASS_COMPARE variant=2 stereo=%.0f RMS=%.4f weighted=%.4f rough=%.4f/%.4f\n",
                    stereo, rms(out.width, ref.width, 0, 32), weightedRms(out.width, ref.width),
                    render.gainRoughRms, render.gainRoughMax);
                std::printf("STEREO_BASS_CONTROL stereo=%.0f activeTicks=%d p99=%.2f max=%.2f total=%.2f\n",
                    stereo, render.stereoControlTicks, render.controlP99Us, render.controlMaxUs, render.controlUs);
            }
            Bands expected;
            double monoMax = 0.0; float maxWidthError = 0.0f, minCorrelation = 1.0f, maxTonalDelta = 0.0f;
            double roughness = 0.0; float roughMax = 0.0f;
            for (int band = 0; band < 32; ++band)
            {
                const auto b = static_cast<size_t>(band);
                expected[b] = baseline.width[b] + render.model[b];
                maxWidthError = std::max(maxWidthError, std::abs(out.width[b] - ref.width[b]));
                minCorrelation = std::min(minCorrelation, out.correlation[b]);
                maxTonalDelta = std::max(maxTonalDelta, std::abs(out.tonal[b] - baseline.tonal[b]));
                if (band > 0) { const float delta = render.model[b] - render.model[b - 1]; roughness += delta * delta; roughMax = std::max(roughMax, std::abs(delta)); }
            }
            for (int sample = 0; sample < input.getNumSamples(); ++sample)
                monoMax = std::max(monoMax, std::abs(0.5 * (render.output.getSample(0, sample) + render.output.getSample(1, sample)
                    - baselineRender.output.getSample(0, sample) - baselineRender.output.getSample(1, sample))));
            std::printf("STEREO_GRID match=%.0f stereo=%.0f widthRMS=%.4f max=%.4f lowRMS=%.4f topRMS=%.4f centerModelRMS=%.4f integratedRMS=%.4f shelves=%.4f/%.4f rough=%.4f/%.4f minRho=%.4f monoSampleMax=%.9f tonalRMSdelta=%.4f tonalMaxdelta=%.4f tonalREF=%.4f p99=%.2fus max=%.2fus misses=%d stableMove=%.9f\n",
                match, stereo, rms(out.width, ref.width, 0, 32), maxWidthError, rms(out.width, ref.width, 0, 12),
                rms(out.width, ref.width, 22, 32), rms(out.width, expected, 0, 32), rms(out.width, render.integratedModel, 0, 32),
                render.gains[0], render.gains[1], std::sqrt(roughness / 31), roughMax, minCorrelation, monoMax,
                rms(out.tonal, baseline.tonal, 0, 32), maxTonalDelta, rms(out.tonal, ref.tonal, 0, 32),
                render.p99Us, render.maxUs, render.deadlineMisses, render.postGainMove);
            std::printf("STEREO_CONTROL ticks=%d total=%.2fus maxTick=%.2fus avgActiveCPU=%.3fms/s\n",
                render.controlTicks, render.controlUs, render.controlMaxUs,
                render.controlUs / std::max(1, render.controlTicks) * 0.5);
            std::printf("STEREO_GAIN_ROUGH rms=%.4f max=%.4f\n", render.gainRoughRms, render.gainRoughMax);
            check(monoMax < 0.000001 && render.postGainMove < 0.00001, "Stereo shelves preserve Mid/mono samples and settle without drift");
            if (mi == si) { paired[static_cast<size_t>(mi)] = out; pairedModel[static_cast<size_t>(mi)] = render.model; }
        }
    }
    check(rms(paired[2].width, ref.width, 0, 32) < legacyRms[2] * 0.85,
          "Broad Stereo Match improves actual drum width error by at least 15 percent vs two shelves");
    check(weightedRms(paired[2].width, ref.width) < weightedRms(balancedWidths[2], ref.width) * 0.90
        && rms(paired[2].width, ref.width, 0, 32) < rms(balancedWidths[2], ref.width, 0, 32),
        "Weighted bass forms improve actual weighted and unweighted drum width vs balanced baseline");
    check(weightedRms(paired[2].width, ref.width) < weightedRms(weightedOnlyWidths[2], ref.width) * 0.97,
        "Extra bass forms add measured value beyond weighting alone");
    std::printf("STEREO_BANDS Hz IN Learn XMLREF WAVREF OUT50 OUT75 OUT100 ERR100 MODEL100 RHO_IN RHO_REF RHO_OUT MONO_IN MONO_REF MONO_OUT\n");
    for (int band = 0; band < 32; ++band)
    {
        const auto b = static_cast<size_t>(band);
        std::printf("STEREO_BAND %.1f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %+.4f %+.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
            AudioAnalyzer::getBandCenterFrequency(band), in.width[b], learned.widthDb[b], reference.targetWidthDb[b], ref.width[b],
            paired[0].width[b], paired[1].width[b], paired[2].width[b], paired[2].width[b] - ref.width[b], pairedModel[2][b],
            in.correlation[b], ref.correlation[b], paired[2].correlation[b], in.monoDb[b], ref.monoDb[b], paired[2].monoDb[b]);
        std::printf("STEREO_RELIABILITY Hz=%.1f weight=%.6f sideEnergy=%.4f\n",
            AudioAnalyzer::getBandCenterFrequency(band), reliability[b], learned.sideEnergyDb[b]);
        std::printf("STEREO_BASS_BAND Hz=%.1f baseline50=%.4f baseline75=%.4f baseline100=%.4f new50=%.4f new75=%.4f new100=%.4f ref=%.4f\n",
            AudioAnalyzer::getBandCenterFrequency(band), balancedWidths[0][b], balancedWidths[1][b], balancedWidths[2][b],
            paired[0].width[b], paired[1].width[b], paired[2].width[b], ref.width[b]);
    }
    auto monoProcessor = std::make_unique<MatchProcessor>();
    monoProcessor->prepare(rate, 128, 2); MatchProcessorTestAccess::stopControlOnly(*monoProcessor);
    auto monoLearn = learned; monoLearn.widthDb.fill(-60.0f);
    auto wideRef = reference; wideRef.targetWidthDb.fill(-12.0f);
    juce::AudioBuffer<float> mono(2, 128);
    for (int block = 0; block < 1000; ++block)
    {
        for (int sample = 0; sample < 128; ++sample)
        {
            const float v = 0.1f * std::sin(static_cast<float>(block * 128 + sample) * 0.1f);
            mono.setSample(0, sample, v); mono.setSample(1, sample, v);
        }
        monoProcessor->process(mono, monoLearn, wideRef, 0.0f, 100.0f, 0.0f, false, 0, false);
    }
    const auto monoGains = MatchProcessorTestAccess::stereoGains(*monoProcessor);
    std::printf("STEREO_MONO_GUARD learnedWidth=-60 ref=-12 shelves=%.4f/%.4f actualLRdiff=%.9f\n",
        monoGains[0], monoGains[1], mono.getSample(0, 127) - mono.getSample(1, 127));
    for (const int blockSize : {64, 128})
    {
        const auto baseline = renderStereoDiagnosis(input, rate, learned, reference, 100.0f, 0.0f, in, blockSize);
        const auto balanced = renderStereoDiagnosis(input, rate, learned, reference, 100.0f, 100.0f, in, blockSize, false, 0);
        const auto adjusted = renderStereoDiagnosis(input, rate, learned, reference, 100.0f, 100.0f, in, blockSize);
        std::printf("STEREO_CPU block=%d baselineP99=%.2f max=%.2f stereoP99=%.2f max=%.2f deadline=%.2f misses=%d/%d\n",
            blockSize, baseline.p99Us, baseline.maxUs, adjusted.p99Us, adjusted.maxUs,
            blockSize * 1.0e6 / rate, baseline.deadlineMisses, adjusted.deadlineMisses);
        std::printf("STEREO_BASS_CPU block=%d balancedP99=%.2f max=%.2f weightedBassP99=%.2f max=%.2f budget=%.2f misses=%d/%d controlP99=%.2f/%.2f controlMax=%.2f/%.2f\n",
            blockSize, balanced.p99Us, balanced.maxUs, adjusted.p99Us, adjusted.maxUs, blockSize * 1.0e6 / rate,
            balanced.deadlineMisses, adjusted.deadlineMisses, balanced.controlP99Us, adjusted.controlP99Us,
            balanced.controlMaxUs, adjusted.controlMaxUs);
    }
    auto movement = std::make_unique<MatchProcessor>();
    movement->prepare(rate, 64, 2); MatchProcessorTestAccess::stopControlOnly(*movement);
    juce::AudioBuffer<float> silence(2, 64); silence.clear();
    std::array<float, 4> previous{};
    double maxStep = 0.0;
    for (int block = 0; block < 250; ++block)
    {
        const float amount = block < 125 ? 100.0f : 50.0f;
        movement->process(silence, learned, reference, 0.0f, amount, 0.0f, false, 0, false);
        const auto gains = MatchProcessorTestAccess::stereoGains(*movement);
        maxStep = std::max(maxStep, static_cast<double>(std::abs(gains[2] - previous[2])));
        if (block == 0 || block == 7 || block == 15 || block == 31 || block == 124 || block == 125 || block == 156 || block == 249)
            std::printf("STEREO_SMOOTH sample=%d amount=%.0f target=%.4f actual=%.4f\n",
                (block + 1) * 64, amount, gains[0], gains[2]);
        previous = gains;
    }
    std::printf("STEREO_SMOOTH max64SampleGainStep=%.4f dB\n", maxStep);
    return failures == 0 ? 0 : 1;
}

void stereoProductionRegression(bool masterMode = false)
{
    {
        AudioAnalyzer::SpectralProfile energy;
        energy.isValid = true; energy.hasSideEnergy = true;
        energy.stereoDb.fill(0.0f); energy.widthDb.fill(-20.0f); energy.sideEnergyDb.fill(-40.0f);
        energy.stereoDb[5] = -20.0f; energy.sideEnergyDb[6] = -120.0f;
        energy.widthDb[7] = -60.0f;
        auto weights = MatchProcessorTestAccess::stereoWeights(energy);
        check(weights[5] < weights[4] * 0.2f && weights[6] == 0.0f && weights[7] == 0.0f,
            "Reliability weighting downweights weak source energy and excludes absent/noisy Side");
        for (auto& value : energy.sideEnergyDb) value -= 12.0f;
        const auto quieterWeights = MatchProcessorTestAccess::stereoWeights(energy);
        bool levelInvariant = true;
        for (size_t b = 0; b < weights.size(); ++b) levelInvariant = levelInvariant && std::abs(weights[b] - quieterWeights[b]) < 0.0001f;
        check(levelInvariant, "Reliability weights are level-invariant away from the absolute noise floor");
    }
    const auto rms = [](const Bands& values)
    {
        double square = 0.0;
        for (const auto value : values) square += value * value;
        return std::sqrt(square / values.size());
    };
    for (int scenario = 0; scenario < 10; ++scenario)
    {
        constexpr double rate = 48000.0;
        juce::AudioBuffer<float> input(2, AudioAnalyzer::fftSize * 3);
        input.clear();
        for (int band = 0; band < numBands; ++band)
        {
            const double frequency = AudioAnalyzer::getBandCenterFrequency(band);
            const double position = static_cast<double>(band) / (numBands - 1);
            double amplitude = 0.004;
            if (scenario == 4) amplitude *= std::pow(10.0, -position * 1.5);
            if (scenario == 5) amplitude *= std::pow(10.0, -(1.0 - position) * 1.5);
            const double width = scenario == 1 ? -75.0 : scenario == 3 ? -3.0 : -18.0;
            const double sideAmplitude = scenario == 0 ? 0.0 : amplitude * std::pow(10.0, width / 20.0);
            for (int sample = 0; sample < input.getNumSamples(); ++sample)
            {
                const double phase = 2.0 * juce::MathConstants<double>::pi * frequency * sample / rate;
                const float mid = static_cast<float>(amplitude * std::sin(phase + band * 0.3));
                const float side = static_cast<float>(sideAmplitude * std::cos(phase + band * 0.71));
                input.addSample(0, sample, mid + side);
                input.addSample(1, sample, mid - side);
            }
        }
        const auto in = measureStereoSpectrum(input, rate);
        AudioAnalyzer::SpectralProfile learned;
        learned.isValid = true; learned.hasSideEnergy = true;
        learned.stereoDb = in.tonal;
        ProfileManager::ReferenceProfile reference;
        reference.targetStereoDb = in.tonal;
        Bands requested{};
        std::array<double, numBands> sideBandPower{};
        for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
        {
            const double frequency = bin * rate / AudioAnalyzer::fftSize;
            int closest = 0; double distance = std::numeric_limits<double>::max();
            for (int band = 0; band < numBands; ++band)
            {
                const double d = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
                if (d < distance) { distance = d; closest = band; }
            }
            sideBandPower[static_cast<size_t>(closest)] += in.sideBins[static_cast<size_t>(bin)];
        }
        for (size_t b = 0; b < requested.size(); ++b)
        {
            const float position = static_cast<float>(b) / (numBands - 1);
            learned.widthDb[b] = scenario <= 1 ? -60.0f : in.width[b];
            learned.sideEnergyDb[b] = static_cast<float>(10.0 * std::log10(std::max(1.0e-20, sideBandPower[b]
                / std::max(1, in.frames) * std::pow(2.0 / AudioAnalyzer::fftSize, 2.0))));
            const float bassTransition = scenario == 8 ? 60.0f : scenario == 9 ? 160.0f : 100.0f;
            const float bassPosition = std::log2(AudioAnalyzer::getBandCenterFrequency(static_cast<int>(b)) / bassTransition);
            requested[b] = scenario <= 1 ? 10.0f : scenario == 3 ? -5.0f
                : scenario == 6 ? 5.0f * std::sin(position * juce::MathConstants<float>::twoPi)
                : scenario >= 7 ? 5.0f * std::tanh(bassPosition) * std::exp(-std::pow(bassPosition / 3.0f, 2.0f))
                : 3.0f + 4.0f * std::sin(position * juce::MathConstants<float>::pi);
            reference.targetWidthDb[b] = learned.widthDb[b] + requested[b];
        }
        double previousCorrection = -1.0;
        double fullLegacyError = 0.0, fullNewError = 0.0;
        const auto weights = MatchProcessorTestAccess::stereoWeights(learned);
        const auto weightedError = [&](const Bands& curve)
        {
            double square = 0.0, total = 0.0;
            for (size_t b = 0; b < curve.size(); ++b)
            {
                const double error = curve[b] - reference.targetWidthDb[b];
                square += weights[b] * error * error; total += weights[b];
            }
            return total > 0.0 ? std::sqrt(square / total) : 0.0;
        };
        std::printf("STEREO_SYNTH_UNCORRECTED scenario=%d weighted=%.4f\n", scenario, weightedError(in.width));
        for (const float amount : { 50.0f, 75.0f, 100.0f })
        {
            const auto render = renderStereoDiagnosis(input, rate, learned, reference, 0.0f, amount, in, 64, false, 2, masterMode);
            const auto out = measureStereoSpectrum(render.output, rate);
            const auto balanced = renderStereoDiagnosis(input, rate, learned, reference, 0.0f, amount, in, 64, false, 0, masterMode);
            const auto balancedOut = measureStereoSpectrum(balanced.output, rate);
            Bands baselineError{};
            for (size_t b = 0; b < baselineError.size(); ++b) baselineError[b] = balancedOut.width[b] - reference.targetWidthDb[b];
            std::printf("STEREO_SYNTH_BASS scenario=%d amount=%.0f baselineRMS=%.4f baselineWeighted=%.4f newWeighted=%.4f baselineRough=%.4f/%.4f\n",
                scenario, amount, rms(baselineError), weightedError(balancedOut.width), weightedError(out.width), balanced.gainRoughRms, balanced.gainRoughMax);
            if (scenario > 1)
                check(weightedError(out.width) <= weightedError(balancedOut.width) + 0.20,
                    "Weighted bass solution preserves accuracy on reliable synthetic energy");
            if (scenario == 7 && amount == 100.0f)
                check(weightedError(out.width) < weightedError(balancedOut.width) * 0.75,
                    "Extra generic bass shapes improve narrow-deep/broad-upper-bass matching");
            Bands error{}, measuredCorrection{};
            double roughness = 0, roughMax = 0, maxResponse = 0, monoMax = 0, minimumCorrelation = 1;
            for (size_t b = 0; b < error.size(); ++b)
            {
                error[b] = out.width[b] - reference.targetWidthDb[b];
                measuredCorrection[b] = out.width[b] - in.width[b];
                maxResponse = std::max(maxResponse, std::abs(static_cast<double>(render.model[b])));
                minimumCorrelation = std::min(minimumCorrelation, static_cast<double>(out.correlation[b]));
                if (b > 0)
                {
                    const double d = render.model[b] - render.model[b - 1];
                    roughness += d * d; roughMax = std::max(roughMax, std::abs(d));
                }
            }
            for (int sample = 0; sample < input.getNumSamples(); ++sample)
                monoMax = std::max(monoMax, std::abs(0.5 * (render.output.getSample(0, sample) + render.output.getSample(1, sample)
                    - input.getSample(0, sample) - input.getSample(1, sample))));
            std::printf("STEREO_SYNTH scenario=%d amount=%.0f errorRMS=%.4f correctionRMS=%.4f rough=%.4f/%.4f maxResponse=%.4f minRho=%.4f monoMax=%.9f stable=%.9f p99=%.2f max=%.2f ticks=%d controlTotal=%.2f maxTick=%.2f\n",
                scenario, amount, rms(error), rms(measuredCorrection), std::sqrt(roughness / 31), roughMax, maxResponse,
                minimumCorrelation, monoMax, render.postGainMove, render.p99Us, render.maxUs, render.controlTicks,
                render.controlUs, render.controlMaxUs);
            check(monoMax < 0.000001 && render.postGainMove < 0.00001, "Stereo synthetic preserves mono sum and settles");
            check(maxResponse <= 18.0001 && roughMax < 3.0, "Stereo response is bounded and broadly smooth");
            check(render.gainRoughMax <= 6.0001, "Adjacent broad Stereo filter gains stay within six dB");
            if (scenario <= 1)
                check(*std::max_element(render.model.begin(), render.model.end()) < 0.0001f,
                    "Mono and weak Side receive no invented boost");
            else
            {
                check(rms(measuredCorrection) > previousCorrection + 0.2, "50/75/100 Stereo correction degrees are distinct");
                previousCorrection = rms(measuredCorrection);
                if (amount == 100.0f)
                {
                    fullNewError = rms(error);
                    const Bands newError = error;
                    const auto old = renderStereoDiagnosis(input, rate, learned, reference, 0.0f, amount, in, 64, true, 2, masterMode);
                    const auto oldOut = measureStereoSpectrum(old.output, rate);
                    for (size_t b = 0; b < error.size(); ++b) error[b] = oldOut.width[b] - reference.targetWidthDb[b];
                    fullLegacyError = rms(error);
                    double newAudible = 0, oldAudible = 0;
                    int audible = 0;
                    const float strongest = *std::max_element(learned.stereoDb.begin(), learned.stereoDb.end());
                    for (size_t b = 0; b < error.size(); ++b)
                        if (learned.stereoDb[b] > strongest - 40.0f && learned.sideEnergyDb[b] > -100.0f)
                        {
                            newAudible += newError[b] * newError[b]; oldAudible += error[b] * error[b]; ++audible;
                        }
                    std::printf("STEREO_SYNTH_VALID scenario=%d validBands=%d legacy=%.4f new=%.4f gainRough=%.4f/%.4f\n",
                        scenario, audible, std::sqrt(oldAudible / std::max(1, audible)), std::sqrt(newAudible / std::max(1, audible)),
                        render.gainRoughRms, render.gainRoughMax);
                    check(newAudible <= oldAudible + 0.0625 * audible,
                        "General Stereo scenarios improve reliable-band accuracy without boosting masked noise");
                }
            }
        }
        if (scenario > 1)
            std::printf("STEREO_SYNTH_COMPARE scenario=%d legacy=%.4f new=%.4f\n", scenario, fullLegacyError, fullNewError);
    }
    for (const double rate : { 44100.0, 48000.0, 96000.0 })
    {
        auto mp = std::make_unique<MatchProcessor>();
        mp->prepare(rate, 64, 2); MatchProcessorTestAccess::stopControlOnly(*mp);
        AudioAnalyzer::SpectralProfile learned;
        learned.isValid = true; learned.hasSideEnergy = true;
        learned.widthDb.fill(-20.0f); learned.sideEnergyDb.fill(-60.0f);
        ProfileManager::ReferenceProfile reference; reference.targetWidthDb.fill(-12.0f);
        juce::AudioBuffer<float> block(2, 64); block.clear();
        mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        for (int i = 0; i < 15; ++i) MatchProcessorTestAccess::stereoControlStep(*mp);
        reference.targetWidthDb.fill(-28.0f);
        mp->process(block, learned, reference, 0, 50, 0, masterMode, 0, false);
        bool pending = true;
        int ticks = 0;
        while (pending && ticks++ < 2200) pending = MatchProcessorTestAccess::stereoControlStep(*mp);
        check(!pending, "Stereo bounded solver converges after profile/amount change");
        for (int i = 0; i < 1000; ++i) mp->process(block, learned, reference, 0, 50, 0, masterMode, 0, false);
        check(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f) < -4.0f,
              "Stereo profile change cannot publish the previous boost solution");
        const auto before = MatchProcessorTestAccess::allStereoGains(*mp);
        bool asleep = true;
        for (int i = 0; i < 50; ++i) asleep = !MatchProcessorTestAccess::stereoControlStep(*mp) && asleep;
        check(asleep, "Converged Stereo controller has no pending work");
        mp->process(block, learned, reference, 0, 50, 0, masterMode, 0, false);
        check(before == MatchProcessorTestAccess::allStereoGains(*mp), "Converged Stereo targets do not drift");
        for (const float movingAmount : { 49.0f, 48.0f, 47.0f, 46.0f, 45.0f, 40.0f, 35.0f, 30.0f, 25.0f })
        {
            mp->process(block, learned, reference, 0, movingAmount, 0, masterMode, 0, false);
            MatchProcessorTestAccess::stereoControlStep(*mp);
            mp->process(block, learned, reference, 0, movingAmount, 0, masterMode, 0, false);
            const auto moving = MatchProcessorTestAccess::allStereoGains(*mp);
            check(std::abs(moving.back()) > 0.5f,
                "Continuous Stereo Amount updates retain a meaningful solution before convergence");
        }
        learned.hasSideEnergy = false; reference.targetWidthDb.fill(-5.0f);
        mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*mp)) {}
        for (int i = 0; i < 1000; ++i) mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        check(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f) <= 0.0001f,
              "Missing absolute Side-energy data cannot permit boost");
        learned.hasSideEnergy = true;
        learned.sideEnergyDb.fill(-60.0f); learned.widthDb.fill(-20.0f);
        reference.targetWidthDb.fill(18.0f);
        for (size_t b = 24; b < learned.widthDb.size(); ++b) learned.sideEnergyDb[b] = -140.0f;
        mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*mp)) {}
        for (int i = 0; i < 1500; ++i) mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        double maximumUnsafe = -100.0, maximumAll = -100.0, minimumAll = 100.0;
        for (int probe = 0; probe < 500; ++probe)
        {
            const float frequency = static_cast<float>(25.0 * std::pow((rate * 0.499) / 25.0, probe / 499.0));
            const float response = MatchProcessorTestAccess::stereoResponse(*mp, frequency);
            maximumAll = std::max(maximumAll, static_cast<double>(response));
            minimumAll = std::min(minimumAll, static_cast<double>(response));
            if (frequency >= std::sqrt(AudioAnalyzer::getBandCenterFrequency(23) * AudioAnalyzer::getBandCenterFrequency(24)))
                maximumUnsafe = std::max(maximumUnsafe, static_cast<double>(response));
        }
        check(maximumUnsafe < 0.0001 && maximumAll <= 12.0001 && minimumAll >= -18.0001,
            "Overlapping broad filters cannot boost unreliable top bands or exceed response caps");
        reference.targetWidthDb.fill(-60.0f); learned.sideEnergyDb.fill(-60.0f);
        mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*mp)) {}
        for (int i = 0; i < 1500; ++i) mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        check(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f) >= -18.0001f,
            "Extreme width requests remain bounded rather than chasing unattainable reference");
        reference.targetWidthDb.fill(-12.0f);
        learned.widthDb[5] = std::numeric_limits<float>::quiet_NaN();
        learned.sideEnergyDb[6] = std::numeric_limits<float>::quiet_NaN();
        mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        int invalidTicks = 0;
        while (MatchProcessorTestAccess::stereoControlStep(*mp) && invalidTicks++ < 2200) {}
        for (int i = 0; i < 1000; ++i) mp->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        check(invalidTicks < 2200 && !MatchProcessorTestAccess::stereoControlStep(*mp)
            && std::isfinite(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f)),
            "Non-finite band metadata is masked without continuously restarting Stereo solver");

        auto smooth = std::make_unique<MatchProcessor>();
        smooth->prepare(rate, 64, 2); MatchProcessorTestAccess::stopControlOnly(*smooth);
        learned.widthDb.fill(-20.0f); learned.sideEnergyDb.fill(-60.0f);
        reference.targetWidthDb.fill(-12.0f);
        smooth->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*smooth)) {}
        smooth->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        const auto target = MatchProcessorTestAccess::allStereoGains(*smooth);
        const auto actual = MatchProcessorTestAccess::smoothedStereoGains(*smooth);
        const float expectedAlpha = static_cast<float>(1.0 - std::exp(-64.0 / (rate * 0.020)));
        bool smoothShape = true;
        for (size_t i = 0; i + 1 < target.size(); ++i)
            smoothShape = smoothShape && std::abs(actual[i] - target[i] * expectedAlpha) < 0.0002f;
        check(smoothShape, "Stereo coefficient smoothing has the same 20 ms time constant at every sample rate");
        for (int i = 0; i < 1500; ++i) smooth->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        const auto stable = MatchProcessorTestAccess::allStereoGains(*smooth);
        bool deterministic = true;
        smooth->prepare(rate, 64, 2); MatchProcessorTestAccess::stopControlOnly(*smooth);
        smooth->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*smooth)) {}
        smooth->process(block, learned, reference, 0, 100, 0, masterMode, 0, false);
        const auto repeated = MatchProcessorTestAccess::allStereoGains(*smooth);
        for (size_t i = 0; i < stable.size(); ++i) deterministic = deterministic && std::abs(stable[i] - repeated[i]) < 0.0001f;
        check(deterministic, "Stereo solving is deterministic across prepare and sample-rate contexts");
    }
    AudioAnalyzer::SpectralProfile profile;
    profile.isValid = true; profile.hasSideEnergy = true;
    for (size_t b = 0; b < profile.sideEnergyDb.size(); ++b) profile.sideEnergyDb[b] = -40.0f - static_cast<float>(b);
    juce::XmlElement xml("LEARNED_PROFILE"); LearnedProfileState::write(xml, profile);
    const auto restored = LearnedProfileState::read(xml);
    check(restored.hasSideEnergy && restored.sideEnergyDb == profile.sideEnergyDb, "Absolute Side-energy state round-trips");
    xml.removeAttribute("sideEnergy10");
    check(!LearnedProfileState::read(xml).hasSideEnergy, "Incomplete Side-energy state disables boost permission");

    auto live = std::make_unique<MatchProcessor>();
    live->prepare(48000.0, 64, 2);
    profile.stereoDb.fill(0.0f); profile.widthDb.fill(-20.0f);
    profile.sideEnergyDb.fill(-60.0f);
    ProfileManager::ReferenceProfile reference; reference.targetWidthDb.fill(-12.0f);
    juce::AudioBuffer<float> silence(2, 64); silence.clear();
    live->process(silence, profile, reference, 0, 100, 0, masterMode, 0, false);
    const auto start = std::chrono::steady_clock::now();
    while (MatchProcessorTestAccess::stereoPublication(*live) == 0
        && std::chrono::steady_clock::now() - start < std::chrono::seconds(2))
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const double firstTargetMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(MatchProcessorTestAccess::stereoPublication(*live) > 0, "Live Stereo controller publishes incremental targets without audio wake locks");
    const auto settleDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    while (!MatchProcessorTestAccess::stereoSettled(*live) && std::chrono::steady_clock::now() < settleDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check(MatchProcessorTestAccess::stereoSettled(*live), "Live Stereo controller completes within its coordinate budget");
    const auto settled = MatchProcessorTestAccess::stereoPublication(*live);
    std::this_thread::sleep_for(std::chrono::milliseconds(240));
    check(settled == MatchProcessorTestAccess::stereoPublication(*live), "Live converged Stereo controller stops unchanged publications");
    std::printf("STEREO_LIVE firstTarget=%.2fms settledPublication=%llu\n", firstTargetMs, static_cast<unsigned long long>(settled));
}
} // namespace

bool loadMasterDiagnosisProfiles(const char* path, AudioAnalyzer::SpectralProfile& source,
                                ProfileManager::ReferenceProfile& target,
                                const juce::String& sourceName = "Light me up",
                                const juce::String& targetName = "pretend")
{
    const auto xml = juce::XmlDocument::parse(juce::File(juce::String::fromUTF8(path)));
    if (xml == nullptr || !xml->hasTagName("BALANCER_USER_PROFILES")) return false;
    bool haveSource = false, haveTarget = false;
    for (const auto* node : xml->getChildIterator())
    {
        const auto name = node->getStringAttribute("name");
        const bool isSource = name.equalsIgnoreCase(sourceName);
        const bool isTarget = name.equalsIgnoreCase(targetName);
        if (!node->hasTagName("PROFILE") || (!isSource && !isTarget)) continue;
        if ((isSource && haveSource) || (isTarget && haveTarget)) return false;
        for (size_t band = 0; band < source.stereoDb.size(); ++band)
        {
            const auto suffix = juce::String(static_cast<int>(band));
            if (!node->hasAttribute("stereo" + suffix) || !node->hasAttribute("width" + suffix)) return false;
            const float tonal = static_cast<float>(node->getDoubleAttribute("stereo" + suffix));
            const float width = static_cast<float>(node->getDoubleAttribute("width" + suffix));
            if (!std::isfinite(tonal) || !std::isfinite(width)) return false;
            if (isSource) { source.stereoDb[band] = tonal; source.widthDb[band] = width; }
            else { target.targetStereoDb[band] = tonal; target.targetWidthDb[band] = width; }
        }
        if (isSource) haveSource = true;
        else { haveTarget = true; target.name = name; target.isMaster = true; }
    }
    source.isValid = haveSource;
    return haveSource && haveTarget;
}

juce::AudioBuffer<float> masterProfileSignal(const AudioAnalyzer::SpectralProfile& source,
                                           double rate)
{
    constexpr int size = AudioAnalyzer::fftSize;
    std::array<int, numBands> counts{}, toneBins{};
    std::array<double, numBands> amplitude{}, sideRatio{};
    for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
    {
        int best = 0;
        double distance = std::numeric_limits<double>::max();
        for (int band = 0; band < numBands; ++band)
        {
            const double d = std::abs(std::log2(bin * rate / size / AudioAnalyzer::getBandCenterFrequency(band)));
            if (d < distance) { best = band; distance = d; }
        }
        ++counts[static_cast<size_t>(best)];
    }
    double sum = 0.0;
    for (size_t band = 0; band < amplitude.size(); ++band)
    {
        toneBins[band] = juce::roundToInt(AudioAnalyzer::getBandCenterFrequency(static_cast<int>(band)) * size / rate);
        sideRatio[band] = std::pow(10.0, source.widthDb[band] / 20.0);
        amplitude[band] = std::sqrt(static_cast<double>(counts[band])) * std::pow(10.0, source.stereoDb[band] / 20.0)
            / std::sqrt(1.0 + sideRatio[band] * sideRatio[band]);
        sum += amplitude[band] * (1.0 + sideRatio[band]);
    }
    for (auto& value : amplitude) value *= 0.6 / sum;
    juce::AudioBuffer<float> result(2, size * 5);
    for (int iteration = 0; iteration < 3; ++iteration)
    {
        for (int sample = 0; sample < size; ++sample)
        {
            double mid = 0.0, side = 0.0;
            for (size_t band = 0; band < amplitude.size(); ++band)
            {
                const double phase = juce::MathConstants<double>::twoPi * toneBins[band] * sample / size
                    + band * 1.618033988749895;
                mid += amplitude[band] * std::sin(phase);
                side += amplitude[band] * sideRatio[band] * std::cos(phase);
            }
            for (int repeat = 0; repeat < 5; ++repeat)
            {
                result.setSample(0, sample + repeat * size, static_cast<float>(mid + side));
                result.setSample(1, sample + repeat * size, static_cast<float>(mid - side));
            }
        }
        const auto measured = measureStereoSpectrum(result, rate);
        for (size_t band = 0; band < amplitude.size(); ++band)
            amplitude[band] *= std::pow(10.0, (source.stereoDb[band] - measured.tonal[band]) / 20.0);
    }
    return result;
}

void masterMatchRegression()
{
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(48000.0, 128, 2);
    MatchProcessorTestAccess::stopControlOnly(*mp);
    AudioAnalyzer::SpectralProfile source;
    source.isValid = true;
    source.widthDb.fill(-12.0f);
    ProfileManager::ReferenceProfile target;
    target.targetWidthDb = source.widthDb;
    for (size_t band = 0; band < source.stereoDb.size(); ++band)
        target.targetStereoDb[band] = band % 2 == 0 ? 20.0f : -4.0f;
    juce::AudioBuffer<float> block(2, 128);
    for (const float amount : { 0.0f, 50.0f, 75.0f, 100.0f, 0.0f })
    {
        for (int warm = 0; warm < 1000; ++warm)
        {
            block.clear();
            mp->process(block, source, target, amount, 0.0f, 0.0f, true, 0);
        }
        Bands applied{};
        MatchProcessorTestAccess::readAppliedGains(*mp, applied);
        bool correct = true;
        for (size_t band = 0; band < applied.size(); ++band)
        {
            const float expected = juce::jlimit(-6.75f, 6.75f,
                0.75f * MatchProcessorTestAccess::tolerance(target.targetStereoDb[band])) * amount * 0.01f;
            correct = correct && std::abs(applied[band] - expected) < 0.00001f;
        }
        check(correct, "Master preserves linear Amount, signed tolerance/caps and return to neutral after automation");
    }
    source.isValid = false;
    for (int warm = 0; warm < 1000; ++warm)
    {
        block.clear();
        mp->process(block, source, target, 100.0f, 0.0f, 0.0f, true, 0);
    }
    Bands applied{};
    MatchProcessorTestAccess::readAppliedGains(*mp, applied);
    check(std::all_of(applied.begin(), applied.end(), [](float gain) { return std::abs(gain) < 0.00001f; }),
          "Master without Learn does not fabricate source correction");
}

std::pair<double, double> masterError(const Bands& a, const Bands& b)
{
    double square = 0.0, maximum = 0.0;
    for (size_t band = 0; band < a.size(); ++band)
    {
        const double error = a[band] - b[band];
        square += error * error;
        maximum = std::max(maximum, std::abs(error));
    }
    return { std::sqrt(square / numBands), maximum };
}

Bands masterBinCurve(const StereoSpectrum& spectrum, double rate,
                     const MatchProcessor* processor = nullptr, bool learnFloor = false)
{
    std::array<double, numBands> mid{}, side{};
    std::array<int, numBands> counts{};
    for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
    {
        const double frequency = bin * rate / AudioAnalyzer::fftSize;
        int best = 0;
        double distance = std::numeric_limits<double>::max();
        for (int band = 0; band < numBands; ++band)
        {
            const double d = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
            if (d < distance) { best = band; distance = d; }
        }
        const double transfer = processor == nullptr ? 1.0
            : std::pow(10.0, MatchProcessorTestAccess::masterResponse(*processor, frequency) / 10.0);
        const auto b = static_cast<size_t>(best), k = static_cast<size_t>(bin);
        mid[b] += spectrum.midBins[k] * transfer;
        side[b] += spectrum.sideBins[k] * transfer;
        ++counts[b];
    }
    Bands curve{};
    double mean = 0.0;
    for (size_t band = 0; band < curve.size(); ++band)
    {
        double power = (mid[band] + side[band]) / std::max(1, counts[band]);
        if (learnFloor)
        {
            const double scale = std::pow(2.0 / AudioAnalyzer::fftSize, 2.0)
                / std::max(1, spectrum.frames) / std::max(1, counts[band]);
            power = std::max(1.0e-12, mid[band] * scale) + std::max(1.0e-12, side[band] * scale);
        }
        curve[band] = static_cast<float>(10.0 * std::log10(std::max(1.0e-30, power)));
        mean += curve[band];
    }
    for (auto& value : curve) value -= static_cast<float>(mean / numBands);
    return curve;
}

AudioAnalyzer::SpectralProfile masterLearnAudio(const juce::AudioBuffer<float>& input,
                                               double rate, int start, const char* label)
{
    auto analyzer = std::make_unique<AudioAnalyzer>();
    analyzer->prepare(rate, 512, 2);
    analyzer->startLearn();
    const int capture = static_cast<int>(rate * 5.0);
    juce::AudioBuffer<float> block(2, 512);
    for (int offset = 0; offset < capture && analyzer->isLearning(); offset += 512)
    {
        const int count = std::min(512, capture - offset);
        block.setSize(2, count, false, false, true);
        for (int channel = 0; channel < 2; ++channel)
            block.copyFrom(channel, 0, input, channel, start + offset, count);
        analyzer->process(block);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    juce::AudioBuffer<float> empty(2, 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (analyzer->isLearning() && std::chrono::steady_clock::now() < deadline)
    {
        analyzer->process(empty);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    analyzer->process(empty);
    const auto learned = analyzer->getLearnedProfile();
    const auto status = analyzer->getLearnResult();
    std::printf("MASTER_REAL_LEARN label=%s start=%.3f valid=%d status=%d\n",
        label, start / rate, learned.isValid, static_cast<int>(status));
    check(!analyzer->isLearning() && status != AudioAnalyzer::LearnResult::FailedOverrun,
          "paced original-audio Learn completes without artificial queue overflow");
    return learned;
}

struct MasterRealRender
{
    Bands gains{}, model{}, integrated{}, output{};
};

MasterRealRender renderMasterReal(const juce::AudioBuffer<float>& input, double rate,
    const StereoSpectrum& in, const AudioAnalyzer::SpectralProfile& learned,
    const ProfileManager::ReferenceProfile& reference, const Bands& originalReference,
    float amount, const char* label)
{
    constexpr int blockSize = 128;
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(rate, blockSize, 2);
    MatchProcessorTestAccess::stopControlOnly(*mp);
    GainProcessor gain;
    gain.prepare(rate, blockSize, 2);
    juce::AudioBuffer<float> block(2, blockSize);
    for (int warm = 0; warm < 1000; ++warm)
    {
        block.clear();
        mp->process(block, learned, reference, amount, 0.0f, 0.0f, true, 0);
    }
    MasterRealRender result;
    Bands raw{}, normalized{};
    MatchProcessorTestAccess::readAppliedGains(*mp, result.gains);
    MatchProcessorTestAccess::response(*mp, result.gains, raw, normalized);
    for (size_t band = 0; band < raw.size(); ++band) result.model[band] = in.tonal[band] + normalized[band];
    result.integrated = masterBinCurve(in, rate, mp.get());
    juce::AudioBuffer<float> output(2, input.getNumSamples());
    std::vector<double> timing;
    timing.reserve(static_cast<size_t>(input.getNumSamples() / blockSize + 1));
    for (int offset = 0; offset < input.getNumSamples(); offset += blockSize)
    {
        const int count = std::min(blockSize, input.getNumSamples() - offset);
        if (block.getNumSamples() != count) block.setSize(2, count, false, false, true);
        for (int channel = 0; channel < 2; ++channel) block.copyFrom(channel, 0, input, channel, offset, count);
        const auto start = std::chrono::steady_clock::now();
        gain.captureInput(block);
        mp->process(block, learned, reference, amount, 0.0f, 0.0f, true, 0);
        gain.process(block, 0.0f, false, false);
        timing.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        for (int channel = 0; channel < 2; ++channel) output.copyFrom(channel, offset, block, channel, 0, count);
    }
    const auto outputSpectrum = measureStereoSpectrum(output, rate, &input);
    result.output = outputSpectrum.tonal;
    check(outputSpectrum.frames == in.frames, "real IN/OUT spectra use identical dry-selected FFT windows");
    const auto error = masterError(result.output, reference.targetStereoDb);
    const auto original = masterError(result.output, originalReference);
    const auto modelError = masterError(result.model, reference.targetStereoDb);
    const auto centerFit = masterError(result.output, result.model);
    const auto integratedFit = masterError(result.output, result.integrated);
    Bands after{};
    MatchProcessorTestAccess::readAppliedGains(*mp, after);
    std::sort(timing.begin(), timing.end());
    std::printf("MASTER_REAL_RESULT label=%s amount=%.0f outRMS=%.6f outMax=%.6f originalRMS=%.6f originalMax=%.6f modelRMS=%.6f modelMax=%.6f centerFitRMS=%.6f centerFitMax=%.6f integratedFitRMS=%.6f integratedFitMax=%.6f gainMove=%.9f p99Us=%.3f maxUs=%.3f blocks=%zu frames=%d\n",
        label, amount, error.first, error.second, original.first, original.second,
        modelError.first, modelError.second, centerFit.first, centerFit.second,
        integratedFit.first, integratedFit.second, masterError(after, result.gains).second,
        timing[timing.size() * 99 / 100], timing.back(), timing.size(), outputSpectrum.frames);
    check(masterError(after, result.gains).second < 0.00001, "original-audio Master gains remain stable after settling");
    const int segment = std::min(static_cast<int>(rate * 20.0), input.getNumSamples());
    for (const double fraction : { 0.1, 0.5, 0.8 })
    {
        const int offset = static_cast<int>((input.getNumSamples() - segment) * fraction);
        juce::AudioBuffer<float> dry(2, segment), wet(2, segment);
        for (int channel = 0; channel < 2; ++channel)
        {
            dry.copyFrom(channel, 0, input, channel, offset, segment);
            wet.copyFrom(channel, 0, output, channel, offset, segment);
        }
        const auto drySpectrum = measureStereoSpectrum(dry, rate), wetSpectrum = measureStereoSpectrum(wet, rate, &dry);
        const auto dryError = masterError(drySpectrum.tonal, reference.targetStereoDb);
        const auto wetError = masterError(wetSpectrum.tonal, reference.targetStereoDb);
        std::printf("MASTER_REAL_SEGMENT label=%s amount=%.0f start=%.3f seconds=%.3f inRMS=%.6f inMax=%.6f outRMS=%.6f outMax=%.6f\n",
            label, amount, offset / rate, segment / rate, dryError.first, dryError.second, wetError.first, wetError.second);
    }
    if (amount == 0.0f) check(masterError(result.output, in.tonal).second < 0.0001, "real Master zero Amount matches dry spectral baseline");
    return result;
}

int masterOriginalAudioDiagnosis(const char* xmlPath, const char* sourcePath, const char* referencePath)
{
    AudioAnalyzer::SpectralProfile xmlSource;
    ProfileManager::ReferenceProfile target;
    if (!loadMasterDiagnosisProfiles(xmlPath, xmlSource, target) || sourcePath == nullptr || referencePath == nullptr)
    {
        check(false, "original Master diagnosis needs both audio paths and complete XML profiles");
        return 1;
    }
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    juce::Array<juce::File> files{
        juce::File(juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_SOURCE_AUDIO", {})),
        juce::File(juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_REFERENCE_AUDIO", {})) };
    std::unique_ptr<juce::AudioFormatReader> source(formats.createReaderFor(files[0])), reference(formats.createReaderFor(files[1]));
    if (source == nullptr || reference == nullptr || source->numChannels != 2 || reference->numChannels != 2
        || source->lengthInSamples > std::numeric_limits<int>::max() || reference->lengthInSamples > std::numeric_limits<int>::max()
        || source->lengthInSamples < static_cast<juce::int64>(source->sampleRate * 10.0))
    {
        check(false, "original source WAV and reference FLAC are readable stereo audio");
        return 1;
    }
    juce::AudioBuffer<float> input(2, static_cast<int>(source->lengthInSamples)), refAudio(2, static_cast<int>(reference->lengthInSamples));
    if (!source->read(&input, 0, input.getNumSamples(), 0, true, true)
        || !reference->read(&refAudio, 0, refAudio.getNumSamples(), 0, true, true))
    {
        check(false, "decode complete original audio locally");
        return 1;
    }
    const double rate = source->sampleRate;
    const auto profiles = ProfileAnalyzer::analyzeFiles(files);
    if (!profiles.isValid || profiles.tracks.size() != 2) { check(false, "profile original files with production ProfileAnalyzer"); return 1; }
    const auto in = measureStereoSpectrum(input, rate), ref = measureStereoSpectrum(refAudio, reference->sampleRate);
    const auto refXml = masterError(profiles.tracks[1].stereoDb, target.targetStereoDb);
    const auto sourceXml = masterError(profiles.tracks[0].stereoDb, xmlSource.stereoDb);
    std::printf("MASTER_REAL_INPUT rate=%.0f seconds=%.3f frames=%d refRate=%.0f refSeconds=%.3f refFrames=%d sourceXMLRMS=%.6f sourceXMLMax=%.6f refXMLRMS=%.6f refXMLMax=%.6f analyzerInputFit=%.6f analyzerRefFit=%.6f\n",
        rate, input.getNumSamples() / rate, in.frames, reference->sampleRate, refAudio.getNumSamples() / reference->sampleRate, ref.frames,
        sourceXml.first, sourceXml.second, refXml.first, refXml.second,
        masterError(in.tonal, profiles.tracks[0].stereoDb).second, masterError(ref.tonal, profiles.tracks[1].stereoDb).second);
    check(refXml.second < 0.05, "original Pretend agrees with saved REF profile");
    const auto firstLearn = masterLearnAudio(input, rate, 0, "first5");
    juce::AudioBuffer<float> first(2, static_cast<int>(rate * 5.0));
    for (int channel = 0; channel < 2; ++channel) first.copyFrom(channel, 0, input, channel, 0, first.getNumSamples());
    const auto firstSpectrum = measureStereoSpectrum(first, rate);
    const auto firstWithFloor = masterBinCurve(firstSpectrum, rate, nullptr, true);
    const auto fullWithFloor = masterBinCurve(in, rate, nullptr, true);
    int firstActive = -1;
    for (int start = 0; start + 1024 <= input.getNumSamples(); start += 512)
    {
        double energy = 0.0;
        for (int sample = start; sample < start + 1024; ++sample)
            for (int channel = 0; channel < 2; ++channel) energy += std::pow(input.getSample(channel, sample), 2.0);
        if (energy / 2048.0 >= 3.16e-7) { firstActive = start; break; }
    }
    std::printf("MASTER_REAL_SELECTION firstActive=%.3f firstFrames=%d firstToWholeRMS=%.6f firstToWholeMax=%.6f learnedToFirstRMS=%.6f learnedToFirstMax=%.6f learnedFloorFitRMS=%.6f learnedFloorFitMax=%.6f wholeFloorRMS=%.6f wholeFloorMax=%.6f\n",
        firstActive < 0 ? -1.0 : firstActive / rate, firstSpectrum.frames,
        masterError(firstSpectrum.tonal, in.tonal).first, masterError(firstSpectrum.tonal, in.tonal).second,
        masterError(firstLearn.stereoDb, firstSpectrum.tonal).first, masterError(firstLearn.stereoDb, firstSpectrum.tonal).second,
        masterError(firstLearn.stereoDb, firstWithFloor).first, masterError(firstLearn.stereoDb, firstWithFloor).second,
        masterError(fullWithFloor, in.tonal).first, masterError(fullWithFloor, in.tonal).second);
    std::array<MasterRealRender, 4> rendered{};
    for (int run = 0; run < 4; ++run)
        rendered[static_cast<size_t>(run)] = renderMasterReal(input, rate, in, firstLearn, target, ref.tonal,
            run == 0 ? 0.0f : 25.0f * (run + 1), "first5");
    AudioAnalyzer::SpectralProfile whole;
    whole.isValid = true; whole.stereoDb = in.tonal; whole.widthDb = in.width;
    const auto wholeRender = renderMasterReal(input, rate, in, whole, target, ref.tonal, 100.0f, "wholeProfile");
    for (const double fraction : { 0.1, 0.5, 0.8 })
    {
        const int offset = static_cast<int>((input.getNumSamples() - first.getNumSamples()) * fraction);
        const auto learned = masterLearnAudio(input, rate, offset, "representative5");
        const auto distance = masterError(learned.stereoDb, in.tonal);
        std::printf("MASTER_REAL_REPRESENTATIVE start=%.3f learnedToWholeRMS=%.6f learnedToWholeMax=%.6f\n", offset / rate, distance.first, distance.second);
        renderMasterReal(input, rate, in, learned, target, ref.tonal, 100.0f, "representative5");
    }
    for (size_t band = 0; band < in.tonal.size(); ++band)
    {
        std::printf("MASTER_REAL_BAND hz=%.3f inError=%+.5f refXMLdiff=%+.5f firstVsWhole=%+.5f learnedVsFirst=%+.5f gain100=%+.5f model100Error=%+.5f whole100Error=%+.5f",
            AudioAnalyzer::getBandCenterFrequency(static_cast<int>(band)), in.tonal[band] - target.targetStereoDb[band],
            ref.tonal[band] - target.targetStereoDb[band], firstSpectrum.tonal[band] - in.tonal[band],
            firstLearn.stereoDb[band] - firstSpectrum.tonal[band], rendered[3].gains[band],
            rendered[3].model[band] - target.targetStereoDb[band], wholeRender.output[band] - target.targetStereoDb[band]);
        for (int run = 0; run < 4; ++run)
            std::printf(" out%dError=%+.5f", run, rendered[static_cast<size_t>(run)].output[band] - target.targetStereoDb[band]);
        std::printf("\n");
    }
    masterMatchRegression();
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}

double masterWeightedError(const Bands& actual, const Bands& target, const Bands& source,
                           const Bands& reference, int* eligible = nullptr)
{
    const float maxSource = *std::max_element(source.begin(), source.end());
    const float maxReference = *std::max_element(reference.begin(), reference.end());
    double weighted = 0.0, sum = 0.0;
    int count = 0;
    for (size_t band = 0; band < source.size(); ++band)
    {
        const double relative = std::min(source[band] - maxSource, reference[band] - maxReference);
        if (relative < -40.0) continue;
        const double weight = std::pow(10.0, relative / 20.0);
        weighted += weight * std::pow(actual[band] - target[band], 2.0);
        sum += weight;
        ++count;
    }
    if (eligible != nullptr) *eligible = count;
    return sum > 0.0 ? std::sqrt(weighted / sum) : std::numeric_limits<double>::quiet_NaN();
}

Bands masterExperimentalJoint(MatchProcessor& mp, const Bands& learned, const Bands& reference,
                              const Bands& initial)
{
    Bands gains = initial, desired{};
    float mean = 0.0f;
    for (size_t band = 0; band < gains.size(); ++band)
    {
        desired[band] = 0.75f * MatchProcessorTestAccess::tolerance(reference[band] - learned[band]);
        mean += desired[band];
    }
    for (auto& value : desired) value -= mean / numBands;
    const auto objective = [&](const Bands& candidate)
    {
        Bands raw{}, normalized{};
        MatchProcessorTestAccess::response(mp, candidate, raw, normalized);
        double cost = 0.0;
        for (size_t band = 0; band < candidate.size(); ++band)
        {
            cost += std::pow(normalized[band] - desired[band], 2.0);
            if (band > 0) cost += 0.1 * std::pow(candidate[band] - candidate[band - 1], 2.0);
        }
        return cost;
    };
    double best = objective(gains);
    float step = 1.0f;
    for (int sweep = 0; sweep < 256 && step >= 0.03125f; ++sweep)
    {
        bool improved = false;
        for (size_t band = 0; band < gains.size(); ++band)
        {
            const float previous = gains[band];
            float selected = previous;
            for (float direction : { -1.0f, 1.0f })
            {
                gains[band] = juce::jlimit(-6.75f, 6.75f, previous + direction * step);
                const double cost = objective(gains);
                if (cost + 1.0e-8 < best) { best = cost; selected = gains[band]; improved = true; }
            }
            gains[band] = selected;
        }
        if (!improved) step *= 0.5f;
    }
    return gains;
}

int masterSamplingDiagnosis(const char* xmlPath)
{
    const auto sourceName = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_SOURCE_PROFILE", {});
    const auto targetName = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_TARGET_PROFILE", {});
    AudioAnalyzer::SpectralProfile xmlSource;
    ProfileManager::ReferenceProfile target;
    if (sourceName.isEmpty() || targetName.isEmpty()
        || !loadMasterDiagnosisProfiles(xmlPath, xmlSource, target, sourceName, targetName))
    {
        check(false, "sampling experiment requires valid distinct XML source and target names");
        return 1;
    }
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    juce::Array<juce::File> files{
        juce::File(juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_SOURCE_AUDIO", {})),
        juce::File(juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_REFERENCE_AUDIO", {})) };
    std::unique_ptr<juce::AudioFormatReader> source(formats.createReaderFor(files[0])), reference(formats.createReaderFor(files[1]));
    if (source == nullptr || reference == nullptr || source->numChannels != 2 || reference->numChannels != 2
        || source->lengthInSamples > std::numeric_limits<int>::max() || reference->lengthInSamples > std::numeric_limits<int>::max()
        || source->lengthInSamples < static_cast<juce::int64>(source->sampleRate * 30.0))
    {
        check(false, "sampling experiment needs complete stereo source and reference audio");
        return 1;
    }
    juce::AudioBuffer<float> input(2, static_cast<int>(source->lengthInSamples)), refAudio(2, static_cast<int>(reference->lengthInSamples));
    if (!source->read(&input, 0, input.getNumSamples(), 0, true, true)
        || !reference->read(&refAudio, 0, refAudio.getNumSamples(), 0, true, true))
    {
        check(false, "sampling experiment reads original audio");
        return 1;
    }
    const auto profile = ProfileAnalyzer::analyzeFiles(files);
    if (!profile.isValid || profile.tracks.size() != 2) { check(false, "production analyzer reads the source and reference"); return 1; }
    const double rate = source->sampleRate;
    const auto in = measureStereoSpectrum(input, rate);
    const auto ref = measureStereoSpectrum(refAudio, reference->sampleRate);
    const auto sourceXml = masterError(profile.tracks[0].stereoDb, xmlSource.stereoDb);
    const auto targetXml = masterError(profile.tracks[1].stereoDb, target.targetStereoDb);
    check(sourceXml.second < 0.05 && targetXml.second < 0.05, "both original files match their saved XML profiles");
    int eligible = 0;
    const double baselineWeighted = masterWeightedError(in.tonal, target.targetStereoDb, in.tonal, ref.tonal, &eligible);
    std::printf("MASTER_SAMPLING_INPUT source=%s target=%s rate=%.0f seconds=%.3f reftime=%.3f sourceXML=%.6f refXML=%.6f frames=%d weightsEligible=%d baselineWeighted=%.6f\n",
        sourceName.toRawUTF8(), targetName.toRawUTF8(), rate, input.getNumSamples() / rate,
        refAudio.getNumSamples() / reference->sampleRate, sourceXml.second, targetXml.second, in.frames, eligible, baselineWeighted);
    const auto first = masterLearnAudio(input, rate, 0, "first");
    check(first.isValid, "first five-second Learn succeeds");
    renderMasterReal(input, rate, in, first, target, ref.tonal, 0.0f, "baseline");
    juce::AudioBuffer<float> firstWindow(2, static_cast<int>(rate * 5.0));
    for (int channel = 0; channel < 2; ++channel)
        firstWindow.copyFrom(channel, 0, input, channel, 0, firstWindow.getNumSamples());
    const auto firstSpectrum = measureStereoSpectrum(firstWindow, rate);
    const auto firstOffline = masterBinCurve(firstSpectrum, rate, nullptr, true);
    check(masterError(first.stereoDb, firstOffline).second < 0.0001,
          "first-window offline FFT agrees with actual Learn and floor semantics");
    int firstActive = -1;
    for (int start = 0; start + 1024 <= firstWindow.getNumSamples(); start += 512)
    {
        double energy = 0.0;
        for (int sample = start; sample < start + 1024; ++sample)
            for (int channel = 0; channel < 2; ++channel) energy += std::pow(firstWindow.getSample(channel, sample), 2.0);
        if (energy / 2048.0 >= 3.16e-7) { firstActive = start; break; }
    }
    std::printf("MASTER_SAMPLING_FIRST firstActive=%.6f frames=%d learnFitMax=%.8f\n",
        firstActive < 0 ? -1.0 : firstActive / rate, firstSpectrum.frames, masterError(first.stereoDb, firstOffline).second);
    StereoSpectrum combined;
    combined.midBins.resize(AudioAnalyzer::numBins);
    combined.sideBins.resize(AudioAnalyzer::numBins);
    const int windowSamples = static_cast<int>(rate * 5.0);
    for (const double fraction : { 0.05, 0.25, 0.50, 0.75, 0.95 })
    {
        const int offset = static_cast<int>((input.getNumSamples() - windowSamples) * fraction);
        juce::AudioBuffer<float> window(2, windowSamples);
        for (int channel = 0; channel < 2; ++channel) window.copyFrom(channel, 0, input, channel, offset, windowSamples);
        const auto spectrum = measureStereoSpectrum(window, rate);
        std::printf("MASTER_SAMPLING_WINDOW start=%.3f frames=%d\n", offset / rate, spectrum.frames);
        if (spectrum.frames == 0) { check(false, "each distributed window contains usable signal"); return 1; }
        for (size_t bin = 0; bin < combined.midBins.size(); ++bin)
        {
            combined.midBins[bin] += spectrum.midBins[bin];
            combined.sideBins[bin] += spectrum.sideBins[bin];
        }
        combined.frames += spectrum.frames;
    }
    AudioAnalyzer::SpectralProfile distributed, whole;
    distributed.isValid = true;
    distributed.stereoDb = masterBinCurve(combined, rate, nullptr, true);
    whole.isValid = true;
    whole.stereoDb = masterBinCurve(in, rate, nullptr, true);
    check(masterError(whole.stereoDb, in.tonal).second < 0.001, "whole-track floor semantics agree with production profile");
    const std::array<AudioAnalyzer::SpectralProfile, 3> samples{ first, distributed, whole };
    const std::array<const char*, 3> labels{ "first5", "distributed25", "whole" };
    std::array<std::array<MasterRealRender, 3>, 3> results{};
    for (size_t selection = 0; selection < samples.size(); ++selection)
    {
        const auto profileDistance = masterError(samples[selection].stereoDb, whole.stereoDb);
        const double weighted = masterWeightedError(samples[selection].stereoDb, whole.stereoDb, in.tonal, ref.tonal);
        std::printf("MASTER_SAMPLING_PROFILE label=%s frames=%d profileRMS=%.6f profileMax=%.6f weighted=%.6f\n",
            labels[selection], selection == 1 ? combined.frames : selection == 2 ? in.frames : firstSpectrum.frames,
            profileDistance.first, profileDistance.second, weighted);
        for (int run = 0; run < 3; ++run)
        {
            const float amount = 50.0f + 25.0f * run;
            auto& out = results[selection][static_cast<size_t>(run)];
            out = renderMasterReal(input, rate, in, samples[selection], target, ref.tonal, amount, labels[selection]);
            std::printf("MASTER_SAMPLING_WEIGHT label=%s amount=%.0f weighted=%.6f\n",
                labels[selection], amount, masterWeightedError(out.output, target.targetStereoDb, in.tonal, ref.tonal));
        }
    }
    for (size_t band = 0; band < in.tonal.size(); ++band)
    {
        std::printf("MASTER_SAMPLING_BAND hz=%.3f inError=%+.5f firstProfile=%+.5f distributedProfile=%+.5f",
            AudioAnalyzer::getBandCenterFrequency(static_cast<int>(band)), in.tonal[band] - target.targetStereoDb[band],
            first.stereoDb[band] - whole.stereoDb[band], distributed.stereoDb[band] - whole.stereoDb[band]);
        for (size_t selection = 0; selection < samples.size(); ++selection)
            for (int run = 0; run < 3; ++run)
                std::printf(" out%zu%d=%+.5f", selection, run,
                    results[selection][static_cast<size_t>(run)].output[band] - target.targetStereoDb[band]);
        std::printf("\n");
    }
    auto mp = std::make_unique<MatchProcessor>();
    mp->prepare(rate, 128, 2);
    MatchProcessorTestAccess::stopControlOnly(*mp);
    const Bands direct = results[1][2].gains;
    Bands uncapped{};
    int capHits = 0;
    for (size_t band = 0; band < direct.size(); ++band)
    {
        uncapped[band] = 0.75f * MatchProcessorTestAccess::tolerance(target.targetStereoDb[band] - distributed.stereoDb[band]);
        if (std::abs(uncapped[band]) > 6.75f) ++capHits;
    }
    const auto joint = masterExperimentalJoint(*mp, distributed.stereoDb, target.targetStereoDb, direct);
    for (int variant = 0; variant < 3; ++variant)
    {
        const auto& gains = variant == 0 ? direct : variant == 1 ? uncapped : joint;
        const auto audio = MatchProcessorTestAccess::renderMasterPeaks(*mp, input, gains);
        const auto measured = measureStereoSpectrum(audio, rate, &input);
        const auto error = masterError(measured.tonal, target.targetStereoDb);
        const double weighted = masterWeightedError(measured.tonal, target.targetStereoDb, in.tonal, ref.tonal);
        double roughness = 0.0;
        float maxGain = 0.0f;
        for (size_t band = 0; band < gains.size(); ++band)
        {
            maxGain = std::max(maxGain, std::abs(gains[band]));
            if (band > 0) roughness += std::pow(gains[band] - gains[band - 1], 2.0);
        }
        const auto verified = masterError(measured.tonal, results[1][2].output);
        if (variant == 0) check(verified.second < 0.002, "fixed production biquads reproduce actual settled Master output");
        std::printf("MASTER_SAMPLING_SOLVER variant=%s capHits=%d RMS=%.6f max=%.6f weighted=%.6f maxGain=%.6f rough=%.6f directFitMax=%.6f\n",
            variant == 0 ? "direct-cap" : variant == 1 ? "uncapped-unsafe" : "joint-cap-experimental",
            capHits, error.first, error.second, weighted, maxGain, std::sqrt(roughness / 31.0), verified.second);
    }
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}

int masterStereoOriginalDiagnosis()
{
    const auto xmlPath = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_PROFILE_XML", {});
    const auto sourcePath = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_SOURCE_AUDIO", {});
    const auto referencePath = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_REFERENCE_AUDIO", {});
    const auto sourceName = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_SOURCE_PROFILE", {});
    const auto targetName = juce::SystemStats::getEnvironmentVariable("BALANCER_MASTER_TARGET_PROFILE", {});
    AudioAnalyzer::SpectralProfile xmlSource;
    ProfileManager::ReferenceProfile target;
    const auto xmlUtf8 = xmlPath.toRawUTF8();
    if (!loadMasterDiagnosisProfiles(xmlUtf8, xmlSource, target, sourceName, targetName))
    {
        check(false, "Master stereo profile names exist in the supplied XML");
        return 1;
    }
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    juce::Array<juce::File> files{ juce::File(sourcePath), juce::File(referencePath) };
    std::unique_ptr<juce::AudioFormatReader> source(formats.createReaderFor(files[0]));
    std::unique_ptr<juce::AudioFormatReader> reference(formats.createReaderFor(files[1]));
    if (source == nullptr || reference == nullptr || source->numChannels != 2 || reference->numChannels != 2
        || source->lengthInSamples > std::numeric_limits<int>::max()
        || reference->lengthInSamples > std::numeric_limits<int>::max())
    {
        check(false, "Master stereo originals are readable stereo audio");
        return 1;
    }
    juce::AudioBuffer<float> input(2, static_cast<int>(source->lengthInSamples));
    juce::AudioBuffer<float> refAudio(2, static_cast<int>(reference->lengthInSamples));
    if (!source->read(&input, 0, input.getNumSamples(), 0, true, true)
        || !reference->read(&refAudio, 0, refAudio.getNumSamples(), 0, true, true))
    {
        check(false, "Master stereo originals decode successfully");
        return 1;
    }
    const double rate = source->sampleRate;
    const auto filesProfile = ProfileAnalyzer::analyzeFiles(files);
    if (!filesProfile.isValid || filesProfile.tracks.size() != 2)
    {
        check(false, "Master stereo original profiles are valid");
        return 1;
    }
    const auto in = measureStereoSpectrum(input, rate);
    const auto ref = measureStereoSpectrum(refAudio, reference->sampleRate);
    const auto sourceXmlError = masterError(filesProfile.tracks[0].widthDb, xmlSource.widthDb);
    const auto targetXmlError = masterError(filesProfile.tracks[1].widthDb, target.targetWidthDb);
    std::printf("MASTER_STEREO_INPUT sourceRate=%.0f sourceSeconds=%.3f refRate=%.0f refSeconds=%.3f sourceXMLRMS=%.6f sourceXMLMax=%.6f refXMLRMS=%.6f refXMLMax=%.6f rawRefXMLRMS=%.6f\n",
        rate, input.getNumSamples() / rate, reference->sampleRate, refAudio.getNumSamples() / reference->sampleRate,
        sourceXmlError.first, sourceXmlError.second, targetXmlError.first, targetXmlError.second,
        masterError(ref.width, target.targetWidthDb).first);
    check(sourceXmlError.second < 0.05 && targetXmlError.second < 0.05,
          "both original files match their saved Master width profiles");

    constexpr int blockSize = 512;
    auto trackLearn = std::make_unique<AudioAnalyzer>();
    auto masterLearn = std::make_unique<BalancerEngine>();
    trackLearn->prepare(rate, blockSize, 2);
    masterLearn->prepare(rate, blockSize, 2);
    trackLearn->startLearn(true, true);
    masterLearn->startFullLearn(false);
    BalancerProcessParams masterParams;
    masterParams.isMasterMode = true;
    masterParams.autoGain = false;
    masterParams.matchAmount = 0.0f;
    masterParams.stereoMatch = 0.0f;
    juce::AudioBuffer<float> block(2, blockSize), empty(2, 0);
    for (int offset = 0; offset < input.getNumSamples(); offset += blockSize)
    {
        const int count = std::min(blockSize, input.getNumSamples() - offset);
        block.setSize(2, count, false, false, true);
        for (int channel = 0; channel < 2; ++channel)
            block.copyFrom(channel, 0, input, channel, offset, count);
        trackLearn->process(block, true);
        masterLearn->process(block, masterParams);
        if (trackLearn->getLearnResult() == AudioAnalyzer::LearnResult::FailedOverrun
            || masterLearn->getLearnResult() == AudioAnalyzer::LearnResult::FailedOverrun)
        {
            check(false, "simultaneous Full Learn jobs do not overrun");
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    trackLearn->finishLearn();
    masterLearn->finishLearn();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while ((trackLearn->isLearning() || masterLearn->isLearning())
           && std::chrono::steady_clock::now() < deadline)
    {
        trackLearn->process(empty, false);
        masterLearn->process(empty, masterParams);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto learned = trackLearn->getLearnedProfile();
    const auto masterOnly = masterLearn->getAnalyzer().getLearnedProfile();
    check(learned.isValid && learned.stereoProfileValid && masterOnly.isValid
          && masterOnly.hasSideEnergy && masterOnly.hasSeparateStereoProfile && !masterOnly.stereoProfileValid
          && masterOnly.widthDb == learned.stereoWidthDb
          && masterOnly.stereoDb == learned.stereoSourceDb,
          "fresh Master Full Learn supplies its own stereo source while leaving Track stereo untouched");
    if (!learned.isValid || !learned.stereoProfileValid || !masterOnly.isValid || !masterOnly.hasSideEnergy) return 1;
    const auto weights = MatchProcessorTestAccess::stereoWeights(masterOnly);
    const auto weighted = [&](const Bands& curve)
    {
        double sum = 0.0, total = 0.0;
        for (size_t band = 0; band < curve.size(); ++band)
        {
            const double error = curve[band] - target.targetWidthDb[band];
            sum += weights[band] * error * error;
            total += weights[band];
        }
        return total > 0.0 ? std::sqrt(sum / total) : std::numeric_limits<double>::quiet_NaN();
    };
    std::printf("MASTER_STEREO_LEARN widthVsProfileRMS=%.6f widthVsProfileMax=%.6f statusTrack=%d statusMaster=%d\n",
        masterError(learned.stereoWidthDb, filesProfile.tracks[0].widthDb).first,
        masterError(learned.stereoWidthDb, filesProfile.tracks[0].widthDb).second,
        static_cast<int>(trackLearn->getLearnResult()), static_cast<int>(masterLearn->getLearnResult()));
    std::array<StereoSpectrum, 4> results;
    std::array<StereoRender, 4> rendered;
    for (int run = 0; run < 4; ++run)
    {
        const float amount = run == 0 ? 0.0f : 25.0f * (run + 1);
        rendered[static_cast<size_t>(run)] =
            renderStereoDiagnosis(input, rate, masterOnly, target, 0.0f, amount, in, 128, false, 2, true);
        const auto& render = rendered[static_cast<size_t>(run)];
        auto& out = results[static_cast<size_t>(run)];
        out = measureStereoSpectrum(render.output, rate, &input);
        const auto xmlError = masterError(out.width, target.targetWidthDb);
        const auto rawError = masterError(out.width, ref.width);
        const auto modelError = masterError(out.width, render.integratedModel);
        double monoMax = 0.0, correctionRoughSq = 0.0, correctionRoughMax = 0.0;
        float minCorrelation = 1.0f;
        for (int sample = 0; sample < input.getNumSamples(); ++sample)
            monoMax = std::max(monoMax, std::abs(0.5 * (render.output.getSample(0, sample) + render.output.getSample(1, sample)
                - input.getSample(0, sample) - input.getSample(1, sample))));
        for (size_t band = 0; band < out.width.size(); ++band)
        {
            minCorrelation = std::min(minCorrelation, out.correlation[band]);
            if (band != 0)
            {
                const double change = render.model[band] - render.model[band - 1];
                correctionRoughSq += change * change;
                correctionRoughMax = std::max(correctionRoughMax, std::abs(change));
            }
        }
        std::printf("MASTER_STEREO_RESULT amount=%.0f xmlRMS=%.6f xmlMax=%.6f refRMS=%.6f refMax=%.6f weighted=%.6f modelRMS=%.6f modelMax=%.6f roughRMS=%.6f roughMax=%.6f gainRough=%.6f/%.6f minRho=%.6f monoMax=%.9f drift=%.9f p99Us=%.3f maxUs=%.3f misses=%d controlP99=%.3f controlMax=%.3f\n",
            amount, xmlError.first, xmlError.second, rawError.first, rawError.second, weighted(out.width),
            modelError.first, modelError.second, std::sqrt(correctionRoughSq / 31.0), correctionRoughMax,
            render.gainRoughRms, render.gainRoughMax, minCorrelation, monoMax, render.postGainMove,
            render.p99Us, render.maxUs, render.deadlineMisses, render.controlP99Us, render.controlMaxUs);
        check(monoMax < 0.000001 && render.postGainMove < 0.00001,
              "Master stereo preserves the mono sum and stabilizes");
    }
    {
        constexpr int automationBlock = 128;
        const int sliceSamples = static_cast<int>(rate * 3.0);
        const int startSample = std::min(static_cast<int>(rate * 30.0), input.getNumSamples() - sliceSamples);
        juce::AudioBuffer<float> dry(2, sliceSamples), wet(2, sliceSamples);
        for (int ch = 0; ch < 2; ++ch) dry.copyFrom(ch, 0, input, ch, startSample, sliceSamples);
        auto mp = std::make_unique<MatchProcessor>();
        mp->prepare(rate, automationBlock, 2);
        MatchProcessorTestAccess::stopControlOnly(*mp);
        const int measuredStart = static_cast<int>(rate);
        juce::AudioBuffer<float> dryWindow(2, sliceSamples - measuredStart);
        for (int ch = 0; ch < 2; ++ch)
            dryWindow.copyFrom(ch, 0, dry, ch, measuredStart, dryWindow.getNumSamples());
        const auto drySpectrum = measureStereoSpectrum(dryWindow, rate);
        std::array<Bands, 5> observed{};
        int index = 0;
        for (const float amount : { 0.0f, 50.0f, 75.0f, 100.0f, 50.0f })
        {
            double monoMax = 0.0;
            for (int offset = 0; offset < sliceSamples; offset += automationBlock)
            {
                const int count = std::min(automationBlock, sliceSamples - offset);
                juce::AudioBuffer<float> audio(2, count);
                for (int ch = 0; ch < 2; ++ch) audio.copyFrom(ch, 0, dry, ch, offset, count);
                mp->process(audio, masterOnly, target, 0.0f, amount, 0.0f, true, 0, false);
                MatchProcessorTestAccess::stereoControlStep(*mp);
                for (int sample = 0; sample < count; ++sample)
                    monoMax = std::max(monoMax, std::abs(0.5 * (audio.getSample(0, sample) + audio.getSample(1, sample)
                        - dry.getSample(0, offset + sample) - dry.getSample(1, offset + sample))));
                for (int ch = 0; ch < 2; ++ch) wet.copyFrom(ch, offset, audio, ch, 0, count);
            }
            juce::AudioBuffer<float> window(2, dryWindow.getNumSamples());
            for (int ch = 0; ch < 2; ++ch)
                window.copyFrom(ch, 0, wet, ch, measuredStart, window.getNumSamples());
            const auto measured = measureStereoSpectrum(window, rate, &dryWindow);
            observed[static_cast<size_t>(index)] = measured.width;
            const auto change = masterError(measured.width, drySpectrum.width);
            std::printf("MASTER_STEREO_AUTOMATION step=%d amount=%.0f changeRMS=%.6f changeMax=%.6f monoMax=%.9f\n",
                index, amount, change.first, change.second, monoMax);
            check(monoMax < 0.000001, "Master stereo automation preserves the mono sum");
            if (index == 0) check(change.second < 0.0001, "Master automation starts at a neutral zero amount");
            if (index > 0) check(masterError(observed[static_cast<size_t>(index)],
                                             observed[static_cast<size_t>(index - 1)]).second > 0.05,
                                 "Master stereo automation changes the actual output");
            ++index;
        }
        std::printf("MASTER_STEREO_AUTOMATION_RETURN rms=%.6f max=%.6f\n",
            masterError(observed[1], observed[4]).first, masterError(observed[1], observed[4]).second);
    }
    for (int band = 0; band < numBands; ++band)
    {
        const auto b = static_cast<size_t>(band);
        std::printf("MASTER_STEREO_BAND hz=%.3f in=%.6f learned=%.6f xmlRef=%.6f refAudio=%.6f out0=%.6f out50=%.6f out75=%.6f out100=%.6f err100=%+.6f model100=%+.6f weight=%.6f rhoIn=%.6f rhoRef=%.6f rhoOut=%.6f monoIn=%.6f monoOut=%.6f\n",
            AudioAnalyzer::getBandCenterFrequency(band), in.width[b], learned.stereoWidthDb[b], target.targetWidthDb[b], ref.width[b],
            results[0].width[b], results[1].width[b], results[2].width[b], results[3].width[b],
            results[3].width[b] - target.targetWidthDb[b], rendered[3].model[b], weights[b],
            in.correlation[b], ref.correlation[b], results[3].correlation[b], in.monoDb[b], results[3].monoDb[b]);
    }
    return failures == 0 ? 0 : 1;
}

int fullLearnOriginalStudy()
{
    const auto path = juce::SystemStats::getEnvironmentVariable("BALANCER_STUDY_AUDIO", {});
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(juce::File(path)));
    if (reader == nullptr || reader->numChannels != 2 || reader->lengthInSamples > std::numeric_limits<int>::max())
    {
        check(false, "Full Learn original requires readable stereo audio");
        return 1;
    }
    const double rate = reader->sampleRate;
    juce::AudioBuffer<float> input(2, static_cast<int>(reader->lengthInSamples));
    if (!reader->read(&input, 0, input.getNumSamples(), 0, true, true))
    {
        check(false, "read Full Learn original");
        return 1;
    }
    const auto reference = masterBinCurve(measureStereoSpectrum(input, rate), rate, nullptr, true);
    auto analyzer = std::make_unique<AudioAnalyzer>();
    constexpr int blockSize = 512;
    analyzer->prepare(rate, blockSize, 2);
    analyzer->startLearn(true, false);
    juce::AudioBuffer<float> block(2, blockSize);
    for (int offset = 0; offset < input.getNumSamples(); offset += blockSize)
    {
        const int count = std::min(blockSize, input.getNumSamples() - offset);
        block.setSize(2, count, false, false, true);
        for (int channel = 0; channel < 2; ++channel)
            block.copyFrom(channel, 0, input, channel, offset, count);
        analyzer->process(block, true);
        if (analyzer->getLearnResult() == AudioAnalyzer::LearnResult::FailedOverrun)
        {
            check(false, "Full Learn original playback did not overrun its queue");
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    analyzer->finishLearn();
    juce::AudioBuffer<float> empty(2, 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (analyzer->isLearning() && std::chrono::steady_clock::now() < deadline)
    {
        analyzer->process(empty, false);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto learned = analyzer->getLearnedProfile();
    const auto error = masterError(learned.stereoDb, reference);
    std::printf("FULL_ORIGINAL rate=%.0f sourceSeconds=%.3f activeApprox=%.3f valid=%d status=%d rms=%.9f max=%.9f\n",
        rate, input.getNumSamples() / rate, analyzer->getActiveLearnSeconds(), learned.isValid,
        static_cast<int>(analyzer->getLearnResult()), error.first, error.second);
    check(learned.isValid && analyzer->getLearnResult() == AudioAnalyzer::LearnResult::Succeeded
          && learned.hasSeparateStereoProfile && !learned.stereoProfileValid
          && error.second < 0.001, "Master Full Learn matches whole-track FFT without inventing a stereo profile");
    return failures == 0 ? 0 : 1;
}

int masterWindowStudy()
{
    const auto path = juce::SystemStats::getEnvironmentVariable("BALANCER_STUDY_AUDIO", {});
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(juce::File(path)));
    if (reader == nullptr || reader->numChannels != 2 || reader->lengthInSamples > std::numeric_limits<int>::max()
        || reader->lengthInSamples < static_cast<juce::int64>(reader->sampleRate * 110.0))
    {
        check(false, "window study requires a readable stereo original of at least 110 seconds");
        return 1;
    }
    const double rate = reader->sampleRate;
    juce::AudioBuffer<float> input(2, static_cast<int>(reader->lengthInSamples));
    if (!reader->read(&input, 0, input.getNumSamples(), 0, true, true))
    {
        check(false, "read window-study source");
        return 1;
    }
    const auto wholeSpectrum = measureStereoSpectrum(input, rate);
    const Bands whole = masterBinCurve(wholeSpectrum, rate, nullptr, true);
    struct Candidate { StereoSpectrum spectrum; Bands curve{}; double energy = 0.0; };
    std::vector<Candidate> pool;
    constexpr int poolCount = 20;
    const int windowSamples = static_cast<int>(rate * 5.0);
    for (int index = 0; index < poolCount; ++index)
    {
        const int offset = static_cast<int>((input.getNumSamples() - windowSamples) * (index + 0.5) / poolCount);
        juce::AudioBuffer<float> window(2, windowSamples);
        double energy = 0.0;
        for (int channel = 0; channel < 2; ++channel)
        {
            window.copyFrom(channel, 0, input, channel, offset, windowSamples);
            for (int sample = 0; sample < windowSamples; ++sample)
                energy += static_cast<double>(window.getSample(channel, sample)) * window.getSample(channel, sample);
        }
        Candidate candidate;
        candidate.energy = energy / (2.0 * windowSamples);
        candidate.spectrum = measureStereoSpectrum(window, rate);
        if (candidate.spectrum.frames == 0) { check(false, "candidate window lacks usable signal"); return 1; }
        candidate.curve = masterBinCurve(candidate.spectrum, rate, nullptr, true);
        pool.push_back(std::move(candidate));
    }
    const auto aggregate = [&](const std::vector<int>& indices)
    {
        StereoSpectrum sum;
        sum.midBins.resize(AudioAnalyzer::numBins);
        sum.sideBins.resize(AudioAnalyzer::numBins);
        for (const int index : indices)
        {
            const auto& s = pool[static_cast<size_t>(index)].spectrum;
            sum.frames += s.frames;
            for (size_t bin = 0; bin < sum.midBins.size(); ++bin)
            {
                sum.midBins[bin] += s.midBins[bin];
                sum.sideBins[bin] += s.sideBins[bin];
            }
        }
        return masterBinCurve(sum, rate, nullptr, true);
    };
    std::printf("WINDOW_STUDY rate=%.0f seconds=%.3f frames=%d pool=%d windowSec=5\n",
        rate, input.getNumSamples() / rate, wholeSpectrum.frames, poolCount);
    for (int count : { 1, 2, 3, 5, 8, 12, 16 })
    {
        std::vector<int> evenly, energy, novelty;
        for (int i = 0; i < count; ++i) evenly.push_back((2 * i + 1) * poolCount / (2 * count));
        std::vector<int> ranked(poolCount);
        std::iota(ranked.begin(), ranked.end(), 0);
        std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return pool[a].energy > pool[b].energy; });
        energy.assign(ranked.begin(), ranked.begin() + count);
        novelty.push_back(0);
        while (static_cast<int>(novelty.size()) < count)
        {
            double best = -1.0; int selected = -1;
            for (int candidate = 0; candidate < poolCount; ++candidate)
            {
                if (std::find(novelty.begin(), novelty.end(), candidate) != novelty.end()) continue;
                double nearest = std::numeric_limits<double>::max();
                for (int chosen : novelty)
                    nearest = std::min(nearest, masterError(pool[candidate].curve, pool[chosen].curve).first);
                if (nearest > best) { best = nearest; selected = candidate; }
            }
            novelty.push_back(selected);
        }
        std::mt19937 rng(76123);
        double randomSum = 0.0, randomWorst = 0.0;
        for (int trial = 0; trial < 32; ++trial)
        {
            std::iota(ranked.begin(), ranked.end(), 0);
            std::shuffle(ranked.begin(), ranked.end(), rng);
            std::vector<int> selected(ranked.begin(), ranked.begin() + count);
            const double error = masterError(aggregate(selected), whole).first;
            randomSum += error;
            randomWorst = std::max(randomWorst, error);
        }
        const auto fixedError = masterError(aggregate(evenly), whole);
        const auto energyError = masterError(aggregate(energy), whole);
        const auto noveltyError = masterError(aggregate(novelty), whole);
        std::printf("WINDOW_COUNT n=%d seconds=%d fixedRMS=%.6f fixedMax=%.6f randomMeanRMS=%.6f randomWorstRMS=%.6f energyRMS=%.6f energyMax=%.6f noveltyRMS=%.6f noveltyMax=%.6f\n",
            count, count * 5, fixedError.first, fixedError.second, randomSum / 32.0, randomWorst,
            energyError.first, energyError.second, noveltyError.first, noveltyError.second);
    }
    // Simulate an online-compatible user visiting separated timeline regions.
    const std::array<int, poolCount> visits{ 0, 10, 5, 15, 2, 12, 7, 17, 1, 11, 6, 16, 3, 13, 8, 18, 4, 14, 9, 19 };
    std::vector<int> visited;
    Bands previous{};
    int stable = 0;
    bool fired = false;
    std::array<bool, 4> coverage{};
    for (int index : visits)
    {
        visited.push_back(index);
        coverage[static_cast<size_t>(index / 5)] = true;
        const Bands current = aggregate(visited);
        const double change = visited.size() > 1 ? masterError(current, previous).first : 1.0e6;
        stable = change < 0.5 ? stable + 1 : 0;
        const bool ready = visited.size() >= 5 && stable >= 2
            && std::all_of(coverage.begin(), coverage.end(), [](bool covered) { return covered; });
        if (ready && !fired)
        {
            const auto actual = masterError(current, whole);
            std::printf("WINDOW_STOP n=%zu delta=%.6f actualRMS=%.6f actualMax=%.6f criterion=delta0.5x2_4regions\n",
                visited.size(), change, actual.first, actual.second);
            fired = true;
        }
        previous = current;
    }
    if (!fired) std::printf("WINDOW_STOP n=none criterion=delta0.5x2_4regions\n");
    return failures == 0 ? 0 : 1;
}

int masterMatchDiagnosis(const char* path)
{
    if (std::getenv("BALANCER_MASTER_SAMPLING") != nullptr)
        return masterSamplingDiagnosis(path);
    if (std::getenv("BALANCER_MASTER_SOURCE_AUDIO") != nullptr || std::getenv("BALANCER_MASTER_REFERENCE_AUDIO") != nullptr)
        return masterOriginalAudioDiagnosis(path, std::getenv("BALANCER_MASTER_SOURCE_AUDIO"),
                                            std::getenv("BALANCER_MASTER_REFERENCE_AUDIO"));
    AudioAnalyzer::SpectralProfile source;
    ProfileManager::ReferenceProfile target;
    if (!loadMasterDiagnosisProfiles(path, source, target))
    {
        check(false, "Master fixture contains complete finite Light me up and pretend profiles");
        return 1;
    }
    constexpr double rate = 48000.0;
    constexpr int blockSize = 128;
    const auto input = masterProfileSignal(source, rate);
    const auto in = measureStereoSpectrum(input, rate);
    const auto rms = [](const Bands& a, const Bands& b)
    {
        double sum = 0.0;
        for (size_t band = 0; band < a.size(); ++band) sum += std::pow(a[band] - b[band], 2.0);
        return std::sqrt(sum / numBands);
    };
    const auto maxError = [](const Bands& a, const Bands& b)
    {
        float maximum = 0.0f;
        for (size_t band = 0; band < a.size(); ++band) maximum = std::max(maximum, std::abs(a[band] - b[band]));
        return maximum;
    };
    std::array<Bands, 4> requested{}, model{}, measured{};
    std::printf("MASTER_INPUT type=synthetic rate=%.0f frames=%d profileFitRMS=%.6f profileFitMax=%.6f baselineRMS=%.6f baselineMax=%.6f\n",
        rate, in.frames, rms(in.tonal, source.stereoDb), maxError(in.tonal, source.stereoDb),
        rms(source.stereoDb, target.targetStereoDb), maxError(source.stereoDb, target.targetStereoDb));
    check(maxError(in.tonal, source.stereoDb) < 0.05f, "Master synthetic fixture reproduces source profile, not original recording");
    for (int run = 0; run < 4; ++run)
    {
        const float amount = run == 0 ? 0.0f : 25.0f * (run + 1);
        auto mp = std::make_unique<MatchProcessor>();
        mp->prepare(rate, blockSize, 2);
        MatchProcessorTestAccess::stopControlOnly(*mp);
        GainProcessor gain;
        gain.prepare(rate, blockSize, 2);
        juce::AudioBuffer<float> block(2, blockSize);
        for (int warm = 0; warm < 1000; ++warm)
        {
            block.clear();
            mp->process(block, source, target, amount, 0.0f, 0.0f, true, 0);
        }
        Bands before{}, raw{}, normalized{};
        MatchProcessorTestAccess::readAppliedGains(*mp, before);
        requested[static_cast<size_t>(run)] = before;
        MatchProcessorTestAccess::response(*mp, before, raw, normalized);
        for (size_t band = 0; band < raw.size(); ++band)
            model[static_cast<size_t>(run)][band] = source.stereoDb[band] + normalized[band];
        // Prime IIR state with the same periodic signal, excluding start-up from the analysis.
        for (int offset = 0; offset < input.getNumSamples(); offset += blockSize)
        {
            for (int channel = 0; channel < 2; ++channel) block.copyFrom(channel, 0, input, channel, offset, blockSize);
            mp->process(block, source, target, amount, 0.0f, 0.0f, true, 0);
        }
        juce::AudioBuffer<float> output(2, input.getNumSamples());
        std::vector<double> timing;
        for (int offset = 0; offset < input.getNumSamples(); offset += blockSize)
        {
            for (int channel = 0; channel < 2; ++channel) block.copyFrom(channel, 0, input, channel, offset, blockSize);
            const auto start = std::chrono::steady_clock::now();
            gain.captureInput(block);
            mp->process(block, source, target, amount, 0.0f, 0.0f, true, 0);
            gain.process(block, 0.0f, false, false);
            timing.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            for (int channel = 0; channel < 2; ++channel) output.copyFrom(channel, offset, block, channel, 0, blockSize);
        }
        const auto out = measureStereoSpectrum(output, rate);
        Bands integrated{};
        std::array<double, numBands> predictedPower{};
        std::array<int, numBands> binCounts{};
        for (int bin = 1; bin < AudioAnalyzer::numBins; ++bin)
        {
            const double frequency = bin * rate / AudioAnalyzer::fftSize;
            int best = 0;
            double distance = std::numeric_limits<double>::max();
            for (int band = 0; band < numBands; ++band)
            {
                const double d = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
                if (d < distance) { best = band; distance = d; }
            }
            const auto b = static_cast<size_t>(best), k = static_cast<size_t>(bin);
            predictedPower[b] += (in.midBins[k] + in.sideBins[k])
                * std::pow(10.0, MatchProcessorTestAccess::masterResponse(*mp, frequency) / 10.0);
            ++binCounts[b];
        }
        double integratedMean = 0.0;
        for (size_t band = 0; band < integrated.size(); ++band)
        {
            integrated[band] = static_cast<float>(10.0 * std::log10(
                std::max(1.0e-30, predictedPower[band] / std::max(1, binCounts[band]))));
            integratedMean += integrated[band];
        }
        for (auto& value : integrated) value -= static_cast<float>(integratedMean / numBands);
        std::printf("MASTER_INTEGRATED amount=%.0f outFitRMS=%.6f outFitMax=%.6f refRMS=%.6f refMax=%.6f\n",
            amount, rms(out.tonal, integrated), maxError(out.tonal, integrated),
            rms(integrated, target.targetStereoDb), maxError(integrated, target.targetStereoDb));
        measured[static_cast<size_t>(run)] = out.tonal;
        Bands after{};
        MatchProcessorTestAccess::readAppliedGains(*mp, after);
        std::sort(timing.begin(), timing.end());
        std::printf("MASTER_RESULT amount=%.0f modelRMS=%.6f modelMax=%.6f outRMS=%.6f outMax=%.6f centerModelFitRMS=%.6f centerModelFitMax=%.6f gainMove=%.9f widthChange=%.9f p99Us=%.3f maxUs=%.3f misses=%d\n",
            amount, rms(model[static_cast<size_t>(run)], target.targetStereoDb),
            maxError(model[static_cast<size_t>(run)], target.targetStereoDb),
            rms(out.tonal, target.targetStereoDb), maxError(out.tonal, target.targetStereoDb),
            rms(out.tonal, model[static_cast<size_t>(run)]), maxError(out.tonal, model[static_cast<size_t>(run)]),
            maxError(before, after), maxError(out.width, in.width), timing[timing.size() * 99 / 100], timing.back(),
            static_cast<int>(std::count_if(timing.begin(), timing.end(), [](double us) { return us > blockSize / rate * 1.0e6; })));
        check(maxError(before, after) < 0.00001f, "Master settles without gain hunting");
        const auto sideGains = MatchProcessorTestAccess::smoothedStereoGains(*mp);
        check(std::all_of(sideGains.begin(), sideGains.end(), [](float value) { return value == 0.0f; })
            && MatchProcessorTestAccess::sideBroadbandGain(*mp) == 1.0f,
            "Master diagnosis leaves the separate Stereo chain neutral");
        if (run == 0) check(maxError(out.tonal, in.tonal) < 0.00001f, "Master zero Amount is fair uncorrected baseline");
    }
    for (size_t band = 0; band < source.stereoDb.size(); ++band)
    {
        std::printf("MASTER_BAND hz=%.3f source=%.5f ref=%.5f inError=%+.5f",
            AudioAnalyzer::getBandCenterFrequency(static_cast<int>(band)), source.stereoDb[band],
            target.targetStereoDb[band], source.stereoDb[band] - target.targetStereoDb[band]);
        for (int run = 0; run < 4; ++run)
            std::printf(" gain%d=%+.5f modelError%d=%+.5f outError%d=%+.5f", run, requested[static_cast<size_t>(run)][band],
                run, model[static_cast<size_t>(run)][band] - target.targetStereoDb[band],
                run, measured[static_cast<size_t>(run)][band] - target.targetStereoDb[band]);
        std::printf("\n");
    }
    masterMatchRegression();
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInitialiser;
    if (std::getenv("BALANCER_LEARN_MAPPING_BENCH") != nullptr)
        return learnMappingBenchmark();
    if (std::getenv("BALANCER_LEARN_ENGINE_BENCH") != nullptr)
        return activeLearnEngineBenchmark();
    if (std::getenv("BALANCER_LEARN_HOLD") != nullptr)
    {
        learnOutputInvariance();
        return failures == 0 ? 0 : 1;
    }
    if (std::getenv("BALANCER_MASTER_LEARN_REGRESSION") != nullptr)
    {
        masterLearnUpdatesStereo();
        learnInvalidDataPreservesProfile();
        return failures == 0 ? 0 : 1;
    }
    if (std::getenv("BALANCER_MASTER_STEREO_REAL") != nullptr)
        return masterStereoOriginalDiagnosis();
    if (std::getenv("BALANCER_MASTER_STEREO_SYNTH") != nullptr)
    {
        stereoProductionRegression(true);
        return failures == 0 ? 0 : 1;
    }
    if (std::getenv("BALANCER_FULL_WORKER_STUDY") != nullptr)
        return learnCallbackBenchmark();
    if (std::getenv("BALANCER_FULL_ORIGINAL_STUDY") != nullptr)
        return fullLearnOriginalStudy();
    if (std::getenv("BALANCER_MASTER_TRANSITION_STUDY") != nullptr)
    {
        masterProfileTransitionStudy();
        stereoProfileTransitionRegression();
        return failures == 0 ? 0 : 1;
    }
    if (std::getenv("BALANCER_MASTER_WORKER_STUDY") != nullptr)
        return learnCallbackBenchmark();
    if (std::getenv("BALANCER_WINDOW_STUDY") != nullptr)
        return masterWindowStudy();
    if (std::getenv("BALANCER_STEREO_DIAG") != nullptr)
        return stereoMatchDiagnosis();
    if (std::getenv("BALANCER_STEREO_ONLY") != nullptr)
    {
        stereoProductionRegression();
        return failures == 0 ? 0 : 1;
    }
    if (const char* path = std::getenv("BALANCER_CAPTURE_AUDIO"))
        return captureAudioRegression(path) ? 0 : 1;
    if (const char* path = std::getenv("BALANCER_MASTER_PROFILE_XML"))
        return masterMatchDiagnosis(path);
    if (std::getenv("BALANCER_LEARN_CALLBACK_BENCHMARK") != nullptr)
        return learnCallbackBenchmark();
    if (std::getenv("BALANCER_STEREO_LEARN_BENCHMARK") != nullptr)
        return learnCallbackBenchmark();
    if (std::getenv("BALANCER_REALTIME_BENCHMARK") != nullptr)
        return realtimeBenchmark();
    compactSpectrumSyntheticCases();
    weightedProfileStateRoundTripAndRestorePublication();
    learnWorkerPublishesWeightedProfile();
    learnWorkerReportsQueueOverrun();
    fullLearnCaptureAndFinish();
    masterLearnUpdatesStereo();
    learnInvalidDataPreservesProfile();
    learnOutputInvariance();
    stereoProfileTransitionRegression();
    trackProfileTransitionRegression();
    weightedTrackLimitsAndSilentBandGuard();
    stereoProductionRegression();
    masterMatchRegression();
    if (std::getenv("BALANCER_PROFILE_STATE_ONLY") != nullptr)
    {
        std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
        return failures == 0 ? 0 : 1;
    }
    if (std::getenv("BALANCER_COMPACT_STRESS_ONLY") != nullptr)
        return failures == 0 ? 0 : 1;
    snapshotConsistencyUnderConcurrentUpdates();
    protectedBandDriftIsReported();
    blockingBandIsRecorded();
    blockedBandWithinTolerance();
    trackMatchSyntheticSensitivityCases();
    relaxedHighBandCutUsesActualTrackControl();
    jointControlRegression();
    resetRebuildsCachedCoefficients();
    controlSleepsAndReactsToNewAmount();
    suppliedProfilesOfflineComparison();
    measuredSignalFollowsTonalFiltersWithoutChangingAudio();
    compareRealWavControllers();
    failures += runTonalMeasurementTests();
    failures += runProfileSelectionTests();
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
