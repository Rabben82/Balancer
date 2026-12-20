// Regression tests for the Track Match diagnostic snapshot.
// Build with -DBALANCER_BUILD_TESTS=ON and run BalancerTests (or ctest).

#define BALANCER_ENABLE_TRACK_CUT_TEST_HOOK 1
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
    static void pauseWorker(AudioAnalyzer& analyzer, bool pause)
    {
        analyzer.analysisWorkerPaused.store(pause, std::memory_order_release);
    }

    static juce::Thread::ThreadID workerThreadId(const AudioAnalyzer& analyzer)
    {
        return analyzer.worker.getThreadId();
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
          "version 4 weighted profile serializes and restores tonal and Side-energy data");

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
void benchmarkLearnCallbacks(const char* label, int blockSize, ToCurrentProfile toCurrentProfile)
{
    constexpr double sampleRate = 48000.0;
    constexpr int learnSamples = static_cast<int>(sampleRate * 5.0);
    constexpr double pi = 3.14159265358979323846;

    auto analyzer = std::make_unique<Analyzer>();
    analyzer->prepare(sampleRate, blockSize, 2);
    analyzer->startLearn();

    auto match = std::make_unique<MatchProcessor>();
    if (std::getenv("BALANCER_STEREO_BASELINE") != nullptr)
        MatchProcessorTestAccess::stereoVariant(*match, 0);
    match->prepare(sampleRate, blockSize, 2);
    auto gain = std::make_unique<GainProcessor>();
    gain->prepare(sampleRate, blockSize, 2);
    auto profiles = std::make_unique<ProfileManager>();
    const auto& reference = profiles->getProfile(false, 0);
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

    const bool stereoStress = std::getenv("BALANCER_STEREO_LEARN_BENCHMARK") != nullptr;
    const int totalBlocks = learnSamples / blockSize + (stereoStress ? static_cast<int>(sampleRate * 2.0) / blockSize : 16);
    for (int block = 0; block < totalBlocks; ++block)
    {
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

        const int samplesBefore = block * blockSize;
        const bool finishedBefore = !analyzer->isLearning();
        const bool profileReadyBefore = analyzer->hasLearnedProfile();
        const bool completesHere = !finishedBefore && samplesBefore + blockSize >= learnSamples;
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
        match->process(buffer, learned, reference, 100.0f, stereoAmount, 0.0f, false, 0, analyzer->isLearning());
        gain->process(buffer, 0.0f, false, false);
        const auto ended = std::chrono::steady_clock::now();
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
    std::printf("LEARN_BENCH %s block=%d deadline=%.1fus callbacks=%zu p99=%.1fus max=%.1fus overruns=%d frames=%zu frameMax=%.1fus frameOverruns=%d captureFinalMax=%.1fus captureFinalOverruns=%d publishMax=%.1fus publishOverruns=%d postMax=%.1fus postBlocks=%d boundaryKink=%.6f\n",
        label, blockSize, deadlineUs, allUs.size(), percentile(allUs, 0.99), maxUs, overruns,
        frameUs.size(), frameMaxUs, frameOverruns, completionMaxUs, completionOverruns,
        publicationMaxUs, publicationOverruns, maxPostLearnUs, postLearnBlocks, maxBoundaryKink);
    std::printf("LEARN_CALLBACK_CYCLES block=%d p99=%.0f max=%.0f maxOverrun=%.0f priority=%s\n", blockSize,
        percentile(allCycles, 0.99), allCycles.empty() ? 0.0 : *std::max_element(allCycles.begin(), allCycles.end()),
        maxOverrunCycles, std::getenv("BALANCER_BENCH_HIGH_PRIORITY") != nullptr ? "highest" : "normal");
    check(analyzer->hasLearnedProfile() && !analyzer->isLearning(), "Paced Learn completes while Stereo/control processing remains active");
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
        }
        return result;
    };

    for (const int blockSize : { 64, 128 })
    {
        benchmarkLearnCallbacks<AudioAnalyzer>(std::getenv("BALANCER_STEREO_BASELINE") != nullptr
            ? "balanced-stereo-baseline" : "weighted-bass-stereo", blockSize, toCurrentProfile);
    }
#if JUCE_WINDOWS
    if (highPriority && !SetThreadPriority(GetCurrentThread(), previousPriority)) return 1;
#endif
    return failures == 0 ? 0 : 1;
}

struct StereoSpectrum
{
    Bands width{}, correlation{}, monoDb{}, tonal{};
    std::vector<double> midBins, sideBins;
    int frames = 0;
};

StereoSpectrum measureStereoSpectrum(const juce::AudioBuffer<float>& audio, double rate)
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
            energy += mid[static_cast<size_t>(i)] * mid[static_cast<size_t>(i)]
                + side[static_cast<size_t>(i)] * side[static_cast<size_t>(i)];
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
    bool legacy = false, int variant = 2)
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
        mp->process(block, learned, reference, matchAmount, productionAmount, 0.0f, false, 0, false);
        MatchProcessorTestAccess::controlStep(*mp);
        const auto start = std::chrono::steady_clock::now();
        const bool pending = MatchProcessorTestAccess::stereoControlStep(*mp);
        const double cost = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        result.controlUs += cost; result.controlMaxUs = std::max(result.controlMaxUs, cost);
        controlTiming.push_back(cost);
        if (pending) result.stereoControlTicks = tick + 1;
        result.controlTicks = tick + 1;
        if (tick > 200 && MatchProcessorTestAccess::jointSolverFinished(*mp) && !pending) break;
    }
    for (int warm = 0; warm < 1000; ++warm)
    {
        block.clear();
        mp->process(block, learned, reference, matchAmount, productionAmount, 0.0f, false, 0, false);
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
        mp->process(block, learned, reference, matchAmount, productionAmount, 0.0f, false, 0, false);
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

void stereoProductionRegression()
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
            const auto render = renderStereoDiagnosis(input, rate, learned, reference, 0.0f, amount, in, 64);
            const auto out = measureStereoSpectrum(render.output, rate);
            const auto balanced = renderStereoDiagnosis(input, rate, learned, reference, 0.0f, amount, in, 64, false, 0);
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
                    const auto old = renderStereoDiagnosis(input, rate, learned, reference, 0.0f, amount, in, 64, true);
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
        mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        for (int i = 0; i < 15; ++i) MatchProcessorTestAccess::stereoControlStep(*mp);
        reference.targetWidthDb.fill(-28.0f);
        mp->process(block, learned, reference, 0, 50, 0, false, 0, false);
        bool pending = true;
        int ticks = 0;
        while (pending && ticks++ < 2200) pending = MatchProcessorTestAccess::stereoControlStep(*mp);
        check(!pending, "Stereo bounded solver converges after profile/amount change");
        for (int i = 0; i < 1000; ++i) mp->process(block, learned, reference, 0, 50, 0, false, 0, false);
        check(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f) < -4.0f,
              "Stereo profile change cannot publish the previous boost solution");
        const auto before = MatchProcessorTestAccess::allStereoGains(*mp);
        bool asleep = true;
        for (int i = 0; i < 50; ++i) asleep = !MatchProcessorTestAccess::stereoControlStep(*mp) && asleep;
        check(asleep, "Converged Stereo controller has no pending work");
        mp->process(block, learned, reference, 0, 50, 0, false, 0, false);
        check(before == MatchProcessorTestAccess::allStereoGains(*mp), "Converged Stereo targets do not drift");
        for (const float movingAmount : { 49.0f, 48.0f, 47.0f, 46.0f, 45.0f, 40.0f, 35.0f, 30.0f, 25.0f })
        {
            mp->process(block, learned, reference, 0, movingAmount, 0, false, 0, false);
            MatchProcessorTestAccess::stereoControlStep(*mp);
            mp->process(block, learned, reference, 0, movingAmount, 0, false, 0, false);
            const auto moving = MatchProcessorTestAccess::allStereoGains(*mp);
            check(std::abs(moving.back()) > 0.5f,
                "Continuous Stereo Amount updates retain a meaningful solution before convergence");
        }
        learned.hasSideEnergy = false; reference.targetWidthDb.fill(-5.0f);
        mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*mp)) {}
        for (int i = 0; i < 1000; ++i) mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        check(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f) <= 0.0001f,
              "Missing absolute Side-energy data cannot permit boost");
        learned.hasSideEnergy = true;
        learned.sideEnergyDb.fill(-60.0f); learned.widthDb.fill(-20.0f);
        reference.targetWidthDb.fill(18.0f);
        for (size_t b = 24; b < learned.widthDb.size(); ++b) learned.sideEnergyDb[b] = -140.0f;
        mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*mp)) {}
        for (int i = 0; i < 1500; ++i) mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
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
        mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*mp)) {}
        for (int i = 0; i < 1500; ++i) mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        check(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f) >= -18.0001f,
            "Extreme width requests remain bounded rather than chasing unattainable reference");
        reference.targetWidthDb.fill(-12.0f);
        learned.widthDb[5] = std::numeric_limits<float>::quiet_NaN();
        learned.sideEnergyDb[6] = std::numeric_limits<float>::quiet_NaN();
        mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        int invalidTicks = 0;
        while (MatchProcessorTestAccess::stereoControlStep(*mp) && invalidTicks++ < 2200) {}
        for (int i = 0; i < 1000; ++i) mp->process(block, learned, reference, 0, 100, 0, false, 0, false);
        check(invalidTicks < 2200 && !MatchProcessorTestAccess::stereoControlStep(*mp)
            && std::isfinite(MatchProcessorTestAccess::stereoResponse(*mp, 1000.0f)),
            "Non-finite band metadata is masked without continuously restarting Stereo solver");

        auto smooth = std::make_unique<MatchProcessor>();
        smooth->prepare(rate, 64, 2); MatchProcessorTestAccess::stopControlOnly(*smooth);
        learned.widthDb.fill(-20.0f); learned.sideEnergyDb.fill(-60.0f);
        reference.targetWidthDb.fill(-12.0f);
        smooth->process(block, learned, reference, 0, 100, 0, false, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*smooth)) {}
        smooth->process(block, learned, reference, 0, 100, 0, false, 0, false);
        const auto target = MatchProcessorTestAccess::allStereoGains(*smooth);
        const auto actual = MatchProcessorTestAccess::smoothedStereoGains(*smooth);
        const float expectedAlpha = static_cast<float>(1.0 - std::exp(-64.0 / (rate * 0.020)));
        bool smoothShape = true;
        for (size_t i = 0; i + 1 < target.size(); ++i)
            smoothShape = smoothShape && std::abs(actual[i] - target[i] * expectedAlpha) < 0.0002f;
        check(smoothShape, "Stereo coefficient smoothing has the same 20 ms time constant at every sample rate");
        for (int i = 0; i < 1500; ++i) smooth->process(block, learned, reference, 0, 100, 0, false, 0, false);
        const auto stable = MatchProcessorTestAccess::allStereoGains(*smooth);
        bool deterministic = true;
        smooth->prepare(rate, 64, 2); MatchProcessorTestAccess::stopControlOnly(*smooth);
        smooth->process(block, learned, reference, 0, 100, 0, false, 0, false);
        while (MatchProcessorTestAccess::stereoControlStep(*smooth)) {}
        smooth->process(block, learned, reference, 0, 100, 0, false, 0, false);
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
    live->process(silence, profile, reference, 0, 100, 0, false, 0, false);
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

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInitialiser;
    if (std::getenv("BALANCER_STEREO_DIAG") != nullptr)
        return stereoMatchDiagnosis();
    if (std::getenv("BALANCER_STEREO_ONLY") != nullptr)
    {
        stereoProductionRegression();
        return failures == 0 ? 0 : 1;
    }
    if (const char* path = std::getenv("BALANCER_CAPTURE_AUDIO"))
        return captureAudioRegression(path) ? 0 : 1;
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
    weightedTrackLimitsAndSilentBandGuard();
    stereoProductionRegression();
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
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
