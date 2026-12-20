// Regression tests for the Track Match diagnostic snapshot.
// Build with -DBALANCER_BUILD_TESTS=ON and run BalancerTests (or ctest).

#define BALANCER_ENABLE_TRACK_CUT_TEST_HOOK 1
#include <JuceHeader.h>
#include "MatchProcessor.h"
#include "ProfileAnalyzer.h"
#include "BalancerEngine.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <thread>
#if JUCE_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using Bands = std::array<float, MatchProcessor::numBands>;
using Snapshot = MatchProcessor::TrackDiagnosticsSnapshot;
constexpr int numBands = MatchProcessor::numBands;

int runTonalMeasurementTests();

struct MatchProcessorTestAccess
{
    static bool controlStep(MatchProcessor& mp) { return mp.computeTrackControlStep(); }
    static bool legacyControlStep(MatchProcessor& mp) { return mp.computeLegacyTrackControlStep(); }
    static bool jointSolverFinished(const MatchProcessor& mp) { return mp.jointSolverStepDb < 0.015625f; }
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
};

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
    const bool settledRead = mp->copyTrackDiagnosticsSnapshot(settled);
    std::this_thread::sleep_for(std::chrono::milliseconds(240));
    const bool idleRead = mp->copyTrackDiagnosticsSnapshot(idle);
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
    }
    const auto learned = analyzer->getLearnedProfile();
    check(learned.isValid, "five-second Learn succeeds on the real source WAV");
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
                if (mode == 0) MatchProcessorTestAccess::legacyControlStep(*mp);
                else MatchProcessorTestAccess::controlStep(*mp);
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
                mp->process(buffer, learned, reference, amount, 0.0f, 0.0f, false, 0, false);
                if ((offset / 512) % 4 == 3)
                {
                    if (mode == 0) MatchProcessorTestAccess::legacyControlStep(*mp);
                    else MatchProcessorTestAccess::controlStep(*mp);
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
} // namespace

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInitialiser;
    if (const char* path = std::getenv("BALANCER_CAPTURE_AUDIO"))
        return captureAudioRegression(path) ? 0 : 1;
    if (std::getenv("BALANCER_REALTIME_BENCHMARK") != nullptr)
        return realtimeBenchmark();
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
