#include "TonalMeasurement.h"
#include "ProfileAnalyzer.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

struct TonalMeasurementTestAccess
{
    static void stopWorker(TonalMeasurement& m)
    {
        m.running.store(false, std::memory_order_release);
        m.worker.join();
    }

    static void startWorker(TonalMeasurement& m)
    {
        m.running.store(true, std::memory_order_release);
        m.worker = std::thread([&m] { m.run(); });
    }

    static uint64_t generation(const TonalMeasurement& m)
    {
        return m.generation.load(std::memory_order_acquire);
    }
};

namespace tonalMeasurementTests
{
using Snapshot = TonalMeasurement::Snapshot;
using Bands = std::array<float, 32>;
constexpr double rate = 48000.0;
constexpr double pi = 3.14159265358979323846;
int failures = 0;

void check(bool condition, const char* text)
{
    std::printf("  [%s] %s\n", condition ? "PASS" : "FAIL", text);
    if (!condition) ++failures;
}

template <typename Predicate>
bool waitFor(TonalMeasurement& measurement, Predicate predicate, Snapshot& snapshot)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    do
    {
        if (measurement.copySnapshot(snapshot) && predicate(snapshot))
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

int closestBand(float frequency)
{
    int best = 0;
    float distance = 1.0e9f;
    for (int band = 0; band < 32; ++band)
    {
        const float candidate = std::abs(std::log2(frequency / AudioAnalyzer::getBandCenterFrequency(band)));
        if (candidate < distance) { distance = candidate; best = band; }
    }
    return best;
}

Bands normalisedReference(Bands reference)
{
    double sum = 0.0;
    for (const float value : reference)
        sum += value;
    const auto mean = static_cast<float>(sum / reference.size());
    for (auto& value : reference)
        value -= mean;
    return reference;
}

// Pacing on worker progress keeps normal tests below the bounded queue limit.
bool feed(TonalMeasurement& m, const Bands& reference, int identity, int start, int count,
          float lowGain, bool silence = false)
{
    Snapshot snapshot;
    for (int offset = 0; offset < count; offset += 4096)
    {
        const int length = std::min(4096, count - offset);
        for (int block = 0; block < length; block += 137)
        {
            const int blockLength = std::min(137, length - block);
            m.beginBlock(reference, true, identity);
            for (int i = 0; i < blockLength; ++i)
            {
                const int n = start + offset + block + i;
                const float low = silence ? 0.0f : 0.1f * static_cast<float>(std::sin(2 * pi * 200 * n / 32768));
                const float high = silence ? 0.0f : 0.1f * static_cast<float>(std::sin(2 * pi * 4000 * n / 32768));
                m.pushSample(low + high, low * 0.25f, low * lowGain + high, low * 0.25f * lowGain);
            }
            m.endBlock();
        }
        const double target = static_cast<double>((start + offset + length) / 256 * 256) / rate;
        if (!waitFor(m, [target](const Snapshot& s) { return s.elapsedSeconds >= target; }, snapshot))
            return false;
    }
    return true;
}

void identicalAndResponse()
{
    std::printf("Tonal measurement: paired spectra and response\n");
    TonalMeasurement m;
    m.prepare(rate);
    m.setEnabled(true);
    Bands ref{};
    ref[3] = 7.5f;
    const bool captured = feed(m, ref, 1, 0, 49152, 1.0f);
    Snapshot s;
    m.copySnapshot(s);
    check(captured && s.active && s.ready && !s.weak && !s.interrupted && s.frames == 2,
          "two overlapping frames captured without gaps");
    check(s.referenceDb == normalisedReference(ref) && std::abs(s.elapsedSeconds - 49152.0 / rate) < 1e-10,
          "reference is normalized for comparison and elapsed time counts published samples");
    bool identical = true;
    for (size_t i = 0; i < 32; ++i)
        identical = identical && std::abs(s.inputDb[i] - s.outputDb[i]) < 0.001f;
    check(identical && s.ready, "paired identical input/output have identical curves");

    ref[3] = -4.0f;
    m.beginBlock(ref, true, 2);
    m.copySnapshot(s);
    check(!s.ready && s.frames == 0, "profile change immediately invalidates previous measurement");
    m.endBlock();
    const bool changed = feed(m, ref, 2, 0, 32768, 0.25f);
    m.copySnapshot(s);
    const int low = closestBand(static_cast<float>(rate * 200 / 32768));
    const int high = closestBand(static_cast<float>(rate * 4000 / 32768));
    const float relative = (s.outputDb[low] - s.inputDb[low]) - (s.outputDb[high] - s.inputDb[high]);
    check(changed && s.ready && s.referenceDb == normalisedReference(ref) && std::abs(relative + 12.0412f) < 0.3f,
          "frequency-dependent output change is measured, not inferred");
}

void silenceAndActivation()
{
    std::printf("Tonal measurement: silence and activation epochs\n");
    TonalMeasurement m;
    m.prepare(rate);
    Bands ref{};
    Snapshot s;
    m.setEnabled(true);
    m.copySnapshot(s);
    check(s.active && !s.ready && s.weak, "initial enable is active before audio");
    const bool captured = feed(m, ref, 5, 0, 32768, 1.0f, true);
    m.copySnapshot(s);
    check(captured && s.weak && !s.ready && s.frames == 0 && s.elapsedSeconds == 32768.0 / rate,
          "silent window is weak even with no accepted frames");
    m.setEnabled(true);
    m.setEnabled(false);
    m.copySnapshot(s);
    check(s.active && s.elapsedSeconds == 32768.0 / rate, "second editor keeps measurement active");
    m.setEnabled(false);
    m.copySnapshot(s);
    check(!s.active && !s.ready && s.frames == 0, "last editor disables immediately");
    m.setEnabled(true);
    m.copySnapshot(s);
    check(s.active && !s.ready && s.frames == 0 && s.elapsedSeconds == 0,
          "re-enable cannot expose an earlier snapshot before audio");
    m.beginBlock(ref, false, 5);
    m.endBlock();
    check(waitFor(m, [](const Snapshot& x) { return x.active && x.referenceDb == Bands{}; }, s)
          && !s.ready, "invalid reference does not produce a ready comparison");
}

void discontinuitiesAndOverflow()
{
    std::printf("Tonal measurement: discontinuities and overflow\n");
    TonalMeasurement m;
    m.prepare(rate);
    m.setEnabled(true);
    Bands ref{};
    check(feed(m, ref, 7, 0, 32768, 1.0f), "baseline frame captured");
    m.markDiscontinuity();
    Snapshot first, repeated;
    m.copySnapshot(first);
    for (int i = 0; i < 1000; ++i) m.markDiscontinuity();
    m.copySnapshot(repeated);
    check(first == repeated && first.interrupted && !first.ready && first.frames == 0,
          "repeated bypass blocks invalidate immediately and idempotently");
    check(feed(m, ref, 7, 0, 32768, 1.0f), "capture resumes after discontinuity");
    m.copySnapshot(first);
    check(first.interrupted && first.frames == 1, "post-gap frames do not include pre-gap frames");

    m.beginBlock(ref, true, 8);
    for (int i = 0; i < 8000000; ++i)
        m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
    m.endBlock();
    m.copySnapshot(first);
    check(first.interrupted && (!first.ready || first.elapsedSeconds < 8000000.0 / rate),
          "bounded queue overflow marks the new contiguous segment interrupted");
    ref[0] = 9.0f;
    m.beginBlock(ref, true, 9);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    bool resetPublished = false;
    do
    {
        m.endBlock();
        if (m.copySnapshot(first) && first.referenceDb == normalisedReference(ref))
        {
            resetPublished = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < deadline);
    check(resetPublished, "obsolete packets are discarded after profile reset");
    check(feed(m, ref, 9, 0, 32768, 1.0f), "new profile drains obsolete queue and captures fresh samples");
    m.copySnapshot(first);
    check(first.ready && !first.interrupted && first.frames == 1
          && first.elapsedSeconds == 32768.0 / rate, "profile reset clears the interruption and old samples");
}

void acceptedThenSilent()
{
    std::printf("Tonal measurement: latest-window activity\n");
    TonalMeasurement m;
    m.prepare(rate);
    m.setEnabled(true);
    Bands ref{};
    Snapshot active, silent, later;
    check(feed(m, ref, 11, 0, 32768, 1.0f), "active window captured before silence");
    m.copySnapshot(active);
    check(active.ready && !active.weak && active.frames == 1, "accepted window is not weak");
    check(feed(m, ref, 11, 32768, 32768, 1.0f, true), "full silent window captured");
    m.copySnapshot(silent);
    check(silent.ready && silent.weak && silent.frames == 2
          && silent.elapsedSeconds == 65536.0 / rate,
          "latest silent window is weak while accepted and mixed-window history remains ready");
    check(feed(m, ref, 11, 65536, 16384, 1.0f, true), "another silent hop captured");
    m.copySnapshot(later);
    check(later.weak && later.frames == silent.frames && later.inputDb == silent.inputDb
          && later.outputDb == silent.outputDb,
          "silent windows preserve accepted-frame averages without incrementing frames");
    check(feed(m, ref, 11, 81920, 32768, 1.0f), "signal resumes after silence");
    m.copySnapshot(later);
    check(later.ready && !later.weak && later.frames > silent.frames,
          "latest accepted window clears weak again");
}

void lifecycleWithSnapshotReader()
{
    std::printf("Tonal measurement: lifecycle concurrent with UI snapshots (audio quiescent)\n");
    TonalMeasurement m;
    m.setEnabled(true);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0}, inconsistent{0};
    std::thread reader([&]
    {
        while (!stop.load(std::memory_order_acquire))
        {
            Snapshot s;
            const bool available = m.copySnapshot(s);
            if (available != (s.sampleRate > 0.0)
                || (s.sampleRate != 0.0 && s.sampleRate != 44100.0 && s.sampleRate != rate)
                || s.active != available || s.weak != available || s.ready
                || s.frames != 0 || s.elapsedSeconds != 0.0)
                inconsistent.fetch_add(1, std::memory_order_relaxed);
            reads.fetch_add(1, std::memory_order_release);
            std::this_thread::yield();
        }
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (reads.load(std::memory_order_acquire) == 0
           && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    for (int cycle = 0; cycle < 12; ++cycle)
    {
        m.prepare(cycle % 2 == 0 ? 44100.0 : rate);
        m.release();
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    check(reads.load() > 0 && inconsistent.load() == 0,
          "UI reads observe coherent released/prepared states across worker restarts");
    Snapshot s;
    check(!m.copySnapshot(s) && s == Snapshot{}, "released snapshot is empty");
}

void actualProfileEquivalence()
{
    std::printf("Tonal measurement: actual WAV ProfileAnalyzer equivalence\n");
    const auto stem = "TonalMeasurementTests-" + juce::Uuid().toString();
    const auto directory = juce::File::getCurrentWorkingDirectory();
    const auto first = directory.getChildFile(stem + "-a.wav");
    const auto second = directory.getChildFile(stem + "-b.wav");
    struct Cleanup
    {
        juce::File first, second;
        ~Cleanup() { first.deleteFile(); second.deleteFile(); }
    } cleanup{first, second};

    constexpr int length = AudioAnalyzer::fftSize + 2 * AudioAnalyzer::hopSize + 123;
    juce::AudioBuffer<float> original(2, length);
    uint32_t noiseState = 17;
    for (int i = 0; i < length; ++i)
        for (int channel = 0; channel < 2; ++channel)
        {
            noiseState = noiseState * 1664525u + 1013904223u;
            const float noise = static_cast<float>(noiseState >> 8) / 16777216.0f - 0.5f;
            original.setSample(channel, i, 0.15f * noise + 0.08f
                * static_cast<float>(std::sin(2 * pi * (200 + 70 * channel) * i / 32768)));
        }
    juce::WavAudioFormat wav;
    const auto writeWav = [&](const juce::File& file)
    {
        std::unique_ptr<juce::OutputStream> stream = file.createOutputStream();
        if (!stream) return false;
        const auto options = juce::AudioFormatWriterOptions{}
            .withSampleRate(rate).withNumChannels(2).withBitsPerSample(24);
        auto writer = wav.createWriterFor(stream, options);
        return writer && writer->writeFromAudioSampleBuffer(original, 0, length);
    };
    if (!writeWav(first) || !writeWav(second))
    {
        check(false, "create the two uniquely named test WAV files");
        return;
    }

    juce::Array<juce::File> files;
    files.add(first);
    files.add(second);
    const auto profile = ProfileAnalyzer::analyzeFiles(files);
    if (!profile.isValid || profile.tracks.size() != 2)
    {
        check(false, "actual ProfileAnalyzer accepts the two WAV files");
        return;
    }
    check(profile.tracks[0].analyzedFrames == 3 && profile.tracks[1].analyzedFrames == 3,
          "file analyzer uses complete 32768-sample windows and 16384-sample hops");

    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(first));
    juce::AudioBuffer<float> decoded(2, length);
    if (!reader || !reader->read(&decoded, 0, length, 0, true, true))
    {
        check(false, "read quantized WAV data back for worker input");
        return;
    }
    TonalMeasurement m;
    m.prepare(reader->sampleRate);
    m.setEnabled(true);
    Snapshot snapshot;
    bool captured = true;
    for (int offset = 0; offset < length; offset += 4096)
    {
        const int blockLength = std::min(4096, length - offset);
        m.beginBlock(profile.stereoDb, true, 13);
        for (int i = offset; i < offset + blockLength; ++i)
        {
            const float left = decoded.getSample(0, i), right = decoded.getSample(1, i);
            const float mid = 0.5f * (left + right), side = 0.5f * (left - right);
            m.pushSample(mid, side, mid, side);
        }
        m.endBlock();
        const double target = static_cast<double>((offset + blockLength) / 256 * 256) / reader->sampleRate;
        if (!waitFor(m, [target](const Snapshot& s) { return s.elapsedSeconds >= target; }, snapshot))
        {
            captured = false;
            break;
        }
    }
    check(captured && snapshot.ready && !snapshot.interrupted && snapshot.frames == 3
          && snapshot.elapsedSeconds == static_cast<double>(length / 256 * 256) / reader->sampleRate,
          "worker matches file frame count and hops, excluding fewer than 256 buffered trailing samples");
    bool equivalent = captured && snapshot.ready;
    for (size_t band = 0; band < 32; ++band)
        equivalent = equivalent && std::isfinite(snapshot.inputDb[band])
            && std::abs(snapshot.inputDb[band] - profile.stereoDb[band]) < 0.001f
            && std::abs(snapshot.inputDb[band] - profile.tracks[0].stereoDb[band]) < 0.001f;
    check(equivalent, "all 32 worker input bands match actual ProfileAnalyzer::analyzeFiles");
    reader.reset();
    check(first.deleteFile() && second.deleteFile(), "delete only the two owned test WAV files");
}

void smallBlocksDuringActivation()
{
    std::printf("Tonal measurement: 16-sample host blocks during worker activation\n");
    TonalMeasurement m;
    m.prepare(rate);
    // Let the initially disabled worker enter its long idle polling interval.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    m.setEnabled(true);
    Bands reference{};
    const auto start = std::chrono::steady_clock::now();
    constexpr int samples = 32768;
    for (int offset = 0; offset < samples; offset += 16)
    {
        m.beginBlock(reference, true, 17);
        for (int i = 0; i < 16; ++i)
            m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
        m.endBlock();
        std::this_thread::sleep_until(start + std::chrono::nanoseconds(
            static_cast<int64_t>((offset + 16) * 1000000000.0 / rate)));
    }
    Snapshot snapshot;
    check(waitFor(m, [](const Snapshot& s) { return s.elapsedSeconds >= samples / rate; }, snapshot)
          && snapshot.ready && snapshot.frames == 1 && !snapshot.interrupted,
          "real-time paced 16-sample blocks survive disabled-to-enabled polling without overflow");

    m.beginBlock(reference, true, 17);
    for (int i = 0; i < 255; ++i)
        m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
    m.endBlock();
    Snapshot buffered;
    m.copySnapshot(buffered);
    check(buffered == snapshot, "255 trailing samples do not publish a partial packet at endBlock");
    m.beginBlock(reference, true, 17);
    m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
    m.endBlock();
    check(waitFor(m, [](const Snapshot& s) { return s.elapsedSeconds >= (samples + 256) / rate; }, buffered)
          && !buffered.interrupted, "next host block completes the retained packet in FIFO order");
    m.beginBlock(reference, true, 17);
    m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
    m.endBlock();
    m.markDiscontinuity();
    m.beginBlock(reference, true, 17);
    m.endBlock();
    check(waitFor(m, [](const Snapshot& s) { return s.interrupted && s.frames == 0; }, buffered)
          && buffered.elapsedSeconds == 0.0, "discontinuity discards an unpublished partial packet");
}

void fullQueueMetadataRetry()
{
    std::printf("Tonal measurement: metadata-only retry against a full queue\n");
    TonalMeasurement m;
    m.prepare(rate);
    TonalMeasurementTestAccess::stopWorker(m);
    m.setEnabled(true);
    Bands reference{};
    m.beginBlock(reference, true, 19);
    // Exactly fill all 256 slots with full sample packets. The worker is
    // stopped to make the queue-full condition independent of CPU scheduling.
    for (int i = 0; i < 65536; ++i)
        m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
    m.endBlock();
    reference[0] = 19.0f;
    m.beginBlock(reference, true, 20);
    Snapshot reset, retry;
    m.copySnapshot(reset);
    const auto resetGeneration = TonalMeasurementTestAccess::generation(m);
    for (int i = 0; i < 100; ++i) m.endBlock();
    m.copySnapshot(retry);
    check(reset == retry && !retry.interrupted && !retry.ready && retry.frames == 0
          && TonalMeasurementTestAccess::generation(m) == resetGeneration,
          "full-queue metadata retries neither drop audio nor change the reset generation");
    TonalMeasurementTestAccess::startWorker(m);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    bool published = false;
    do
    {
        m.endBlock();
        if (m.copySnapshot(retry) && retry.referenceDb == normalisedReference(reference))
        {
            published = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < deadline);
    check(published && !retry.interrupted && retry.elapsedSeconds == 0.0,
          "dirty profile metadata is retried after obsolete packets drain, without a false interruption");
    check(feed(m, reference, 20, 0, 32768, 1.0f), "fresh audio follows the retried profile metadata");
    m.copySnapshot(retry);
    check(retry.ready && !retry.interrupted && retry.frames == 1
          && retry.elapsedSeconds == 32768.0 / rate,
          "profile reset excludes all queued old audio and starts an uninterrupted measurement");
}

void unsupportedRatesAreNotCompared()
{
    std::printf("Tonal measurement: unsupported profile-analysis sample rates\n");
    for (const double sampleRate : { 32000.0, 384000.0 })
    {
        TonalMeasurement m;
        m.prepare(sampleRate);
        m.setEnabled(true);
        Snapshot snapshot;
        const bool markedImmediately = m.copySnapshot(snapshot) && snapshot.active
            && snapshot.unsupportedRate && !snapshot.ready;
        Bands reference{};
        m.beginBlock(reference, true, 0);
        for (int i = 0; i < AudioAnalyzer::fftSize; ++i)
            m.pushSample(0.1f, 0.0f, 0.1f, 0.0f);
        m.endBlock();
        const double duration = AudioAnalyzer::fftSize / sampleRate;
        const bool captured = waitFor(m, [duration](const Snapshot& s)
        {
            return s.elapsedSeconds >= duration;
        }, snapshot);
        check(markedImmediately && captured && snapshot.unsupportedRate
              && !snapshot.ready && snapshot.frames == 0,
              "rate rejected by profile mapping never produces a ready comparison");
    }
}
}

int runTonalMeasurementTests()
{
    using namespace tonalMeasurementTests;
    failures = 0;
    identicalAndResponse();
    silenceAndActivation();
    discontinuitiesAndOverflow();
    acceptedThenSilent();
    lifecycleWithSnapshotReader();
    actualProfileEquivalence();
    smallBlocksDuringActivation();
    fullQueueMetadataRetry();
    unsupportedRatesAreNotCompared();
    return failures;
}
