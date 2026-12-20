#pragma once

#include <JuceHeader.h>
#include "AudioAnalyzer.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

// One audio producer, UI/control consumers, and an independent analysis worker.
// Lifecycle calls are serialized and require quiescent audio. UI snapshot reads
// may overlap prepare/release; destruction requires all callers to be quiescent.
// Pair setEnabled(true/false) per editor, including across prepare/release.
class TonalMeasurement
{
public:
    struct Snapshot
    {
        std::array<float, 32> inputDb{}, outputDb{}, referenceDb{};
        uint64_t frames = 0;
        double elapsedSeconds = 0, sampleRate = 0;
        bool active = false, ready = false, weak = false, interrupted = false;
        bool unsupportedRate = false;
        bool operator==(const Snapshot&) const = default;
    };

    TonalMeasurement() = default;
    ~TonalMeasurement() { release(); }
    TonalMeasurement(const TonalMeasurement&) = delete;
    TonalMeasurement& operator=(const TonalMeasurement&) = delete;

    void prepare(double rate)
    {
        release();
        const double preparedRate = std::isfinite(rate) && rate > 0.0 ? rate : 44100.0;
        queue = std::make_unique<Packet[]>(queueCapacity);
        state = std::make_unique<WorkerState>(preparedRate);
        writeIndex.store(0, std::memory_order_relaxed);
        readIndex.store(0, std::memory_order_relaxed);
        generation.store(1, std::memory_order_relaxed);
        interrupted.store(false, std::memory_order_relaxed);
        audioControl = ~uint64_t{};
        audioGeneration = 1;
        haveContext = false;
        discontinuityPending = false;
        packet.count = 0;
        dirty = false;
        {
            std::lock_guard<std::mutex> lock(snapshotMutex);
            sampleRate = preparedRate;
            sampleRateSupported = state->sampleRateSupported;
            published = {};
            published.sampleRate = sampleRate;
            published.unsupportedRate = !sampleRateSupported;
            publishedGeneration = 0;
            publishedControl = ~uint64_t{};
        }
        running.store(true, std::memory_order_release);
        worker = std::thread([this] { run(); });
    }

    void release()
    {
        running.store(false, std::memory_order_release);
        if (worker.joinable())
            worker.join();
        queue.reset();
        state.reset();
        std::lock_guard<std::mutex> lock(snapshotMutex);
        sampleRate = 0.0;
        sampleRateSupported = false;
        published = {};
        publishedGeneration = 0;
        publishedControl = ~uint64_t{};
    }

    // Calls are balanced per editor. Only zero/nonzero transitions change the
    // epoch; opening a second editor does not restart the measurement.
    void setEnabled(bool enabled)
    {
        auto old = control.load(std::memory_order_relaxed);
        for (;;)
        {
            const uint32_t count = static_cast<uint32_t>(old);
            if ((!enabled && count == 0) || (enabled && count == UINT32_MAX))
                return;
            const uint32_t nextCount = enabled ? count + 1 : count - 1;
            auto epoch = old & 0xffffffff00000000ULL;
            if ((count == 0) != (nextCount == 0))
                epoch += uint64_t{1} << 32;
            const uint64_t next = epoch | nextCount;
            if (control.compare_exchange_weak(old, next, std::memory_order_release,
                                              std::memory_order_relaxed))
                return;
        }
    }

    void beginBlock(const std::array<float, 32>& referenceDb, bool refValid, int profileIdentity)
    {
        const auto current = controlKey();
        const bool changed = !haveContext || current != audioControl
            || referenceDb != reference || refValid != referenceValid || profileIdentity != identity;
        if (changed)
        {
            packet.count = 0;
            reference = referenceDb;
            referenceValid = refValid;
            identity = profileIdentity;
            audioControl = current;
            haveContext = true;
            interrupted.store(false, std::memory_order_release);
            audioGeneration = generation.fetch_add(1, std::memory_order_acq_rel) + 1;
            dirty = (current & 1u) != 0;
        }
        discontinuityPending = false;
    }

    void pushSample(float inMid, float inSide, float outMid, float outSide) noexcept
    {
        if (!queue || !(audioControl & 1u)
            || controlKey() != audioControl)
            return;
        packet.samples[packet.count++] = { inMid, inSide, outMid, outSide };
        if (packet.count == packetSamples)
            flush();
    }

    void endBlock() noexcept
    {
        if (!queue || !(audioControl & 1u))
            return;
        if (controlKey() != audioControl)
        {
            packet.count = 0;
            dirty = false;
            return;
        }
        if (dirty)
            enqueue(0);
    }

    void markDiscontinuity() noexcept
    {
        if (!queue || !haveContext || !(audioControl & 1u)
            || controlKey() != audioControl || discontinuityPending)
            return;
        discontinuityPending = true;
        packet.count = 0;
        interrupted.store(true, std::memory_order_release);
        audioGeneration = generation.fetch_add(1, std::memory_order_acq_rel) + 1;
        dirty = true;
    }

    // Returns a coherent snapshot, including a not-yet-published reset state.
    // elapsedSeconds counts contiguous worker-published samples, including
    // silence; frames counts accepted, overlapping FFT windows. Full 256-sample
    // packets cross host block boundaries: fewer than 256 trailing samples stay
    // buffered until the next samples arrive, or are discarded by a stream reset.
    bool copySnapshot(Snapshot& result) const
    {
        std::lock_guard<std::mutex> lock(snapshotMutex);
        const auto c = controlKey();
        const auto g = generation.load(std::memory_order_acquire);
        if (publishedControl == c && publishedGeneration == g)
            result = published;
        else
        {
            result = {};
            result.sampleRate = sampleRate;
            result.active = sampleRate > 0 && (c & 1u) != 0;
            result.unsupportedRate = sampleRate > 0 && !sampleRateSupported;
            result.weak = result.active;
            result.interrupted = result.active && interrupted.load(std::memory_order_acquire);
        }
        return sampleRate > 0;
    }

private:
    friend struct TonalMeasurementTestAccess;
    static constexpr int fftSize = AudioAnalyzer::fftSize;
    static constexpr int hopSize = AudioAnalyzer::hopSize;
    static constexpr int numBins = AudioAnalyzer::numBins;
    static constexpr size_t packetSamples = 256;
    static constexpr uint64_t queueCapacity = 256;
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
                  "TonalMeasurement requires lock-free 64-bit atomics");
    static_assert(std::atomic<bool>::is_always_lock_free,
                  "TonalMeasurement requires lock-free boolean atomics");

    struct Sample { float inMid, inSide, outMid, outSide; };
    uint64_t controlKey() const noexcept
    {
        const auto value = control.load(std::memory_order_acquire);
        return (value & 0xffffffff00000000ULL) | (static_cast<uint32_t>(value) != 0 ? 1u : 0u);
    }
    struct Packet
    {
        std::array<Sample, packetSamples> samples{};
        std::array<float, 32> reference{};
        uint64_t generation = 0, control = 0;
        size_t count = 0;
        bool refValid = false, interrupted = false;
    };

    struct WorkerState
    {
        explicit WorkerState(double rate)
            : fft(AudioAnalyzer::fftOrder),
              window(fftSize, juce::dsp::WindowingFunction<float>::hann, false)
        {
            for (int bin = 1; bin < numBins; ++bin)
            {
                const float f = static_cast<float>(bin * rate / fftSize);
                int best = 0;
                float distance = std::abs(std::log2(std::max(1.0f, f)
                    / AudioAnalyzer::getBandCenterFrequency(0)));
                for (int band = 1; band < 32; ++band)
                {
                    const float d = std::abs(std::log2(std::max(1.0f, f)
                        / AudioAnalyzer::getBandCenterFrequency(band)));
                    if (d < distance) { best = band; distance = d; }
                }
                mapping[static_cast<size_t>(bin)] = best;
                ++counts[static_cast<size_t>(best)];
            }
            sampleRateSupported = rate >= 40000.0
                && std::all_of(counts.begin(), counts.end(), [](int count) { return count > 0; });
        }
        juce::dsp::FFT fft;
        juce::dsp::WindowingFunction<float> window;
        std::array<int, numBins> mapping{};
        std::array<int, 32> counts{};
        std::array<std::array<float, fftSize>, 4> ring{};
        std::array<std::array<float, fftSize * 2>, 4> data{};
        std::array<std::array<double, 32>, 4> power{};
        uint64_t samples = 0, frames = 0, generation = 0;
        size_t pos = 0;
        bool sampleRateSupported = false;
        Snapshot snapshot{};
    };

    void flush() noexcept
    {
        enqueue(packet.count);
    }

    void enqueue(size_t count) noexcept
    {
        const auto w = writeIndex.load(std::memory_order_relaxed);
        if (w - readIndex.load(std::memory_order_acquire) >= queueCapacity)
        {
            // A pending context/reset notice contains no audio to lose. Keep
            // it dirty for retry without declaring a new stream gap.
            if (count == 0)
                return;
            packet.count = 0;
            interrupted.store(true, std::memory_order_release);
            audioGeneration = generation.fetch_add(1, std::memory_order_acq_rel) + 1;
            dirty = true;
            return;
        }
        packet.reference = reference;
        packet.refValid = referenceValid;
        packet.generation = audioGeneration;
        packet.control = audioControl;
        packet.interrupted = interrupted.load(std::memory_order_acquire);
        auto& destination = queue[static_cast<size_t>(w % queueCapacity)];
        destination = packet;
        destination.count = count;
        writeIndex.store(w + 1, std::memory_order_release);
        if (count != 0)
            packet.count = 0;
        dirty = false;
    }

    void run()
    {
        while (running.load(std::memory_order_acquire))
        {
            const auto r = readIndex.load(std::memory_order_relaxed);
            if (r == writeIndex.load(std::memory_order_acquire))
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(
                    (controlKey() & 1u) != 0 ? 2 : 100));
                continue;
            }
            const auto& p = queue[static_cast<size_t>(r % queueCapacity)];
            if (p.generation == generation.load(std::memory_order_acquire)
                && p.control == controlKey())
                consume(p);
            readIndex.store(r + 1, std::memory_order_release);
        }
    }

    void consume(const Packet& p)
    {
        auto& s = *state;
        if (s.generation != p.generation)
        {
            s.generation = p.generation;
            s.samples = s.frames = 0;
            s.pos = 0;
            for (auto& channel : s.power) channel.fill(0.0);
            s.snapshot = {};
            s.snapshot.active = true;
            s.snapshot.weak = true;
            s.snapshot.sampleRate = sampleRate;
            s.snapshot.unsupportedRate = !s.sampleRateSupported;
            s.snapshot.referenceDb = p.reference;
            double referenceSum = 0.0;
            for (const auto value : s.snapshot.referenceDb)
                referenceSum += value;
            const auto referenceMean = static_cast<float>(referenceSum / 32.0);
            for (auto& value : s.snapshot.referenceDb)
                value -= referenceMean;
            s.snapshot.interrupted = p.interrupted;
        }
        for (size_t i = 0; i < p.count; ++i)
        {
            const auto& x = p.samples[i];
            s.ring[0][s.pos] = x.inMid;
            s.ring[1][s.pos] = x.inSide;
            s.ring[2][s.pos] = x.outMid;
            s.ring[3][s.pos] = x.outSide;
            s.pos = (s.pos + 1) % fftSize;
            ++s.samples;
            if (s.sampleRateSupported && s.samples >= fftSize && (s.samples - fftSize) % hopSize == 0)
                analyze(s);
        }
        s.snapshot.frames = s.frames;
        s.snapshot.elapsedSeconds = static_cast<double>(s.samples) / sampleRate;
        s.snapshot.ready = s.sampleRateSupported && s.frames > 0 && p.refValid;
        if (s.frames != 0)
        {
            makeCurve(s, 0, s.snapshot.inputDb);
            makeCurve(s, 2, s.snapshot.outputDb);
        }
        std::lock_guard<std::mutex> lock(snapshotMutex);
        if (p.generation == generation.load(std::memory_order_acquire)
            && p.control == controlKey())
        {
            published = s.snapshot;
            publishedGeneration = p.generation;
            publishedControl = p.control;
        }
    }

    static void analyze(WorkerState& s)
    {
        double energy = 0.0;
        for (size_t i = 0; i < fftSize; ++i)
        {
            const auto index = (s.pos + i) % fftSize;
            const float m = s.ring[0][index], side = s.ring[1][index];
            energy += static_cast<double>(m * m + side * side);
            for (size_t channel = 0; channel < 4; ++channel)
                s.data[channel][i] = s.ring[channel][index];
        }
        s.snapshot.weak = energy / fftSize < 3.16e-7;
        if (s.snapshot.weak)
            return;
        std::array<std::array<double, 32>, 4> frame{};
        for (size_t channel = 0; channel < 4; ++channel)
        {
            auto& data = s.data[channel];
            std::fill(data.begin() + fftSize, data.end(), 0.0f);
            s.window.multiplyWithWindowingTable(data.data(), fftSize);
            s.fft.performRealOnlyForwardTransform(data.data(), true);
            for (int bin = 1; bin < numBins; ++bin)
            {
                const float re = data[static_cast<size_t>(2 * bin)];
                const float im = data[static_cast<size_t>(2 * bin + 1)];
                frame[channel][static_cast<size_t>(s.mapping[static_cast<size_t>(bin)])]
                    += static_cast<double>(re * re + im * im);
            }
            for (size_t band = 0; band < 32; ++band)
                if (s.counts[band] != 0)
                    s.power[channel][band] += frame[channel][band] / s.counts[band];
        }
        ++s.frames;
    }

    static void makeCurve(const WorkerState& s, size_t channel, std::array<float, 32>& curve)
    {
        double sum = 0.0;
        for (size_t band = 0; band < 32; ++band)
        {
            const double mid = std::max(1.0e-12, s.power[channel][band] / s.frames);
            const double side = std::max(1.0e-12, s.power[channel + 1][band] / s.frames);
            curve[band] = static_cast<float>(10.0 * std::log10(std::max(1.0e-12, mid + side)));
            sum += curve[band];
        }
        const float mean = static_cast<float>(sum / 32.0);
        for (auto& value : curve) value -= mean;
    }

    std::unique_ptr<Packet[]> queue;
    std::unique_ptr<WorkerState> state;
    Packet packet{};
    std::thread worker;
    std::atomic<bool> running{false}, interrupted{false};
    std::atomic<uint64_t> control{0}, generation{0}, writeIndex{0}, readIndex{0};
    uint64_t audioControl = ~uint64_t{}, audioGeneration = 0;
    std::array<float, 32> reference{};
    bool referenceValid = false, haveContext = false, dirty = false, discontinuityPending = false;
    int identity = 0;
    double sampleRate = 0;
    bool sampleRateSupported = false;
    mutable std::mutex snapshotMutex;
    Snapshot published{};
    uint64_t publishedGeneration = 0, publishedControl = 0;
};
