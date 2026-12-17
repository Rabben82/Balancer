#pragma once

#include <JuceHeader.h>
#include "AudioAnalyzer.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <utility>
#include <cmath>
#include <memory>
#include <vector>

// Offline, file-based profile analysis. Call analyzeFiles() from a worker thread,
// never from the audio callback or the message thread.
class ProfileAnalyzer
{
public:
    static constexpr int numBands = AudioAnalyzer::numBands;
    // Offline analysis uses a larger FFT than real-time Learn. The 4096-sample
    // real-time window is too coarse to populate every one of the 32 low-to-high
    // logarithmic bands. A 32768-sample window provides sufficient resolution
    // for common sample rates while remaining practical for background analysis.
    static constexpr int fftOrder = AudioAnalyzer::fftOrder + 3;
    static constexpr int fftSize = 1 << fftOrder;
    static constexpr int hopSize = fftSize / 2;
    static constexpr int numBins = AudioAnalyzer::numBins;

    struct TrackResult
    {
        juce::String fileName;
        std::array<float, numBands> midDb{};
        std::array<float, numBands> widthDb{}; // Side-to-Mid energy ratio in dB.
        int analyzedFrames = 0;
        bool isValid = false;
        juce::String error;
    };

    struct ProfileResult
    {
        std::array<float, numBands> midDb{};
        std::array<float, numBands> sideDb{};
        std::vector<TrackResult> tracks;
        std::vector<juce::String> errors;
        bool isValid = false;
        bool wasCancelled = false;
    };

    // Each file is analyzed independently. The final median gives every track
    // equal weight, regardless of duration or loudness.
    static ProfileResult analyzeFiles(const juce::Array<juce::File>& files,
        std::atomic<bool>* cancelRequested = nullptr,
        std::atomic<float>* progress = nullptr)
    {
        ProfileResult result;
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();

        std::vector<TrackResult> validTracks;
        validTracks.reserve(static_cast<size_t>(files.size()));

        for (int fileIndex = 0; fileIndex < files.size(); ++fileIndex)
        {
            if (cancelRequested != nullptr && cancelRequested->load(std::memory_order_acquire))
            {
                result.wasCancelled = true;
                return result;
            }

            const auto& file = files.getReference(fileIndex);
            auto track = analyzeFile(file, formats, cancelRequested, progress,
                static_cast<float>(fileIndex) / static_cast<float>(juce::jmax(1, files.size())),
                1.0f / static_cast<float>(juce::jmax(1, files.size())));
            if (track.isValid)
                validTracks.push_back(track);
            else
                result.errors.push_back(file.getFileName() + ": " + track.error);

            result.tracks.push_back(std::move(track));
            if (progress != nullptr)
                progress->store(static_cast<float>(fileIndex + 1) / static_cast<float>(juce::jmax(1, files.size())), std::memory_order_release);
        }

        if (cancelRequested != nullptr && cancelRequested->load(std::memory_order_acquire))
        {
            result.wasCancelled = true;
            return result;
        }

        if (validTracks.size() < 2)
        {
            result.errors.push_back("At least two valid reference tracks are required.");
            return result;
        }

        for (int band = 0; band < numBands; ++band)
        {
            std::vector<float> midValues;
            std::vector<float> widthValues;
            midValues.reserve(validTracks.size());
            widthValues.reserve(validTracks.size());

            for (const auto& track : validTracks)
            {
                midValues.push_back(track.midDb[static_cast<size_t>(band)]);
                widthValues.push_back(track.widthDb[static_cast<size_t>(band)]);
            }

            const float medianMid = median(std::move(midValues));
            const float medianWidth = median(std::move(widthValues));

            result.midDb[static_cast<size_t>(band)] = medianMid;
            // ProfileManager/MatchProcessor use Side values on the same
            // normalized Mid reference, so reconstruct Side from Mid + width.
            result.sideDb[static_cast<size_t>(band)] = medianMid + medianWidth;
        }

        result.isValid = true;
        if (progress != nullptr)
            progress->store(1.0f, std::memory_order_release);
        return result;
    }

private:
    struct TrackAccumulator
    {
        std::array<double, numBands> midPower{};
        std::array<double, numBands> sidePower{};
        int frames = 0;
    };

    static float median(std::vector<float> values)
    {
        const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
        std::nth_element(values.begin(), middle, values.end());

        if ((values.size() & 1u) != 0u)
            return *middle;

        const float upper = *middle;
        const auto lower = std::max_element(values.begin(), middle);
        return (*lower + upper) * 0.5f;
    }

    static TrackResult analyzeFile(const juce::File& file,
        juce::AudioFormatManager& formats,
        std::atomic<bool>* cancelRequested,
        std::atomic<float>* progress,
        float progressBase,
        float progressSpan)
    {
        TrackResult result;
        result.fileName = file.getFileName();

        if (!file.existsAsFile())
        {
            result.error = "File does not exist.";
            return result;
        }

        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(file));
        if (reader == nullptr)
        {
            result.error = "Unsupported or unreadable audio format.";
            return result;
        }

        if (reader->numChannels < 1 || reader->lengthInSamples < fftSize)
        {
            result.error = "Audio must contain at least one channel and 4096 samples.";
            return result;
        }

        if (reader->sampleRate < 40000.0)
        {
            result.error = "Sample rates below 40 kHz are not supported for this profile analysis.";
            return result;
        }

        const int channelsToRead = reader->numChannels > 1 ? 2 : 1;
        juce::AudioBuffer<float> frameBuffer(channelsToRead, fftSize);
        juce::dsp::FFT fft(fftOrder);
        juce::dsp::WindowingFunction<float> window(
            fftSize, juce::dsp::WindowingFunction<float>::hann, false);

        std::array<float, fftSize * 2> fftMid{};
        std::array<float, fftSize * 2> fftSide{};
        std::array<int, numBins> binToBand{};
        std::array<int, numBands> bandBinCount{};
        std::array<float, numBands> bandCenters{};

        for (int band = 0; band < numBands; ++band)
            bandCenters[static_cast<size_t>(band)] =
                AudioAnalyzer::getBandCenterFrequency(band);

        const double binWidth = reader->sampleRate / static_cast<double>(fftSize);
        for (int bin = 1; bin < numBins; ++bin)
        {
            const float frequency = static_cast<float>(bin * binWidth);
            int bestBand = 0;
            float bestDistance = std::abs(std::log2(
                juce::jmax(1.0f, frequency) / bandCenters[0]));

            for (int band = 1; band < numBands; ++band)
            {
                const float distance = std::abs(std::log2(
                    juce::jmax(1.0f, frequency) / bandCenters[static_cast<size_t>(band)]));
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    bestBand = band;
                }
            }

            binToBand[static_cast<size_t>(bin)] = bestBand;
            ++bandBinCount[static_cast<size_t>(bestBand)];
        }

        for (int band = 0; band < numBands; ++band)
        {
            if (bandBinCount[static_cast<size_t>(band)] == 0)
            {
                result.error = "The file sample rate does not provide enough frequency resolution.";
                return result;
            }
        }

        TrackAccumulator accumulator;
        const int64 totalSamples = reader->lengthInSamples;

        // Analyze the complete file with 50% overlapping Hann windows.
        // Silent windows are ignored, matching the real-time Learn analyzer.
        for (int64 startSample = 0;
            startSample + fftSize <= totalSamples;
            startSample += hopSize)
        {
            if (cancelRequested != nullptr && cancelRequested->load(std::memory_order_acquire))
            {
                result.error = "Analysis cancelled.";
                return result;
            }

            if (progress != nullptr)
            {
                const float fileProgress = static_cast<float>(startSample) /
                    static_cast<float>(juce::jmax<int64>(1, totalSamples));
                progress->store(progressBase + progressSpan * fileProgress, std::memory_order_release);
            }

            frameBuffer.clear();
            if (!reader->read(&frameBuffer, 0, fftSize, startSample, true,
                channelsToRead > 1))
            {
                result.error = "Could not read audio data.";
                return result;
            }

            const float* left = frameBuffer.getReadPointer(0);
            const float* right = channelsToRead > 1
                ? frameBuffer.getReadPointer(1) : left;

            double frameMeanSquare = 0.0;
            for (int sample = 0; sample < fftSize; ++sample)
            {
                const float mid = 0.5f * (left[sample] + right[sample]);
                const float side = 0.5f * (left[sample] - right[sample]);
                fftMid[static_cast<size_t>(sample)] = mid;
                fftSide[static_cast<size_t>(sample)] = side;
                frameMeanSquare += static_cast<double>(mid * mid + side * side);
            }

            frameMeanSquare /= static_cast<double>(fftSize);
            if (frameMeanSquare < 3.16e-7)
                continue;

            std::fill(fftMid.begin() + fftSize, fftMid.end(), 0.0f);
            std::fill(fftSide.begin() + fftSize, fftSide.end(), 0.0f);
            window.multiplyWithWindowingTable(fftMid.data(), fftSize);
            window.multiplyWithWindowingTable(fftSide.data(), fftSize);
            fft.performRealOnlyForwardTransform(fftMid.data(), true);
            fft.performRealOnlyForwardTransform(fftSide.data(), true);

            std::array<double, numBands> frameMidPower{};
            std::array<double, numBands> frameSidePower{};

            for (int bin = 1; bin < numBins; ++bin)
            {
                const auto band = static_cast<size_t>(binToBand[static_cast<size_t>(bin)]);
                const float midReal = fftMid[static_cast<size_t>(2 * bin)];
                const float midImag = fftMid[static_cast<size_t>(2 * bin + 1)];
                const float sideReal = fftSide[static_cast<size_t>(2 * bin)];
                const float sideImag = fftSide[static_cast<size_t>(2 * bin + 1)];

                frameMidPower[band] += static_cast<double>(
                    midReal * midReal + midImag * midImag);
                frameSidePower[band] += static_cast<double>(
                    sideReal * sideReal + sideImag * sideImag);
            }

            for (int band = 0; band < numBands; ++band)
            {
                const auto index = static_cast<size_t>(band);
                const double binNorm = 1.0 / static_cast<double>(bandBinCount[index]);
                accumulator.midPower[index] += frameMidPower[index] * binNorm;
                accumulator.sidePower[index] += frameSidePower[index] * binNorm;
            }

            ++accumulator.frames;
        }

        if (accumulator.frames == 0)
        {
            result.error = "No usable audio frames were found (the file may be silent).";
            return result;
        }

        double midDbSum = 0.0;
        std::array<float, numBands> rawMidDb{};
        std::array<float, numBands> rawWidthDb{};

        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            const double midPower = juce::jmax(1.0e-12,
                accumulator.midPower[index] / static_cast<double>(accumulator.frames));
            const double sidePower = juce::jmax(1.0e-12,
                accumulator.sidePower[index] / static_cast<double>(accumulator.frames));

            rawMidDb[index] = static_cast<float>(10.0 * std::log10(midPower));
            rawWidthDb[index] = juce::jlimit(-60.0f, 18.0f,
                static_cast<float>(10.0 * std::log10(sidePower / midPower)));
            midDbSum += rawMidDb[index];
        }

        const float midMeanDb = static_cast<float>(midDbSum / static_cast<double>(numBands));
        for (int band = 0; band < numBands; ++band)
        {
            const auto index = static_cast<size_t>(band);
            result.midDb[index] = rawMidDb[index] - midMeanDb;
            result.widthDb[index] = rawWidthDb[index];
        }

        result.analyzedFrames = accumulator.frames;
        result.isValid = true;
        return result;
    }
};
