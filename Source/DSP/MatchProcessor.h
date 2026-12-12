#pragma once

#include <JuceHeader.h>
#include <array>
#include <cmath>
#include "AudioAnalyzer.h"
#include "ProfileManager.h"

class MatchProcessor
{
public:
	static constexpr int numBands = AudioAnalyzer::numBands;

	MatchProcessor() = default;

	void prepare(double newSampleRate, int /*maxBlockSize*/, int /*numChannels*/)
	{
		sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;

		for (int b = 0; b < numBands; ++b)
		{
			centerFreqs[static_cast<size_t>(b)] = AudioAnalyzer::getBandCenterFrequency(b);
			smoothedMidGainDb[static_cast<size_t>(b)] = 0.0f;
			smoothedSideGainDb[static_cast<size_t>(b)] = 0.0f;
		}

		smoothedTiltDb.reset(sampleRate, 0.025);
		smoothedTiltDb.setCurrentAndTargetValue(0.0f);

		// Koefficient-uppdatering var 64:e sample (~1.4 ms vid 44.1 kHz) för klickfri, CPU-snål EQ
		coeffSmoothingAlpha = 0.18f;

		reset();
		updateAllFilters(true);
	}

	void reset()
	{
		for (int b = 0; b < numBands; ++b)
		{
			midFilters[static_cast<size_t>(b)].reset();
			sideFilters[static_cast<size_t>(b)].reset();
			smoothedMidGainDb[static_cast<size_t>(b)] = 0.0f;
			smoothedSideGainDb[static_cast<size_t>(b)] = 0.0f;
		}
		tiltLowMid.reset();
		tiltHighMid.reset();
		tiltLowSide.reset();
		tiltHighSide.reset();
		samplesUntilUpdate = 0;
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
		const float stereoScale = juce::jlimit(0.0f, 1.0f, stereoMatchPct * 0.01f) * matchScale;

		// 1. Beräkna målgain (dB) per band om vi har en inlärd profil
		for (int b = 0; b < numBands; ++b)
		{
			const size_t idx = static_cast<size_t>(b);
			float targetM = 0.0f;
			float targetS = 0.0f;

			if (learnedProfile.isValid && matchScale > 0.0001f)
			{
				// Skillnad = Målprofil - Upptäckt profil
				const float rawDiffM = targetProfile.targetMidDb[idx] - learnedProfile.midDb[idx];
				const float rawDiffS = targetProfile.targetSideDb[idx] - learnedProfile.sideDb[idx];

				// Mjuk komprimering av extrema spikar och begränsning till +/- 9 dB för musikalisk EQ
				targetM = juce::jlimit(-9.0f, 9.0f, rawDiffM * 0.75f) * matchScale;
				targetS = juce::jlimit(-9.0f, 9.0f, rawDiffS * 0.75f) * stereoScale;
			}

			targetMidGainDb[idx] = targetM;
			targetSideGainDb[idx] = targetS;
		}

		smoothedTiltDb.setTargetValue(juce::jlimit(-6.0f, 6.0f, tiltDb));

		float* left = buffer.getWritePointer(0);
		float* right = numChannels > 1 ? buffer.getWritePointer(1) : nullptr;

		for (int i = 0; i < numSamples; ++i)
		{
			if (--samplesUntilUpdate <= 0)
			{
				samplesUntilUpdate = 64;
				updateAllFilters(false);
			}

			const float l = left[i];
			const float r = right != nullptr ? right[i] : l;

			// Koda till Mid / Side
			float mid = 0.5f * (l + r);
			float side = right != nullptr ? 0.5f * (l - r) : 0.0f;

			// Kör 32-bands Match EQ på Mid (och Side om stereo)
			for (int b = 0; b < numBands; ++b)
			{
				const size_t idx = static_cast<size_t>(b);
				if (std::abs(smoothedMidGainDb[idx]) > 0.02f)
					mid = midFilters[idx].processSample(mid);

				if (right != nullptr && std::abs(smoothedSideGainDb[idx]) > 0.02f)
					side = sideFilters[idx].processSample(side);
			}

			// Applicera Tilt EQ (Shelf-par runt 1 kHz)
			if (std::abs(currentTiltDb) > 0.02f)
			{
				mid = tiltHighMid.processSample(tiltLowMid.processSample(mid));
				if (right != nullptr)
					side = tiltHighSide.processSample(tiltLowSide.processSample(side));
			}

			// Avkoda tillbaka till L / R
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
	}

private:
	void updateAllFilters(bool immediate)
	{
		// Q = 3.6 ger en mjuk överlappning mellan 1/3-oktavsband utan kamfilter-artefakter
		constexpr float bandQ = 3.6f;

		for (int b = 0; b < numBands; ++b)
		{
			const size_t idx = static_cast<size_t>(b);

			if (immediate)
			{
				smoothedMidGainDb[idx] = targetMidGainDb[idx];
				smoothedSideGainDb[idx] = targetSideGainDb[idx];
			}
			else
			{
				smoothedMidGainDb[idx] += coeffSmoothingAlpha * (targetMidGainDb[idx] - smoothedMidGainDb[idx]);
				smoothedSideGainDb[idx] += coeffSmoothingAlpha * (targetSideGainDb[idx] - smoothedSideGainDb[idx]);
			}

			const float freq = juce::jmin(centerFreqs[idx], static_cast<float>(sampleRate * 0.45));

			if (std::abs(smoothedMidGainDb[idx]) > 0.02f)
			{
				auto coeffsM = juce::dsp::IIR::Coefficients<float>::makePeakFilter(
					sampleRate, freq, bandQ, juce::Decibels::decibelsToGain(smoothedMidGainDb[idx]));
				midFilters[idx].coefficients = coeffsM;
			}

			if (std::abs(smoothedSideGainDb[idx]) > 0.02f)
			{
				auto coeffsS = juce::dsp::IIR::Coefficients<float>::makePeakFilter(
					sampleRate, freq, bandQ, juce::Decibels::decibelsToGain(smoothedSideGainDb[idx]));
				sideFilters[idx].coefficients = coeffsS;
			}
		}

		// Uppdatera Tilt-filter (balanserad low-shelf + high-shelf runt 1000 Hz)
		currentTiltDb = immediate ? smoothedTiltDb.getTargetValue() : smoothedTiltDb.skip(64);
		if (std::abs(currentTiltDb) > 0.02f)
		{
			const float halfTilt = currentTiltDb * 0.5f;
			auto lowCoeffs = juce::dsp::IIR::Coefficients<float>::makeLowShelf(
				sampleRate, 650.0f, 0.707f, juce::Decibels::decibelsToGain(-halfTilt));
			auto highCoeffs = juce::dsp::IIR::Coefficients<float>::makeHighShelf(
				sampleRate, 1500.0f, 0.707f, juce::Decibels::decibelsToGain(halfTilt));

			tiltLowMid.coefficients = lowCoeffs;
			tiltHighMid.coefficients = highCoeffs;
			tiltLowSide.coefficients = lowCoeffs;
			tiltHighSide.coefficients = highCoeffs;
		}
	}

	double sampleRate = 44100.0;
	int samplesUntilUpdate = 0;
	float coeffSmoothingAlpha = 0.18f;
	float currentTiltDb = 0.0f;

	std::array<float, numBands> centerFreqs{};
	std::array<float, numBands> targetMidGainDb{};
	std::array<float, numBands> targetSideGainDb{};
	std::array<float, numBands> smoothedMidGainDb{};
	std::array<float, numBands> smoothedSideGainDb{};

	std::array<juce::dsp::IIR::Filter<float>, numBands> midFilters;
	std::array<juce::dsp::IIR::Filter<float>, numBands> sideFilters;

	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedTiltDb;
	juce::dsp::IIR::Filter<float> tiltLowMid;
	juce::dsp::IIR::Filter<float> tiltHighMid;
	juce::dsp::IIR::Filter<float> tiltLowSide;
	juce::dsp::IIR::Filter<float> tiltHighSide;
};