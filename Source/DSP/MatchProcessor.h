#pragma once

#include <JuceHeader.h>
#include <array>
#include <cmath>
#include "AudioAnalyzer.h"
#include "ProfileManager.h"

class MatchProcessor
{
private:
	// Fast, allocation-free biquad. Coefficients are calculated directly into
	// fixed storage; processSample() never creates or replaces heap objects.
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

		void setPeak(float cosine, float sine, float q, float gainDb) noexcept
		{
			const double a = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
			const double alpha = static_cast<double>(sine) / (2.0 * static_cast<double>(q));

			setNormalized(
				1.0 + alpha * a,
				-2.0 * cosine,
				1.0 - alpha * a,
				1.0 + alpha / a,
				-2.0 * cosine,
				1.0 - alpha / a);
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

		float b0 = 1.0f;
		float b1 = 0.0f;
		float b2 = 0.0f;
		float a1 = 0.0f;
		float a2 = 0.0f;
		float z1 = 0.0f;
		float z2 = 0.0f;
	};

public:
	static constexpr int numBands = AudioAnalyzer::numBands;

	MatchProcessor() = default;

	void prepare(double newSampleRate, int /*maxBlockSize*/, int /*numChannels*/)
	{
		sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;

		for (int b = 0; b < numBands; ++b)
		{
			centerFreqs[static_cast<size_t>(b)] = AudioAnalyzer::getBandCenterFrequency(b);
			const float safeFreq = juce::jlimit(10.0f, static_cast<float>(sampleRate * 0.45), centerFreqs[static_cast<size_t>(b)]);
			const double omega = 2.0 * juce::MathConstants<double>::pi * static_cast<double>(safeFreq) / sampleRate;
			bandCosOmega[static_cast<size_t>(b)] = static_cast<float>(std::cos(omega));
			bandSinOmega[static_cast<size_t>(b)] = static_cast<float>(std::sin(omega));
			smoothedMidGainDb[static_cast<size_t>(b)] = 0.0f;
			smoothedSideGainDb[static_cast<size_t>(b)] = 0.0f;
			targetMidGainDb[static_cast<size_t>(b)] = 0.0f;
			targetSideGainDb[static_cast<size_t>(b)] = 0.0f;
		}

		const double lowTiltOmega = 2.0 * juce::MathConstants<double>::pi * juce::jmin(650.0, sampleRate * 0.45) / sampleRate;
		const double highTiltOmega = 2.0 * juce::MathConstants<double>::pi * juce::jmin(1500.0, sampleRate * 0.45) / sampleRate;
		tiltLowCosOmega = static_cast<float>(std::cos(lowTiltOmega));
		tiltLowSinOmega = static_cast<float>(std::sin(lowTiltOmega));
		tiltHighCosOmega = static_cast<float>(std::cos(highTiltOmega));
		tiltHighSinOmega = static_cast<float>(std::sin(highTiltOmega));

		smoothedTiltDb.reset(sampleRate, 0.025);
		smoothedTiltDb.setCurrentAndTargetValue(0.0f);

		// Filterparametrar uppdateras i fast minne var 64:e sample.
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
		currentTiltDb = 0.0f;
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
		// Stereo Match är separat: 100 % betyder full korrigering mot
		// referensens frekvensberoende Side/Mid-förhållande.
		const float stereoScale = juce::jlimit(0.0f, 1.0f, stereoMatchPct * 0.01f);

		for (int b = 0; b < numBands; ++b)
		{
			const size_t idx = static_cast<size_t>(b);
			float targetM = 0.0f;
			float targetS = 0.0f;

			if (learnedProfile.isValid)
			{
				// Match Amount styr endast den tonala Mid-matchningen.
				if (matchScale > 0.0001f)
				{
					const float rawDiffM = targetProfile.targetMidDb[idx] - learnedProfile.midDb[idx];
					targetM = juce::jlimit(-9.0f, 9.0f, rawDiffM * 0.75f) * matchScale;
				}

				// Jämför Side/Mid-energiförhållandet i samma frekvensband.
				// Om materialet är bredare än referensen blir skillnaden negativ
				// och Side dämpas. Om referensen är bredare blir den positiv.
				const float learnedWidthDb = juce::jlimit(
					-36.0f, 6.0f, learnedProfile.sideDb[idx] - learnedProfile.midDb[idx]);
				const float targetWidthDb = juce::jlimit(
					-36.0f, 6.0f, targetProfile.targetSideDb[idx] - targetProfile.targetMidDb[idx]);
				const float widthDifferenceDb = targetWidthDb - learnedWidthDb;

				// Förstärk inte ett band där Learn i praktiken inte hittade
				// någon Side-information. En helt mono källa kan inte breddas
				// genom att förstärka en Side-signal som inte finns.
				constexpr float minimumSideLevelForBoostDb = -60.0f;
				const bool hasSideInformation =
					learnedProfile.sideDb[idx] >= minimumSideLevelForBoostDb;
				const float safeWidthDifferenceDb =
					(widthDifferenceDb > 0.0f && !hasSideInformation)
						? 0.0f
						: widthDifferenceDb;

				// Begränsad korrigering per band; Stereo Match skalar den
				// linjärt från 0 till 100 procent.
				targetS = juce::jlimit(-6.0f, 6.0f, safeWidthDifferenceDb * 0.65f) * stereoScale;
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

			float mid = 0.5f * (l + r);
			float side = right != nullptr ? 0.5f * (l - r) : 0.0f;

			for (int b = 0; b < numBands; ++b)
			{
				const size_t idx = static_cast<size_t>(b);
				if (std::abs(smoothedMidGainDb[idx]) > 0.02f)
					mid = midFilters[idx].processSample(mid);

				if (right != nullptr && std::abs(smoothedSideGainDb[idx]) > 0.02f)
					side = sideFilters[idx].processSample(side);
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
	}

private:
	void updateAllFilters(bool immediate) noexcept
	{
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

			// Uppdatera även när gain går mot 0 dB. Annars kan ett filter
			// behålla gamla koefficienter efter att korrigeringen stängts av.
			midFilters[idx].setPeak(bandCosOmega[idx], bandSinOmega[idx], bandQ, smoothedMidGainDb[idx]);
			sideFilters[idx].setPeak(bandCosOmega[idx], bandSinOmega[idx], bandQ, smoothedSideGainDb[idx]);
		}

		currentTiltDb = immediate ? smoothedTiltDb.getTargetValue() : smoothedTiltDb.skip(64);
		if (std::abs(currentTiltDb) > 0.02f)
		{
			const float halfTilt = currentTiltDb * 0.5f;
			tiltLowMid.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
			tiltHighMid.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
			tiltLowSide.setLowShelf(tiltLowCosOmega, tiltLowSinOmega, 0.707f, -halfTilt);
			tiltHighSide.setHighShelf(tiltHighCosOmega, tiltHighSinOmega, 0.707f, halfTilt);
		}
	}

	double sampleRate = 44100.0;
	int samplesUntilUpdate = 0;
	float coeffSmoothingAlpha = 0.18f;
	float currentTiltDb = 0.0f;

	std::array<float, numBands> centerFreqs{};
	std::array<float, numBands> bandCosOmega{};
	std::array<float, numBands> bandSinOmega{};
	float tiltLowCosOmega = 0.0f;
	float tiltLowSinOmega = 0.0f;
	float tiltHighCosOmega = 0.0f;
	float tiltHighSinOmega = 0.0f;
	std::array<float, numBands> targetMidGainDb{};
	std::array<float, numBands> targetSideGainDb{};
	std::array<float, numBands> smoothedMidGainDb{};
	std::array<float, numBands> smoothedSideGainDb{};

	std::array<Biquad, numBands> midFilters;
	std::array<Biquad, numBands> sideFilters;

	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedTiltDb;
	Biquad tiltLowMid;
	Biquad tiltHighMid;
	Biquad tiltLowSide;
	Biquad tiltHighSide;
};
