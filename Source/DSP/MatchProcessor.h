#pragma once

#include <JuceHeader.h>
#include <array>
#include <cmath>
#include <utility>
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

		buildSideResponseInverse();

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

		std::array<float, numBands> desiredSideResponseDb{};

		for (int b = 0; b < numBands; ++b)
		{
			const size_t idx = static_cast<size_t>(b);
			float targetM = 0.0f;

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
				desiredSideResponseDb[idx] =
					juce::jlimit(-6.0f, 6.0f, safeWidthDifferenceDb * 0.65f) * stereoScale;
			}

			targetMidGainDb[idx] = targetM;
		}

		// Peaking-filtren överlappar. Lös därför ut filtergain så att den
		// sammanlagda responsen vid bandcentrumen följer önskad kurva.
		for (int filterBand = 0; filterBand < numBands; ++filterBand)
		{
			float filterGainDb = 0.0f;
			for (int responseBand = 0; responseBand < numBands; ++responseBand)
				filterGainDb += sideResponseInverse[static_cast<size_t>(filterBand)][static_cast<size_t>(responseBand)]
					* desiredSideResponseDb[static_cast<size_t>(responseBand)];

			targetSideGainDb[static_cast<size_t>(filterBand)] =
				juce::jlimit(-6.0f, 6.0f, filterGainDb);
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
	static float getPeakResponseDb(float filterCos, float filterSin,
		float evaluationCos, float evaluationSin, float q) noexcept
	{
		const double a = std::pow(10.0, 1.0 / 40.0); // 1 dB test peak
		const double alpha = static_cast<double>(filterSin) / (2.0 * static_cast<double>(q));
		const double a0 = 1.0 + alpha / a;
		const double b0 = (1.0 + alpha * a) / a0;
		const double b1 = (-2.0 * filterCos) / a0;
		const double b2 = (1.0 - alpha * a) / a0;
		const double a1 = (-2.0 * filterCos) / a0;
		const double a2 = (1.0 - alpha / a) / a0;

		const double nr = b0 + b1 * evaluationCos + b2 * (evaluationCos * evaluationCos - evaluationSin * evaluationSin);
		const double ni = -b1 * evaluationSin - 2.0 * b2 * evaluationCos * evaluationSin;
		const double dr = 1.0 + a1 * evaluationCos + a2 * (evaluationCos * evaluationCos - evaluationSin * evaluationSin);
		const double di = -a1 * evaluationSin - 2.0 * a2 * evaluationCos * evaluationSin;
		const double numeratorPower = nr * nr + ni * ni;
		const double denominatorPower = dr * dr + di * di;
		return static_cast<float>(10.0 * std::log10(
			juce::jmax(1.0e-12, numeratorPower / juce::jmax(1.0e-12, denominatorPower))));
	}

	void buildSideResponseInverse() noexcept
	{
		constexpr float bandQ = 3.6f;
		constexpr double regularization = 0.015;
		std::array<std::array<double, numBands * 2>, numBands> augmented{};

		// A[row][column] beskriver hur mycket ett filters gain påverkar
		// nivån vid respektive bandcentrum. Diagonalen regulariseras lätt
		// för stabil inversion om två närliggande band överlappar kraftigt.
		for (int row = 0; row < numBands; ++row)
		{
			const float evalFreq = juce::jlimit(
				10.0f, static_cast<float>(sampleRate * 0.45), centerFreqs[static_cast<size_t>(row)]);
			const double evalOmega = 2.0 * juce::MathConstants<double>::pi
				* static_cast<double>(evalFreq) / sampleRate;
			const float evalCos = static_cast<float>(std::cos(evalOmega));
			const float evalSin = static_cast<float>(std::sin(evalOmega));

			for (int column = 0; column < numBands; ++column)
			{
				const size_t col = static_cast<size_t>(column);
				const float response = getPeakResponseDb(
					bandCosOmega[col], bandSinOmega[col], evalCos, evalSin, bandQ);
				augmented[static_cast<size_t>(row)][col] =
					static_cast<double>(response) + (row == column ? regularization : 0.0);
				augmented[static_cast<size_t>(row)][static_cast<size_t>(numBands + column)] =
					(row == column ? 1.0 : 0.0);
			}
		}

		// Gauss-Jordan med partiell pivotering. Körs endast i prepare(),
		// aldrig i audio-processorn.
		for (int pivot = 0; pivot < numBands; ++pivot)
		{
			int bestRow = pivot;
			double bestMagnitude = std::abs(
				augmented[static_cast<size_t>(pivot)][static_cast<size_t>(pivot)]);
			for (int row = pivot + 1; row < numBands; ++row)
			{
				const double candidate = std::abs(
					augmented[static_cast<size_t>(row)][static_cast<size_t>(pivot)]);
				if (candidate > bestMagnitude)
				{
					bestMagnitude = candidate;
					bestRow = row;
				}
			}

			if (bestRow != pivot)
				std::swap(augmented[static_cast<size_t>(pivot)], augmented[static_cast<size_t>(bestRow)]);

			const double divisor = augmented[static_cast<size_t>(pivot)][static_cast<size_t>(pivot)];
			if (std::abs(divisor) < 1.0e-10)
			{
				for (int i = 0; i < numBands; ++i)
					for (int j = 0; j < numBands; ++j)
						sideResponseInverse[static_cast<size_t>(i)][static_cast<size_t>(j)] =
							(i == j ? 1.0f : 0.0f);
				return;
			}

			for (int column = 0; column < numBands * 2; ++column)
				augmented[static_cast<size_t>(pivot)][static_cast<size_t>(column)] /= divisor;

			for (int row = 0; row < numBands; ++row)
			{
				if (row == pivot)
					continue;
				const double factor = augmented[static_cast<size_t>(row)][static_cast<size_t>(pivot)];
				for (int column = 0; column < numBands * 2; ++column)
					augmented[static_cast<size_t>(row)][static_cast<size_t>(column)] -=
						factor * augmented[static_cast<size_t>(pivot)][static_cast<size_t>(column)];
			}
		}

		for (int row = 0; row < numBands; ++row)
			for (int column = 0; column < numBands; ++column)
				sideResponseInverse[static_cast<size_t>(row)][static_cast<size_t>(column)] =
					static_cast<float>(augmented[static_cast<size_t>(row)][static_cast<size_t>(numBands + column)]);
	}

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
	std::array<std::array<float, numBands>, numBands> sideResponseInverse{};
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
