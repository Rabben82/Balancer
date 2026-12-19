#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cmath>

class AudioAnalyzer
{
public:
	enum class LearnResult : int { Idle = 0, Listening = 1, Succeeded = 2, FailedNoSignal = 3 };

	static constexpr int fftOrder = 15;                  // 2^15 = 32768 samples
	static constexpr int fftSize = 1 << fftOrder;       // 32768
	static constexpr int hopSize = fftSize / 2;         // 16384 (50% överlappning)
	static constexpr int numBins = fftSize / 2;         // 16384
	static constexpr int numBands = 32;                  // 32 logaritmiska 1/3-oktavsband (20 Hz - 20 kHz)

	struct SpectralProfile
	{
		std::array<float, numBands> stereoDb{};
		std::array<float, numBands> widthDb{};
		bool isValid = false;
	};

	AudioAnalyzer()
		: fft(fftOrder),
		window(fftSize, juce::dsp::WindowingFunction<float>::hann, false)
	{
		computeBandCenterFrequencies();
	}

	void prepare(double newSampleRate, int /*maxBlockSize*/, int /*numChannels*/)
	{
		sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;
		totalTargetSamples = static_cast<int>(sampleRate * 5.0); // 5.0 sekunder analys
		computeBinToBandMapping();
		reset();
	}

	void reset()
	{
		state.store(static_cast<int>(State::Idle), std::memory_order_relaxed);
		progress.store(0.0f, std::memory_order_relaxed);
		startRequested.store(false, std::memory_order_relaxed);
		// Reset only transient analysis state. A completed Learn profile belongs
		// to the plugin instance and must survive host deactivate/activate cycles.
		// profileReady and completedProfile are intentionally preserved here.
		learnResult.store(static_cast<int>(LearnResult::Idle), std::memory_order_relaxed);

		ringMid.fill(0.0f);
		ringSide.fill(0.0f);
		writePos = 0;
		samplesSinceLastHop = 0;
		collectedSamples = 0;
		analyzedFrames = 0;

		accumMidPower.fill(0.0);
		accumSidePower.fill(0.0);
	}

	void startLearn() noexcept
	{
		// UI-tråden begär en ny analys. Alla analysbuffertar nollställs sedan
		// av process()-tråden, som ensam äger dem.
		progress.store(0.0f, std::memory_order_relaxed);
		// Behåll en tidigare giltig profil tills en ny Learn har lyckats.
		learnResult.store(static_cast<int>(LearnResult::Listening), std::memory_order_release);
		startRequested.store(true, std::memory_order_release);
		state.store(static_cast<int>(State::Listening), std::memory_order_release);
	}

	void stopLearn() noexcept
	{
		if (isLearning())
		{
			// Ta även bort en startbegäran som ännu inte hunnit behandlas av audio-tråden.
			startRequested.store(false, std::memory_order_release);
			state.store(static_cast<int>(State::Idle), std::memory_order_release);
			learnResult.store(static_cast<int>(LearnResult::Idle), std::memory_order_release);
			progress.store(0.0f, std::memory_order_relaxed);
		}
	}

	void process(const juce::AudioBuffer<float>& buffer)
	{
		// Audio-tråden är ensam ägare till ringbuffertar och ackumulatorer.
		// Startbegäran från UI appliceras säkert vid blockgränsen.
		if (startRequested.exchange(false, std::memory_order_acq_rel)
			&& isLearning())
		{
			ringMid.fill(0.0f);
			ringSide.fill(0.0f);
			writePos = 0;
			samplesSinceLastHop = 0;
			collectedSamples = 0;
			analyzedFrames = 0;
			accumMidPower.fill(0.0);
			accumSidePower.fill(0.0);
		}

		if (state.load(std::memory_order_acquire) != static_cast<int>(State::Listening))
			return;

		const int numChannels = buffer.getNumChannels();
		const int numSamples = buffer.getNumSamples();
		if (numChannels == 0 || numSamples == 0)
			return;

		const float* left = buffer.getReadPointer(0);
		const float* right = numChannels > 1 ? buffer.getReadPointer(1) : left;

		for (int i = 0; i < numSamples; ++i)
		{
			const float l = left[i];
			const float r = right[i];

			// Konvertera L/R till Mid/Side
			const float mid = 0.5f * (l + r);
			const float side = 0.5f * (l - r);

			ringMid[static_cast<size_t>(writePos)] = mid;
			ringSide[static_cast<size_t>(writePos)] = side;

			writePos = (writePos + 1) & (fftSize - 1);
			++samplesSinceLastHop;
			++collectedSamples;

			if (samplesSinceLastHop >= hopSize)
			{
				samplesSinceLastHop = 0;
				// Vänta tills hela FFT-fönstret innehåller nytt ljud; annars
				// skulle första analysen till hälften bestå av nollor.
				if (collectedSamples >= fftSize)
					analyzeCurrentFrame();
			}

			if (collectedSamples >= totalTargetSamples)
			{
				finalizeProfile();
				return;
			}
		}

		const float p = juce::jlimit(0.0f, 1.0f,
			static_cast<float>(collectedSamples) / static_cast<float>(juce::jmax(1, totalTargetSamples)));
		progress.store(p, std::memory_order_relaxed);
	}

	bool isLearning() const noexcept
	{
		return state.load(std::memory_order_acquire) == static_cast<int>(State::Listening);
	}

	bool hasLearnedProfile() const noexcept
	{
		return profileReady.load(std::memory_order_acquire);
	}

	float getLearnProgress() const noexcept
	{
		return progress.load(std::memory_order_relaxed);
	}

	LearnResult getLearnResult() const noexcept
	{
		return static_cast<LearnResult>(learnResult.load(std::memory_order_acquire));
	}

	void clearLearnResult() noexcept
	{
		learnResult.store(static_cast<int>(LearnResult::Idle), std::memory_order_release);
	}

	// Hämtar den färdiginlärda profilen (används av MatchProcessor i Steg 3)
	SpectralProfile getLearnedProfile() const noexcept
	{
		if (!profileReady.load(std::memory_order_acquire))
			return {};
		return completedProfile;
	}

	// Snapshot used by host-state serialization. Atomic values avoid racing
	// the audio thread if the host requests a save as Learn finishes.
	SpectralProfile getLearnedProfileForState() const noexcept
	{
		SpectralProfile snapshot;
		if (!profileReady.load(std::memory_order_acquire))
			return snapshot;

		for (;;)
		{
			const auto versionBefore = persistedVersion.load(std::memory_order_acquire);
			if ((versionBefore & 1u) != 0u)
				continue;

			for (int b = 0; b < numBands; ++b)
			{
				const auto index = static_cast<size_t>(b);
				snapshot.stereoDb[index] = persistedStereoDb[index].load(std::memory_order_relaxed);
				snapshot.widthDb[index] = persistedWidthDb[index].load(std::memory_order_relaxed);
			}

			const auto versionAfter = persistedVersion.load(std::memory_order_acquire);
			if (versionBefore == versionAfter)
				break;
		}
		snapshot.isValid = true;
		return snapshot;
	}

	void restoreLearnedProfile(const SpectralProfile& profile) noexcept
	{
		if (!profile.isValid)
		{
			profileReady.store(false, std::memory_order_release);
			return;
		}

		completedProfile = profile;
		persistedVersion.fetch_add(1u, std::memory_order_acq_rel);
		for (int b = 0; b < numBands; ++b)
		{
			const auto index = static_cast<size_t>(b);
			persistedStereoDb[index].store(profile.stereoDb[index], std::memory_order_relaxed);
			persistedWidthDb[index].store(profile.widthDb[index], std::memory_order_relaxed);
		}
		persistedVersion.fetch_add(1u, std::memory_order_release);
		profileReady.store(true, std::memory_order_release);
		learnResult.store(static_cast<int>(LearnResult::Succeeded), std::memory_order_release);
		state.store(static_cast<int>(State::Learned), std::memory_order_release);
		progress.store(1.0f, std::memory_order_relaxed);
	}

	static float getBandCenterFrequency(int bandIndex) noexcept
	{
		// ISO-liknande logaritmisk fördelning från 25 Hz till 18 kHz över 32 band
		const float minHz = 25.0f;
		const float maxHz = 18000.0f;
		const float t = static_cast<float>(bandIndex) / static_cast<float>(numBands - 1);
		return minHz * std::pow(maxHz / minHz, t);
	}

private:
	enum class State : int { Idle = 0, Listening = 1, Learned = 2 };

	void computeBandCenterFrequencies()
	{
		for (int b = 0; b < numBands; ++b)
			bandCenterFreqs[static_cast<size_t>(b)] = getBandCenterFrequency(b);
	}

	void computeBinToBandMapping()
	{
		const double binWidth = sampleRate / static_cast<double>(fftSize);

		for (int k = 1; k < numBins; ++k)
		{
			const float freq = static_cast<float>(k * binWidth);
			int bestBand = 0;
			float bestDist = std::abs(std::log2(juce::jmax(1.0f, freq) / bandCenterFreqs[0]));

			for (int b = 1; b < numBands; ++b)
			{
				const float dist = std::abs(std::log2(juce::jmax(1.0f, freq) / bandCenterFreqs[static_cast<size_t>(b)]));
				if (dist < bestDist)
				{
					bestDist = dist;
					bestBand = b;
				}
			}
			binToBand[static_cast<size_t>(k)] = bestBand;
		}
		binToBand[0] = 0;
	}

	void analyzeCurrentFrame()
	{
		// 1. Kopiera ut de senaste fftSize samplen i kronologisk ordning och mät frame-RMS
		double frameMeanSq = 0.0;
		for (int i = 0; i < fftSize; ++i)
		{
			const int idx = (writePos + i) & (fftSize - 1);
			const float m = ringMid[static_cast<size_t>(idx)];
			const float s = ringSide[static_cast<size_t>(idx)];

			fftDataMid[static_cast<size_t>(i)] = m;
			fftDataSide[static_cast<size_t>(i)] = s;
			frameMeanSq += static_cast<double>(m * m + s * s);
		}

		// Hoppa över tysta fönster (< -65 dBFS) så tystnad mellan fraser inte förvränger spektrumet
		frameMeanSq /= static_cast<double>(fftSize);
		if (frameMeanSq < 3.16e-7)
			return;

		// Nollställ den övre halvan av FFT-buffertarna (krävs av juce::dsp::FFT)
		std::fill(fftDataMid.begin() + fftSize, fftDataMid.end(), 0.0f);
		std::fill(fftDataSide.begin() + fftSize, fftDataSide.end(), 0.0f);

		// 2. Applicera Hann-fönster
		window.multiplyWithWindowingTable(fftDataMid.data(), fftSize);
		window.multiplyWithWindowingTable(fftDataSide.data(), fftSize);

		// 3. Kör framåt-FFT (real-only)
		fft.performRealOnlyForwardTransform(fftDataMid.data(), true);
		fft.performRealOnlyForwardTransform(fftDataSide.data(), true);

		// 4. Summera effekt (magnitude^2) per frekvensband
		std::array<double, numBands> frameMidBand{};
		std::array<double, numBands> frameSideBand{};
		std::array<int, numBands>    bandBinCount{};

		for (int k = 1; k < numBins; ++k)
		{
			const int b = binToBand[static_cast<size_t>(k)];
			const float reM = fftDataMid[static_cast<size_t>(2 * k)];
			const float imM = fftDataMid[static_cast<size_t>(2 * k + 1)];
			const float reS = fftDataSide[static_cast<size_t>(2 * k)];
			const float imS = fftDataSide[static_cast<size_t>(2 * k + 1)];

			frameMidBand[static_cast<size_t>(b)] += static_cast<double>(reM * reM + imM * imM);
			frameSideBand[static_cast<size_t>(b)] += static_cast<double>(reS * reS + imS * imS);
			bandBinCount[static_cast<size_t>(b)] += 1;
		}

		for (int b = 0; b < numBands; ++b)
		{
			const double norm = bandBinCount[static_cast<size_t>(b)] > 0
				? (1.0 / static_cast<double>(bandBinCount[static_cast<size_t>(b)]))
				: 1.0;

			accumMidPower[static_cast<size_t>(b)] += frameMidBand[static_cast<size_t>(b)] * norm;
			accumSidePower[static_cast<size_t>(b)] += frameSideBand[static_cast<size_t>(b)] * norm;
		}

		++analyzedFrames;
	}

	void finalizeProfile()
	{
		SpectralProfile result;

		if (analyzedFrames > 0)
		{
			const double invFrames = 1.0 / static_cast<double>(analyzedFrames);
			const double fftScale = 2.0 / static_cast<double>(fftSize);
			const double scaleSq = fftScale * fftScale;

			// Första passet: konvertera medeleffekt till dBFS
			double stereoSumDb = 0.0;
			for (int b = 0; b < numBands; ++b)
			{
				const double avgMid = juce::jmax(1.0e-12, accumMidPower[static_cast<size_t>(b)] * invFrames * scaleSq);
				const double avgSide = juce::jmax(1.0e-12, accumSidePower[static_cast<size_t>(b)] * invFrames * scaleSq);
				const double avgStereo = juce::jmax(1.0e-12, avgMid + avgSide);

				result.stereoDb[static_cast<size_t>(b)] = static_cast<float>(10.0 * std::log10(avgStereo));
				result.widthDb[static_cast<size_t>(b)] = juce::jlimit(-60.0f, 18.0f,
					static_cast<float>(10.0 * std::log10(avgSide / avgMid)));
				stereoSumDb += result.stereoDb[static_cast<size_t>(b)];
			}

			// Andra passet: normalisera kurvan runt 0 dB medelenergi så Match EQ fokuserar på
			// frekvensbalans (spectral tilt/shape) snarare än rå inspelningsvolym
			const float stereoMeanDb = static_cast<float>(stereoSumDb / static_cast<double>(numBands));
			for (int b = 0; b < numBands; ++b)
				result.stereoDb[static_cast<size_t>(b)] -= stereoMeanDb;

			result.isValid = true;
		}
		else
		{
			// Ingen giltig analys betyder att Learn misslyckades (t.ex. tystnad).
			// En neutral profil skulle felaktigt se ut som en lyckad inlärning.
			result.isValid = false;
		}

		if (result.isValid)
		{
			completedProfile = result;
			persistedVersion.fetch_add(1u, std::memory_order_acq_rel);
			for (int b = 0; b < numBands; ++b)
			{
				const auto index = static_cast<size_t>(b);
				persistedStereoDb[index].store(result.stereoDb[index], std::memory_order_relaxed);
				persistedWidthDb[index].store(result.widthDb[index], std::memory_order_relaxed);
			}
			persistedVersion.fetch_add(1u, std::memory_order_release);
			profileReady.store(true, std::memory_order_release);
			learnResult.store(static_cast<int>(LearnResult::Succeeded), std::memory_order_release);
		}
		else
		{
			// Skriv inte över completedProfile: föregående lyckade Learn finns kvar.
			learnResult.store(static_cast<int>(LearnResult::FailedNoSignal), std::memory_order_release);
		}

		progress.store(1.0f, std::memory_order_relaxed);
		state.store(static_cast<int>(State::Learned), std::memory_order_release);
	}

	double sampleRate = 44100.0;
	int totalTargetSamples = 220500;

	juce::dsp::FFT fft;
	juce::dsp::WindowingFunction<float> window;

	std::array<float, fftSize> ringMid{};
	std::array<float, fftSize> ringSide{};
	int writePos = 0;
	int samplesSinceLastHop = 0;
	int collectedSamples = 0;
	int analyzedFrames = 0;

	std::array<float, fftSize * 2> fftDataMid{};
	std::array<float, fftSize * 2> fftDataSide{};

	std::array<float, numBands> bandCenterFreqs{};
	std::array<int, numBins>    binToBand{};

	std::array<double, numBands> accumMidPower{};
	std::array<double, numBands> accumSidePower{};

	SpectralProfile completedProfile;

	std::atomic<int>   state{ static_cast<int>(State::Idle) };
	std::atomic<bool>  startRequested{ false };
	std::atomic<float> progress{ 0.0f };
	std::atomic<bool>  profileReady{ false };
	std::array<std::atomic<float>, numBands> persistedStereoDb{};
	std::array<std::atomic<float>, numBands> persistedWidthDb{};
	std::atomic<unsigned int> persistedVersion{ 0u };
	std::atomic<int>   learnResult{ static_cast<int>(LearnResult::Idle) };
};