#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cmath>
#include <algorithm>
#include <thread>
#include <limits>

class AudioAnalyzer;

class AudioAnalyzerWorker final : public juce::Thread
{
public:
	explicit AudioAnalyzerWorker(AudioAnalyzer& analyzer);
	void run() override;

private:
	AudioAnalyzer& owner;
};

class AudioAnalyzer
{
	friend class AudioAnalyzerWorker;
	friend struct AudioAnalyzerTestAccess;

public:
	enum class LearnResult : int { Idle = 0, Listening = 1, Succeeded = 2, FailedNoSignal = 3, FailedOverrun = 4 };

	static constexpr int fftOrder = 15;                  // 2^15 = 32768 samples
	static constexpr int fftSize = 1 << fftOrder;       // 32768
	static constexpr int hopSize = fftSize / 2;         // 16384 (50% överlappning)
	static constexpr int numBins = fftSize / 2;         // 16384
	static constexpr int numBands = 32;                  // 32 logaritmiska 1/3-oktavsband (20 Hz - 20 kHz)
	static constexpr int spectralGroupsPerBand = 32;
	static constexpr int spectralGroups = numBands * spectralGroupsPerBand;
	static constexpr uint32_t sampleQueueCapacity = 1u << 16;
	static constexpr uint32_t noEpoch = std::numeric_limits<uint32_t>::max();

	struct SpectralProfile
	{
		std::array<float, numBands> stereoDb{};
		std::array<float, numBands> widthDb{};
		std::array<float, numBands> sideEnergyDb{};
		bool hasSideEnergy = false;
		std::array<float, spectralGroups> groupBin{};
		std::array<float, spectralGroups> groupWeight{};
		float groupSampleRate = 0.0f;
		uint64_t revision = 0;
		bool hasGroupWeights = false;
		bool isValid = false;
	};

	AudioAnalyzer()
		: fft(fftOrder),
		window(fftSize, juce::dsp::WindowingFunction<float>::hann, false),
		worker(*this)
	{
		computeBandCenterFrequencies();
	}

	~AudioAnalyzer()
	{
		worker.stopThread(-1);
	}

	void prepare(double newSampleRate, int /*maxBlockSize*/, int /*numChannels*/)
	{
		const double safeSampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;
		configuredSampleRate.store(safeSampleRate, std::memory_order_release);
		totalTargetSamples = static_cast<int>(safeSampleRate * 5.0); // 5.0 sekunder analys
		reset();
		if (!worker.isThreadRunning())
			worker.startThread(juce::Thread::Priority::normal);
	}

	void reset()
	{
		learnEpoch.fetch_add(1u, std::memory_order_acq_rel);
		state.store(static_cast<int>(State::Idle), std::memory_order_relaxed);
		progress.store(0.0f, std::memory_order_relaxed);
		startRequested.store(false, std::memory_order_relaxed);
		// Reset only transient analysis state. A completed Learn profile belongs
		// to the plugin instance and must survive host deactivate/activate cycles.
		// profileReady and completedProfile are intentionally preserved here.
		learnResult.store(static_cast<int>(LearnResult::Idle), std::memory_order_relaxed);
		captureCompleteEpoch.store(noEpoch, std::memory_order_release);
	}

	void startLearn() noexcept
	{
		// UI-tråden begär en ny analys. Alla analysbuffertar nollställs sedan
		// av process()-tråden, som ensam äger dem.
		progress.store(0.0f, std::memory_order_relaxed);
		// Behåll en tidigare giltig profil tills en ny Learn har lyckats.
		learnResult.store(static_cast<int>(LearnResult::Listening), std::memory_order_release);
		captureCompleteEpoch.store(noEpoch, std::memory_order_release);
		learnEpoch.fetch_add(1u, std::memory_order_acq_rel);
		startRequested.store(true, std::memory_order_release);
		state.store(static_cast<int>(State::Listening), std::memory_order_release);
	}

	void stopLearn() noexcept
	{
		if (isLearning())
		{
			// Ta även bort en startbegäran som ännu inte hunnit behandlas av audio-tråden.
			startRequested.store(false, std::memory_order_release);
			const auto restoreEpoch = learnEpoch.fetch_add(1u, std::memory_order_acq_rel) + 1u;
			discardLearnProfilesBeforeEpoch.store(restoreEpoch, std::memory_order_release);
			captureCompleteEpoch.store(noEpoch, std::memory_order_release);
			state.store(static_cast<int>(State::Idle), std::memory_order_release);
			learnResult.store(static_cast<int>(LearnResult::Idle), std::memory_order_release);
			progress.store(0.0f, std::memory_order_relaxed);
		}
	}

	void process(const juce::AudioBuffer<float>& buffer)
	{
		consumePendingRestore();
		consumePendingLearnProfile();
		// Audio-tråden kopierar bara Mid/Side till den förallokerade SPSC-kön.
		// Startbegäran från UI appliceras säkert vid blockgränsen.
		if (startRequested.exchange(false, std::memory_order_acq_rel)
			&& isLearning())
		{
			capturedSamples = 0;
		}

		if (state.load(std::memory_order_acquire) != static_cast<int>(State::Listening))
			return;
		const uint32_t epoch = learnEpoch.load(std::memory_order_acquire);

		const int numChannels = buffer.getNumChannels();
		const int numSamples = buffer.getNumSamples();
		if (numChannels == 0 || numSamples == 0)
			return;

		const float* left = buffer.getReadPointer(0);
		const float* right = numChannels > 1 ? buffer.getReadPointer(1) : left;
		if (capturedSamples >= totalTargetSamples)
			return;

		const int samplesToCapture = juce::jmin(numSamples, totalTargetSamples - capturedSamples);
		const auto writeIndex = audioQueueWriteIndex;
		const auto readIndex = audioQueueReadIndex.load(std::memory_order_acquire);
		if (writeIndex - readIndex + static_cast<uint32_t>(samplesToCapture) > sampleQueueCapacity)
		{
			if (epoch == learnEpoch.load(std::memory_order_acquire)
				&& state.load(std::memory_order_acquire) == static_cast<int>(State::Listening))
			{
				captureCompleteEpoch.store(noEpoch, std::memory_order_release);
				state.store(static_cast<int>(State::Learned), std::memory_order_release);
				learnResult.store(static_cast<int>(LearnResult::FailedOverrun), std::memory_order_release);
				progress.store(0.0f, std::memory_order_relaxed);
			}
			return;
		}

		uint32_t nextWrite = writeIndex;
		for (int i = 0; i < samplesToCapture; ++i)
		{
			const float l = left[i];
			const float r = right[i];
			auto& sample = audioQueue[nextWrite & (sampleQueueCapacity - 1u)];
			sample.mid = 0.5f * (l + r);
			sample.side = 0.5f * (l - r);
			sample.epoch = epoch;
			++nextWrite;
		}
		audioQueueWriteIndex = nextWrite;
		audioQueueWritePublished.store(nextWrite, std::memory_order_release);
		capturedSamples += samplesToCapture;

		if (epoch == learnEpoch.load(std::memory_order_acquire)
			&& state.load(std::memory_order_acquire) == static_cast<int>(State::Listening))
		{
			const float p = juce::jlimit(0.0f, 1.0f,
				static_cast<float>(capturedSamples) / static_cast<float>(juce::jmax(1, totalTargetSamples)));
			progress.store(p, std::memory_order_relaxed);
			if (capturedSamples >= totalTargetSamples)
				captureCompleteEpoch.store(epoch, std::memory_order_release);
		}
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
	const SpectralProfile& getLearnedProfile() const noexcept
	{
		return profileReady.load(std::memory_order_acquire) ? completedProfile : emptyProfile;
	}

	// Snapshot used by host-state serialization. Atomic values avoid racing
	// the audio thread if the host requests a save as Learn finishes.
	SpectralProfile getLearnedProfileForState() const noexcept
	{
		SpectralProfile snapshot;
		if (readPendingRestore(snapshot))
			return snapshot;
		if (readPendingLearnProfile(snapshot) && snapshot.isValid)
			return snapshot;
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
				snapshot.sideEnergyDb[index] = persistedSideEnergyDb[index].load(std::memory_order_relaxed);
			}
			snapshot.hasSideEnergy = persistedHasSideEnergy.load(std::memory_order_relaxed);
			snapshot.hasGroupWeights = persistedHasGroupWeights.load(std::memory_order_relaxed);
			snapshot.groupSampleRate = persistedGroupSampleRate.load(std::memory_order_relaxed);
			if (snapshot.hasGroupWeights)
			{
				for (int i = 0; i < spectralGroups; ++i)
				{
					const auto index = static_cast<size_t>(i);
					snapshot.groupBin[index] = persistedGroupBin[index].load(std::memory_order_relaxed);
					snapshot.groupWeight[index] = persistedGroupWeight[index].load(std::memory_order_relaxed);
				}
			}

			const auto versionAfter = persistedVersion.load(std::memory_order_acquire);
			if (versionBefore == versionAfter)
				break;
		}
		snapshot.isValid = true;
		snapshot.revision = profileRevision.load(std::memory_order_acquire);
		return snapshot;
	}

	void restoreLearnedProfile(const SpectralProfile& profile) noexcept
	{
		while (restoreWriter.test_and_set(std::memory_order_acquire))
			std::this_thread::yield();
		restoreMailboxSequence.fetch_add(1u, std::memory_order_acq_rel);
		for (int band = 0; band < numBands; ++band)
		{
			const auto index = static_cast<size_t>(band);
			restoreStereoDb[index].store(profile.stereoDb[index], std::memory_order_relaxed);
			restoreWidthDb[index].store(profile.widthDb[index], std::memory_order_relaxed);
			restoreSideEnergyDb[index].store(profile.sideEnergyDb[index], std::memory_order_relaxed);
		}
		restoreHasSideEnergy.store(profile.hasSideEnergy, std::memory_order_relaxed);
		restoreHasGroupWeights.store(profile.hasGroupWeights, std::memory_order_relaxed);
		restoreGroupSampleRate.store(profile.groupSampleRate, std::memory_order_relaxed);
		for (int group = 0; group < spectralGroups; ++group)
		{
			const auto index = static_cast<size_t>(group);
			restoreGroupBin[index].store(profile.groupBin[index], std::memory_order_relaxed);
			restoreGroupWeight[index].store(profile.groupWeight[index], std::memory_order_relaxed);
		}
		restoreProfileValid.store(profile.isValid, std::memory_order_relaxed);
		restoreMailboxSequence.fetch_add(1u, std::memory_order_release);
		restoreWriter.clear(std::memory_order_release);

		learnEpoch.fetch_add(1u, std::memory_order_acq_rel);
		captureCompleteEpoch.store(noEpoch, std::memory_order_release);
		startRequested.store(false, std::memory_order_release);
		state.store(static_cast<int>(State::Idle), std::memory_order_release);
		learnResult.store(static_cast<int>(profile.isValid ? LearnResult::Succeeded : LearnResult::Idle),
		                  std::memory_order_release);
		progress.store(profile.isValid ? 1.0f : 0.0f, std::memory_order_relaxed);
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

	struct QueuedSample
	{
		float mid = 0.0f;
		float side = 0.0f;
		uint32_t epoch = noEpoch;
	};

	bool readPendingRestore(SpectralProfile& profile, uint64_t* observedSequence = nullptr) const noexcept
	{
		const auto before = restoreMailboxSequence.load(std::memory_order_acquire);
		if ((before & 1u) != 0u || before == restoreConsumedSequence.load(std::memory_order_acquire))
			return false;
		for (int band = 0; band < numBands; ++band)
		{
			const auto index = static_cast<size_t>(band);
			profile.stereoDb[index] = restoreStereoDb[index].load(std::memory_order_relaxed);
			profile.widthDb[index] = restoreWidthDb[index].load(std::memory_order_relaxed);
			profile.sideEnergyDb[index] = restoreSideEnergyDb[index].load(std::memory_order_relaxed);
		}
		profile.hasSideEnergy = restoreHasSideEnergy.load(std::memory_order_relaxed);
		profile.hasGroupWeights = restoreHasGroupWeights.load(std::memory_order_relaxed);
		profile.groupSampleRate = restoreGroupSampleRate.load(std::memory_order_relaxed);
		if (profile.hasGroupWeights)
		{
			for (int group = 0; group < spectralGroups; ++group)
			{
				const auto index = static_cast<size_t>(group);
				profile.groupBin[index] = restoreGroupBin[index].load(std::memory_order_relaxed);
				profile.groupWeight[index] = restoreGroupWeight[index].load(std::memory_order_relaxed);
			}
		}
		profile.isValid = restoreProfileValid.load(std::memory_order_relaxed);
		const auto after = restoreMailboxSequence.load(std::memory_order_acquire);
		if (before != after || (after & 1u) != 0u)
			return false;
		if (observedSequence != nullptr)
			*observedSequence = after;
		profile.revision = profileRevision.load(std::memory_order_acquire) + 1u;
		if (profile.hasGroupWeights && !hasValidGroupWeights(profile))
			profile.hasGroupWeights = false;
		return true;
	}

	bool readPendingLearnProfile(SpectralProfile& profile, uint64_t* observedSequence = nullptr,
		uint32_t* observedEpoch = nullptr) const noexcept
	{
		const auto before = learnProfileSequence.load(std::memory_order_acquire);
		if ((before & 1u) != 0u || before == learnProfileConsumedSequence.load(std::memory_order_acquire))
			return false;

		for (int band = 0; band < numBands; ++band)
		{
			const auto index = static_cast<size_t>(band);
			profile.stereoDb[index] = learnProfileStereoDb[index].load(std::memory_order_relaxed);
			profile.widthDb[index] = learnProfileWidthDb[index].load(std::memory_order_relaxed);
			profile.sideEnergyDb[index] = learnProfileSideEnergyDb[index].load(std::memory_order_relaxed);
		}
		profile.hasSideEnergy = learnProfileHasSideEnergy.load(std::memory_order_relaxed);
		profile.hasGroupWeights = learnProfileHasGroupWeights.load(std::memory_order_relaxed);
		profile.groupSampleRate = learnProfileSampleRate.load(std::memory_order_relaxed);
		if (profile.hasGroupWeights)
		{
			for (int group = 0; group < spectralGroups; ++group)
			{
				const auto index = static_cast<size_t>(group);
				profile.groupBin[index] = learnProfileGroupBin[index].load(std::memory_order_relaxed);
				profile.groupWeight[index] = learnProfileGroupWeight[index].load(std::memory_order_relaxed);
			}
		}
		profile.isValid = learnProfileValid.load(std::memory_order_relaxed);
		const auto epoch = learnProfileEpoch.load(std::memory_order_relaxed);
		const auto after = learnProfileSequence.load(std::memory_order_acquire);
		if (before != after || (after & 1u) != 0u
			|| epoch < discardLearnProfilesBeforeEpoch.load(std::memory_order_acquire))
			return false;
		profile.revision = profileRevision.load(std::memory_order_acquire) + 1u;
		if (profile.hasGroupWeights && !hasValidGroupWeights(profile))
			profile.hasGroupWeights = false;
		if (observedSequence != nullptr)
			*observedSequence = after;
		if (observedEpoch != nullptr)
			*observedEpoch = epoch;
		return true;
	}

	void consumePendingRestore() noexcept
	{
		const auto pendingSequence = restoreMailboxSequence.load(std::memory_order_acquire);
		if ((pendingSequence & 1u) != 0u
			|| pendingSequence == restoreConsumedSequence.load(std::memory_order_acquire))
			return;
		SpectralProfile restored;
		uint64_t sequence = 0;
		if (!readPendingRestore(restored, &sequence))
			return;
		restored.revision = profileRevision.fetch_add(1u, std::memory_order_acq_rel) + 1u;
		if (restored.isValid)
			persistProfile(restored);
		completedProfile = restored.isValid ? restored : SpectralProfile{};
		profileReady.store(restored.isValid, std::memory_order_release);
		restoreConsumedSequence.store(sequence, std::memory_order_release);
		const bool learnWasRequested = startRequested.load(std::memory_order_acquire);
		if (restored.isValid)
		{
			learnResult.store(static_cast<int>(learnWasRequested ? LearnResult::Listening : LearnResult::Succeeded),
			                  std::memory_order_release);
			if (!learnWasRequested)
			{
				state.store(static_cast<int>(State::Learned), std::memory_order_release);
				progress.store(1.0f, std::memory_order_relaxed);
			}
		}
		else
		{
			learnResult.store(static_cast<int>(learnWasRequested ? LearnResult::Listening : LearnResult::Idle),
			                  std::memory_order_release);
			if (!learnWasRequested)
				progress.store(0.0f, std::memory_order_relaxed);
		}
	}

	void consumePendingLearnProfile() noexcept
	{
		SpectralProfile learned;
		uint64_t sequence = 0;
		uint32_t profileEpoch = noEpoch;
		if (!readPendingLearnProfile(learned, &sequence, &profileEpoch))
			return;

		if (learned.isValid)
		{
			learned.revision = profileRevision.fetch_add(1u, std::memory_order_acq_rel) + 1u;
			completedProfile = learned;
			persistProfile(learned);
			profileReady.store(true, std::memory_order_release);
		}
		learnProfileConsumedSequence.store(sequence, std::memory_order_release);
		const bool newerLearnInProgress = profileEpoch != learnEpoch.load(std::memory_order_acquire)
			&& isLearning();
		if (!newerLearnInProgress)
		{
			progress.store(1.0f, std::memory_order_relaxed);
			state.store(static_cast<int>(State::Learned), std::memory_order_release);
			learnResult.store(static_cast<int>(learned.isValid
				? LearnResult::Succeeded : LearnResult::FailedNoSignal), std::memory_order_release);
		}
	}

	void publishLearnedProfile(const SpectralProfile& profile, uint32_t epoch) noexcept
	{
		learnProfileSequence.fetch_add(1u, std::memory_order_acq_rel);
		for (int band = 0; band < numBands; ++band)
		{
			const auto index = static_cast<size_t>(band);
			learnProfileStereoDb[index].store(profile.stereoDb[index], std::memory_order_relaxed);
			learnProfileWidthDb[index].store(profile.widthDb[index], std::memory_order_relaxed);
			learnProfileSideEnergyDb[index].store(profile.sideEnergyDb[index], std::memory_order_relaxed);
		}
		learnProfileHasSideEnergy.store(profile.hasSideEnergy, std::memory_order_relaxed);
		learnProfileHasGroupWeights.store(profile.hasGroupWeights, std::memory_order_relaxed);
		learnProfileValid.store(profile.isValid, std::memory_order_relaxed);
		learnProfileSampleRate.store(profile.groupSampleRate, std::memory_order_relaxed);
		if (profile.hasGroupWeights)
		{
			for (int group = 0; group < spectralGroups; ++group)
			{
				const auto index = static_cast<size_t>(group);
				learnProfileGroupBin[index].store(profile.groupBin[index], std::memory_order_relaxed);
				learnProfileGroupWeight[index].store(profile.groupWeight[index], std::memory_order_relaxed);
			}
		}
		learnProfileEpoch.store(epoch, std::memory_order_relaxed);
		learnProfileSequence.fetch_add(1u, std::memory_order_release);
	}

	bool finalizeIfReady()
	{
		if (workerEpoch == noEpoch
			|| workerFinalizedEpoch == workerEpoch
			|| collectedSamples < workerTargetSamples
			|| captureCompleteEpoch.load(std::memory_order_acquire) != workerEpoch
			|| state.load(std::memory_order_acquire) != static_cast<int>(State::Listening))
			return false;

		finalizeProfile(workerEpoch);
		return true;
	}

	void resetWorkerState(uint32_t epoch)
	{
		workerEpoch = epoch;
		workerFinalizedEpoch = noEpoch;
		workerSampleRate = configuredSampleRate.load(std::memory_order_acquire);
		workerTargetSamples = static_cast<int>(workerSampleRate * 5.0);
		computeBinToBandMapping(workerSampleRate);
		ringMid.fill(0.0f);
		ringSide.fill(0.0f);
		writePos = 0;
		samplesSinceLastHop = 0;
		collectedSamples = 0;
		analyzedFrames = 0;
		accumMidPower.fill(0.0);
		accumSidePower.fill(0.0);
		accumGroupPower.fill(0.0);
		accumGroupBinPower.fill(0.0);
	}

	bool processWorkerSamples()
	{
		uint32_t currentEpoch = learnEpoch.load(std::memory_order_acquire);
		if (workerEpoch != currentEpoch)
			resetWorkerState(currentEpoch);

		uint32_t readIndex = audioQueueReadIndex.load(std::memory_order_relaxed);
		const uint32_t writeIndex = audioQueueWritePublished.load(std::memory_order_acquire);
		if (readIndex == writeIndex)
			return finalizeIfReady();

		int consumedSincePublish = 0;
		while (readIndex != writeIndex)
		{
			currentEpoch = learnEpoch.load(std::memory_order_acquire);
			if (workerEpoch != currentEpoch)
				resetWorkerState(currentEpoch);

			const auto sample = audioQueue[readIndex & (sampleQueueCapacity - 1u)];
			++readIndex;
			++consumedSincePublish;

			if (sample.epoch == workerEpoch
				&& state.load(std::memory_order_acquire) == static_cast<int>(State::Listening)
				&& collectedSamples < workerTargetSamples)
			{
				ringMid[static_cast<size_t>(writePos)] = sample.mid;
				ringSide[static_cast<size_t>(writePos)] = sample.side;
				writePos = (writePos + 1) & (fftSize - 1);
				++samplesSinceLastHop;
				++collectedSamples;
				if (samplesSinceLastHop >= hopSize)
				{
					samplesSinceLastHop = 0;
					if (collectedSamples >= fftSize)
						analyzeCurrentFrame();
				}
			}

			if (consumedSincePublish >= 256)
			{
				audioQueueReadIndex.store(readIndex, std::memory_order_release);
				consumedSincePublish = 0;
			}
		}
		audioQueueReadIndex.store(readIndex, std::memory_order_release);

		return finalizeIfReady() || readIndex != writeIndex;
	}

	static bool hasValidGroupWeights(const SpectralProfile& profile) noexcept
	{
		if (!std::isfinite(profile.groupSampleRate) || profile.groupSampleRate <= 0.0f)
			return false;
		for (int band = 0; band < numBands; ++band)
		{
			double sum = 0.0;
			for (int group = 0; group < spectralGroupsPerBand; ++group)
			{
				const auto index = static_cast<size_t>(band * spectralGroupsPerBand + group);
				const float bin = profile.groupBin[index];
				const float weight = profile.groupWeight[index];
				if (!std::isfinite(bin) || !std::isfinite(weight) || weight < 0.0f
					|| (weight > 0.0f && (bin < 1.0f || bin >= static_cast<float>(numBins))))
					return false;
				sum += weight;
			}
			if (std::abs(sum - 1.0) > 0.01)
				return false;
		}
		return true;
	}

	void persistProfile(const SpectralProfile& profile) noexcept
	{
		persistedVersion.fetch_add(1u, std::memory_order_acq_rel);
		for (int band = 0; band < numBands; ++band)
		{
			const auto index = static_cast<size_t>(band);
			persistedStereoDb[index].store(profile.stereoDb[index], std::memory_order_relaxed);
			persistedWidthDb[index].store(profile.widthDb[index], std::memory_order_relaxed);
			persistedSideEnergyDb[index].store(profile.sideEnergyDb[index], std::memory_order_relaxed);
		}
		persistedHasSideEnergy.store(profile.hasSideEnergy, std::memory_order_relaxed);
		persistedHasGroupWeights.store(profile.hasGroupWeights, std::memory_order_relaxed);
		persistedGroupSampleRate.store(profile.groupSampleRate, std::memory_order_relaxed);
		if (profile.hasGroupWeights)
		{
			for (int group = 0; group < spectralGroups; ++group)
			{
				const auto index = static_cast<size_t>(group);
				persistedGroupBin[index].store(profile.groupBin[index], std::memory_order_relaxed);
				persistedGroupWeight[index].store(profile.groupWeight[index], std::memory_order_relaxed);
			}
		}
		persistedVersion.fetch_add(1u, std::memory_order_release);
	}

	void computeBandCenterFrequencies()
	{
		for (int b = 0; b < numBands; ++b)
			bandCenterFreqs[static_cast<size_t>(b)] = getBandCenterFrequency(b);
	}

	void computeBinToBandMapping(double analysisSampleRate)
	{
		const double binWidth = analysisSampleRate / static_cast<double>(fftSize);
		std::array<int, numBands> firstBin{}, lastBin{};
		firstBin.fill(numBins);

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
			const auto index = static_cast<size_t>(bestBand);
			firstBin[index] = std::min(firstBin[index], k);
			lastBin[index] = k;
		}
		binToBand[0] = 0;
		for (int k = 1; k < numBins; ++k)
		{
			const auto band = static_cast<size_t>(binToBand[static_cast<size_t>(k)]);
			const int count = lastBin[band] - firstBin[band] + 1;
			const int group = std::min(spectralGroupsPerBand - 1,
				(k - firstBin[band]) * spectralGroupsPerBand / count);
			binToGroup[static_cast<size_t>(k)] = static_cast<int>(band) * spectralGroupsPerBand + group;
		}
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
			const double power = static_cast<double>(reM * reM + imM * imM)
				+ static_cast<double>(reS * reS + imS * imS);
			const auto group = static_cast<size_t>(binToGroup[static_cast<size_t>(k)]);
			accumGroupPower[group] += power;
			accumGroupBinPower[group] += power * static_cast<double>(k);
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

	void finalizeProfile(uint32_t epoch)
	{
		workerFinalizedEpoch = epoch;
		if (epoch != learnEpoch.load(std::memory_order_acquire)
			|| state.load(std::memory_order_acquire) != static_cast<int>(State::Listening))
			return;

		SpectralProfile result;

		if (analyzedFrames > 0)
		{
			result.hasSideEnergy = true;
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
				result.sideEnergyDb[static_cast<size_t>(b)] = static_cast<float>(
					10.0 * std::log10(juce::jmax(1.0e-20, accumSidePower[static_cast<size_t>(b)] * invFrames * scaleSq)));
				stereoSumDb += result.stereoDb[static_cast<size_t>(b)];
			}

			// Andra passet: normalisera kurvan runt 0 dB medelenergi så Match EQ fokuserar på
			// frekvensbalans (spectral tilt/shape) snarare än rå inspelningsvolym
			const float stereoMeanDb = static_cast<float>(stereoSumDb / static_cast<double>(numBands));
			for (int b = 0; b < numBands; ++b)
				result.stereoDb[static_cast<size_t>(b)] -= stereoMeanDb;

			result.hasGroupWeights = true;
			result.groupSampleRate = static_cast<float>(workerSampleRate);
			for (int band = 0; band < numBands; ++band)
			{
				double totalPower = 0.0;
				for (int group = 0; group < spectralGroupsPerBand; ++group)
					totalPower += accumGroupPower[static_cast<size_t>(band * spectralGroupsPerBand + group)];
				if (!(totalPower > 0.0) || !std::isfinite(totalPower))
				{
					result.hasGroupWeights = false;
					break;
				}
				for (int group = 0; group < spectralGroupsPerBand; ++group)
				{
					const auto index = static_cast<size_t>(band * spectralGroupsPerBand + group);
					const double power = accumGroupPower[index];
					if (power > 0.0)
					{
						result.groupBin[index] = static_cast<float>(accumGroupBinPower[index] / power);
						result.groupWeight[index] = static_cast<float>(power / totalPower);
					}
				}
			}
			result.hasGroupWeights = result.hasGroupWeights && hasValidGroupWeights(result);
			result.isValid = true;
		}
		else
		{
			// Ingen giltig analys betyder att Learn misslyckades (t.ex. tystnad).
			// En neutral profil skulle felaktigt se ut som en lyckad inlärning.
			result.isValid = false;
		}

		if (epoch != learnEpoch.load(std::memory_order_acquire)
			|| state.load(std::memory_order_acquire) != static_cast<int>(State::Listening))
			return;
		publishLearnedProfile(result, epoch);
	}

	int totalTargetSamples = 220500;
	std::atomic<double> configuredSampleRate{ 44100.0 };
	double workerSampleRate = 44100.0;
	int workerTargetSamples = 220500;

	juce::dsp::FFT fft;
	juce::dsp::WindowingFunction<float> window;

	std::array<QueuedSample, sampleQueueCapacity> audioQueue{};
	uint32_t audioQueueWriteIndex = 0;
	std::atomic<uint32_t> audioQueueWritePublished{ 0 };
	std::atomic<uint32_t> audioQueueReadIndex{ 0 };
	int capturedSamples = 0;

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
	std::array<int, numBins>    binToGroup{};

	std::array<double, numBands> accumMidPower{};
	std::array<double, numBands> accumSidePower{};
	std::array<double, spectralGroups> accumGroupPower{};
	std::array<double, spectralGroups> accumGroupBinPower{};

	SpectralProfile completedProfile;
	const SpectralProfile emptyProfile{};

	std::atomic<int>   state{ static_cast<int>(State::Idle) };
	std::atomic<bool>  startRequested{ false };
	std::atomic<float> progress{ 0.0f };
	std::atomic<bool>  profileReady{ false };
	std::atomic<uint32_t> learnEpoch{ 0 };
	std::atomic<uint32_t> discardLearnProfilesBeforeEpoch{ 0 };
	std::atomic<uint32_t> captureCompleteEpoch{ noEpoch };
	std::atomic<bool> analysisWorkerPaused{ false };
	uint32_t workerEpoch = noEpoch;
	uint32_t workerFinalizedEpoch = noEpoch;
	std::array<std::atomic<float>, numBands> persistedStereoDb{};
	std::array<std::atomic<float>, numBands> persistedWidthDb{};
	std::array<std::atomic<float>, numBands> persistedSideEnergyDb{};
	std::atomic<bool> persistedHasSideEnergy{ false };
	std::array<std::atomic<float>, spectralGroups> persistedGroupBin{};
	std::array<std::atomic<float>, spectralGroups> persistedGroupWeight{};
	std::atomic<float> persistedGroupSampleRate{ 0.0f };
	std::atomic<bool> persistedHasGroupWeights{ false };
	std::atomic<unsigned int> persistedVersion{ 0u };
	std::atomic<uint64_t> profileRevision{ 0u };
	std::atomic<uint64_t> restoreMailboxSequence{ 0u };
	std::atomic<uint64_t> restoreConsumedSequence{ 0u };
	std::atomic_flag restoreWriter = ATOMIC_FLAG_INIT;
	std::array<std::atomic<float>, numBands> restoreStereoDb{};
	std::array<std::atomic<float>, numBands> restoreWidthDb{};
	std::array<std::atomic<float>, numBands> restoreSideEnergyDb{};
	std::atomic<bool> restoreHasSideEnergy{ false };
	std::array<std::atomic<float>, spectralGroups> restoreGroupBin{};
	std::array<std::atomic<float>, spectralGroups> restoreGroupWeight{};
	std::atomic<float> restoreGroupSampleRate{ 0.0f };
	std::atomic<bool> restoreHasGroupWeights{ false };
	std::atomic<bool> restoreProfileValid{ false };
	std::array<std::atomic<float>, numBands> learnProfileStereoDb{};
	std::array<std::atomic<float>, numBands> learnProfileWidthDb{};
	std::array<std::atomic<float>, numBands> learnProfileSideEnergyDb{};
	std::atomic<bool> learnProfileHasSideEnergy{ false };
	std::array<std::atomic<float>, spectralGroups> learnProfileGroupBin{};
	std::array<std::atomic<float>, spectralGroups> learnProfileGroupWeight{};
	std::atomic<float> learnProfileSampleRate{ 0.0f };
	std::atomic<bool> learnProfileHasGroupWeights{ false };
	std::atomic<bool> learnProfileValid{ false };
	std::atomic<uint32_t> learnProfileEpoch{ noEpoch };
	std::atomic<uint64_t> learnProfileSequence{ 0u };
	std::atomic<uint64_t> learnProfileConsumedSequence{ 0u };
	std::atomic<int>   learnResult{ static_cast<int>(LearnResult::Idle) };
	AudioAnalyzerWorker worker;
};

inline AudioAnalyzerWorker::AudioAnalyzerWorker(AudioAnalyzer& analyzer)
	: juce::Thread("Balancer Learn FFT"), owner(analyzer)
{
}

inline void AudioAnalyzerWorker::run()
{
	while (!threadShouldExit())
	{
		if (owner.analysisWorkerPaused.load(std::memory_order_acquire)
			|| !owner.processWorkerSamples())
			wait(1);
	}
}