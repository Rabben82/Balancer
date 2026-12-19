#pragma once

#include <JuceHeader.h>
#include <utility>
#include "GainProcessor.h"
#include "AudioAnalyzer.h"
#include "ProfileAnalyzer.h"
#include "ProfileManager.h"
#include "MatchProcessor.h"

struct BalancerProcessParams
{
	float matchAmount = 75.0f;
	float stereoMatch = 50.0f;
	float tiltDb = 0.0f;
	bool  autoGain = true;
	float outputDb = 0.0f;
	bool  bypassed = false;
	bool  isMasterMode = false;
	int   profileIndex = 0;
};

class BalancerEngine
{
public:
	BalancerEngine() = default;

	void prepare(double sampleRate, int samplesPerBlock, int numChannels)
	{
		gainProcessor.prepare(sampleRate, samplesPerBlock, numChannels);
		audioAnalyzer.prepare(sampleRate, samplesPerBlock, numChannels);
		matchProcessor.prepare(sampleRate, samplesPerBlock, numChannels);
	}

	void reset()
	{
		gainProcessor.reset();
		audioAnalyzer.reset();
		matchProcessor.reset();
	}

	void releaseResources()
	{
		matchProcessor.stopControlThreadForRelease();
		gainProcessor.reset();
		audioAnalyzer.reset();
		matchProcessor.reset();
	}

	void process(juce::AudioBuffer<float>& buffer, const BalancerProcessParams& params)
	{
		// 1. Spara torr insignal (för klickfri bypass & Auto Gain-referens)
		gainProcessor.captureInput(buffer);

		// 2. Mata torrt ljud till AudioAnalyzer under 5-sekunders Learn
		if (!params.bypassed)
			audioAnalyzer.process(buffer);

		// 3. Applicera Match EQ (Mid/Side) och Tilt-filter
		if (!params.bypassed)
		{
			const auto& targetProfile = profileManager.getProfile(params.isMasterMode, params.profileIndex);
			matchProcessor.process(
				buffer,
				audioAnalyzer.getLearnedProfile(),
				targetProfile,
				params.matchAmount,
				params.stereoMatch,
				params.tiltDb,
				params.isMasterMode,
				params.profileIndex);
		}

		// 4. Applicera Auto Gain, Output Gain och klickfri Bypass
		gainProcessor.process(buffer, params.outputDb, params.autoGain, params.bypassed);
	}

	// Learn-styrning & status
	void startLearn() noexcept
	{
		matchProcessor.resetTrackAdaptation();
		audioAnalyzer.startLearn();
	}
	void stopLearn() noexcept { audioAnalyzer.stopLearn(); }
	bool isLearning() const noexcept { return audioAnalyzer.isLearning(); }
	bool hasLearnedProfile() const noexcept { return audioAnalyzer.hasLearnedProfile(); }
	AudioAnalyzer::SpectralProfile getLearnedProfileForState() const noexcept { return audioAnalyzer.getLearnedProfileForState(); }
	void restoreLearnedProfile(const AudioAnalyzer::SpectralProfile& profile) noexcept
	{
		matchProcessor.resetTrackAdaptation();
		audioAnalyzer.restoreLearnedProfile(profile);
	}
	float getLearnProgress() const noexcept { return audioAnalyzer.getLearnProgress(); }
	AudioAnalyzer::LearnResult getLearnResult() const noexcept { return audioAnalyzer.getLearnResult(); }
	void clearLearnResult() noexcept { audioAnalyzer.clearLearnResult(); }


	const AudioAnalyzer& getAnalyzer() const noexcept { return audioAnalyzer; }

	int getProfileCount(bool isMasterMode) const noexcept
	{
		return profileManager.getProfileCount(isMasterMode);
	}

	juce::String getProfileName(bool isMasterMode, int index) const
	{
		return profileManager.getProfileName(isMasterMode, index);
	}

	bool addUserProfile(bool isMasterMode, const juce::String& name, const juce::String& description,
		const std::array<float, AudioAnalyzer::numBands>& stereoDb,
		const std::array<float, AudioAnalyzer::numBands>& widthDb,
		juce::StringArray sourceTrackNames = {}, juce::StringArray skippedTrackDetails = {},
		int analyzedFrames = 0, int totalTrackCount = 0)
	{
		return profileManager.addUserProfile(isMasterMode, name, description, stereoDb, widthDb,
			std::move(sourceTrackNames), std::move(skippedTrackDetails),
			analyzedFrames, totalTrackCount);
	}

	// Diagnostik för Match Amount och Stereo Match (atomiska snapshots från audio-tråden).
	float getMatchAmountPct() const noexcept { return matchProcessor.getMatchAmountPct(); }
    float getMatchEqLrResponseDifferenceDb() const noexcept { return matchProcessor.getMatchEqLrResponseDifferenceDb(); }
	float getStereoLowCorrectionDb() const noexcept { return matchProcessor.getStereoLowCorrectionDb(); }
	float getStereoHighCorrectionDb() const noexcept { return matchProcessor.getStereoHighCorrectionDb(); }
	bool hasLearnedStereoProfile() const noexcept { return matchProcessor.hasLearnedStereoProfile(); }
	float getMeasuredLowSideDeltaDb() const noexcept { return matchProcessor.getMeasuredLowSideDeltaDb(); }
	float getMeasuredHighSideDeltaDb() const noexcept { return matchProcessor.getMeasuredHighSideDeltaDb(); }
	bool hasMeasurableSideSignal() const noexcept { return matchProcessor.hasMeasurableSideSignal(); }
	float getMeasuredLowBandDeltaDb() const noexcept { return matchProcessor.getMeasuredLowBandDeltaDb(); }
	float getMeasuredHighBandDeltaDb() const noexcept { return matchProcessor.getMeasuredHighBandDeltaDb(); }
	bool hasMeasuredLowBandSignal() const noexcept { return matchProcessor.hasMeasuredLowBandSignal(); }
	bool hasMeasuredHighBandSignal() const noexcept { return matchProcessor.hasMeasuredHighBandSignal(); }

    bool hasActualSpectrumDiagnostics() const noexcept { return matchProcessor.hasActualSpectrumDiagnostics(); }

    void copyActualSpectrumDiagnostics(std::array<float, AudioAnalyzer::numBands>& inputDb,
                                        std::array<float, AudioAnalyzer::numBands>& outputDb) const noexcept
    {
        matchProcessor.copyActualSpectrumDiagnostics(inputDb, outputDb);
    }

     void copyMatchEqDiagnostics(std::array<float, AudioAnalyzer::numBands>& sourceDb,
                                 std::array<float, AudioAnalyzer::numBands>& referenceDb,
                                 std::array<float, AudioAnalyzer::numBands>& differenceDb,
                                 std::array<float, AudioAnalyzer::numBands>& requestedDb,
                                 std::array<float, AudioAnalyzer::numBands>& appliedDb) const noexcept
     {
         matchProcessor.copyMatchEqDiagnostics(sourceDb, referenceDb, differenceDb, requestedDb, appliedDb);
     }

     void copyTrackBandDiagnostics(
         std::array<int, AudioAnalyzer::numBands>& status,
         std::array<float, AudioAnalyzer::numBands>& fullDifferenceDb,
         std::array<float, AudioAnalyzer::numBands>& amountTargetDb,
         std::array<float, AudioAnalyzer::numBands>& normalisedResponseDb,
         std::array<float, AudioAnalyzer::numBands>& activeTargetDb,
         std::array<float, AudioAnalyzer::numBands>& residualDb,
         std::array<float, AudioAnalyzer::numBands>& permanentCapDb) const noexcept
     {
         matchProcessor.copyTrackBandDiagnostics(status, fullDifferenceDb, amountTargetDb,
                                                 normalisedResponseDb, activeTargetDb,
                                                 residualDb, permanentCapDb);
     }

     void copyMidSideSignalDiagnostics(std::array<float, MatchProcessor::numDiagnosticBands>& midInputDb,
                                      std::array<float, MatchProcessor::numDiagnosticBands>& midOutputDb,
                                      std::array<float, MatchProcessor::numDiagnosticBands>& sideInputDb,
                                      std::array<float, MatchProcessor::numDiagnosticBands>& sideOutputDb) const noexcept
    {
        matchProcessor.copyMidSideSignalDiagnostics(midInputDb, midOutputDb, sideInputDb, sideOutputDb);
    }

	// Mätare & Auto Gain-status till UI
	float getInputLevelL() const noexcept { return gainProcessor.getInputLevelL(); }
	float getInputLevelR() const noexcept { return gainProcessor.getInputLevelR(); }
	float getOutputLevelL() const noexcept { return gainProcessor.getOutputLevelL(); }
	float getOutputLevelR() const noexcept { return gainProcessor.getOutputLevelR(); }
	float getAutoGainCompDb() const noexcept { return gainProcessor.getAutoGainCompDb(); }

private:
	GainProcessor  gainProcessor;
	AudioAnalyzer  audioAnalyzer;
	ProfileManager profileManager;
	MatchProcessor matchProcessor;
};