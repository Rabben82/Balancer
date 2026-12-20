#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "DSP/LearnedProfileState.h"

BalancerAudioProcessor::BalancerAudioProcessor()
	: AudioProcessor(BusesProperties()
		.withInput("Input", juce::AudioChannelSet::stereo(), true)
		.withOutput("Output", juce::AudioChannelSet::stereo(), true)),
	parameters(*this, nullptr, "BALANCER_STATE", createParameterLayout())
{
	parameters.state.setProperty(masterModeProp, false, nullptr);
	parameters.state.setProperty(profileIndexProp, 0, nullptr);
	parameters.state.setProperty(trackProfileIndexProp, 0, nullptr);
	parameters.state.setProperty(masterProfileIndexProp, 0, nullptr);
}

juce::AudioProcessorValueTreeState::ParameterLayout
BalancerAudioProcessor::createParameterLayout()
{
	juce::AudioProcessorValueTreeState::ParameterLayout layout;

	// Match Amount: hur mycket EQ-korrigering som appliceras.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ matchAmountId, 1 },
		"Match Amount",
		juce::NormalisableRange<float>{ 0.0f, 100.0f, 0.1f },
		75.0f));

	// Stereo Match: mängden Mid/Side-korrigering.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ stereoMatchId, 1 },
		"Stereo Match",
		juce::NormalisableRange<float>{ 0.0f, 100.0f, 0.1f },
		50.0f));

	// Tilt: tonbalans från mörkare till ljusare.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ tiltId, 1 },
		"Tilt",
		juce::NormalisableRange<float>{ -6.0f, 6.0f, 0.1f },
		0.0f,
		juce::AudioParameterFloatAttributes().withLabel("dB")));

	// Auto Gain: automatisk nivåkompensering.
	layout.add(std::make_unique<juce::AudioParameterBool>(
		juce::ParameterID{ autoGainId, 1 },
		"Auto Gain",
		true));

	// Output: slutlig utgångsnivå.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ outputId, 1 },
		"Output",
		juce::NormalisableRange<float>{ -12.0f, 12.0f, 0.1f },
		0.0f,
		juce::AudioParameterFloatAttributes().withLabel("dB")));

	// Bypass: klickfri förbikoppling av DSP-motorn.
	layout.add(std::make_unique<juce::AudioParameterBool>(
		juce::ParameterID{ bypassId, 1 },
		"Bypass",
		false));

	return layout;
}

void BalancerAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
	previousLearnPositionValid = false;
	learnTransportAvailable.store(false, std::memory_order_relaxed);
	const int numChannels = juce::jmax(getTotalNumInputChannels(), getTotalNumOutputChannels());
	engine.prepare(sampleRate, samplesPerBlock, juce::jmax(1, numChannels));
}

void BalancerAudioProcessor::releaseResources()
{
	engine.releaseResources();
}

bool BalancerAudioProcessor::isBusesLayoutSupported(
	const BusesLayout& layouts) const
{
	const auto mainInput = layouts.getMainInputChannelSet();
	const auto mainOutput = layouts.getMainOutputChannelSet();

	return mainInput == mainOutput
		&& (mainInput == juce::AudioChannelSet::mono()
			|| mainInput == juce::AudioChannelSet::stereo());
}

void BalancerAudioProcessor::processBlock(
	juce::AudioBuffer<float>& buffer,
	juce::MidiBuffer&)
{
	juce::ScopedNoDenormals noDenormals;

	const auto totalNumInputChannels = getTotalNumInputChannels();
	const auto totalNumOutputChannels = getTotalNumOutputChannels();

	for (auto i = totalNumInputChannels; i < totalNumOutputChannels; ++i)
		buffer.clear(i, 0, buffer.getNumSamples());

	BalancerProcessParams params;
	params.matchAmount = parameters.getRawParameterValue(matchAmountId)->load();
	params.stereoMatch = parameters.getRawParameterValue(stereoMatchId)->load();
	params.tiltDb = parameters.getRawParameterValue(tiltId)->load();
	params.autoGain = parameters.getRawParameterValue(autoGainId)->load() >= 0.5f;
	params.outputDb = parameters.getRawParameterValue(outputId)->load();
	params.bypassed = parameters.getRawParameterValue(bypassId)->load() >= 0.5f;
	const int selection = profileSelection.load(std::memory_order_relaxed);
	params.isMasterMode = (selection & 1) != 0;
	params.profileIndex = selection >> 1;

	if (engine.isLearning() && engine.isFullLearn())
	{
		bool available = false;
		if (auto* hostPlayHead = getPlayHead())
		{
			if (auto position = hostPlayHead->getPosition())
			{
				available = true;
				params.transportPlaying = position->getIsPlaying();
				if (params.transportPlaying)
				{
					if (auto samplePosition = position->getTimeInSamples())
					{
						params.transportDiscontinuity = previousLearnPositionValid
							&& *samplePosition != expectedLearnPosition;
						expectedLearnPosition = *samplePosition + buffer.getNumSamples();
						previousLearnPositionValid = true;
					}
					else
						previousLearnPositionValid = false;
				}
				else
					previousLearnPositionValid = false;
			}
		}
		learnTransportAvailable.store(available, std::memory_order_relaxed);
		if (!available)
		{
			previousLearnPositionValid = false;
			params.transportPlaying = false;
		}
	}
	else
		previousLearnPositionValid = false;

	engine.process(buffer, params);
}

juce::AudioProcessorEditor* BalancerAudioProcessor::createEditor()
{
	return new BalancerAudioProcessorEditor(*this);
}

bool BalancerAudioProcessor::hasEditor() const
{
	return true;
}

const juce::String BalancerAudioProcessor::getName() const
{
	return JucePlugin_Name;
}

bool BalancerAudioProcessor::acceptsMidi() const { return false; }
bool BalancerAudioProcessor::producesMidi() const { return false; }
bool BalancerAudioProcessor::isMidiEffect() const { return false; }

double BalancerAudioProcessor::getTailLengthSeconds() const
{
	return 0.0;
}

int BalancerAudioProcessor::getNumPrograms() { return 1; }
int BalancerAudioProcessor::getCurrentProgram() { return 0; }

void BalancerAudioProcessor::setCurrentProgram(int) {}

const juce::String BalancerAudioProcessor::getProgramName(int)
{
	return {};
}

void BalancerAudioProcessor::changeProgramName(
	int,
	const juce::String&)
{}

void BalancerAudioProcessor::setMasterMode(bool enabled) noexcept
{
	const auto* property = enabled ? masterProfileIndexProp : trackProfileIndexProp;
	const int index = clampProfileIndex(enabled, static_cast<int>(parameters.state.getProperty(property, 0)));
	parameters.state.setProperty(masterModeProp, enabled, nullptr);
	parameters.state.setProperty(property, index, nullptr);
	parameters.state.setProperty(profileIndexProp, index, nullptr);
	profileSelection.store((index << 1) | (enabled ? 1 : 0), std::memory_order_relaxed);
}

void BalancerAudioProcessor::setProfileIndex(int index) noexcept
{
	const bool isMaster = getMasterMode();
	const int safeIndex = clampProfileIndex(isMaster, index);
	parameters.state.setProperty(isMaster ? masterProfileIndexProp : trackProfileIndexProp, safeIndex, nullptr);
	parameters.state.setProperty(profileIndexProp, safeIndex, nullptr);
	profileSelection.store((safeIndex << 1) | (isMaster ? 1 : 0), std::memory_order_relaxed);
}

int BalancerAudioProcessor::clampProfileIndex(bool isMaster, int index) const noexcept
{
	return juce::jlimit(0, juce::jmax(0, engine.getProfileCount(isMaster) - 1), index);
}

void BalancerAudioProcessor::syncModeAndProfileFromState() noexcept
{
	const bool isMaster = static_cast<bool>(parameters.state.getProperty(masterModeProp, false));
	const int legacyIndex = static_cast<int>(parameters.state.getProperty(profileIndexProp, 0));
	const int trackIndex = clampProfileIndex(false, static_cast<int>(
		parameters.state.getProperty(trackProfileIndexProp, isMaster ? 0 : legacyIndex)));
	const int masterIndex = clampProfileIndex(true, static_cast<int>(
		parameters.state.getProperty(masterProfileIndexProp, isMaster ? legacyIndex : 0)));
	parameters.state.setProperty(trackProfileIndexProp, trackIndex, nullptr);
	parameters.state.setProperty(masterProfileIndexProp, masterIndex, nullptr);
	const int index = isMaster ? masterIndex : trackIndex;
	parameters.state.setProperty(profileIndexProp, index, nullptr);
	profileSelection.store((index << 1) | (isMaster ? 1 : 0), std::memory_order_relaxed);
}

void BalancerAudioProcessor::initializeABStates()
{
	if (abStatesInitialized)
		return;

	stateA = parameters.copyState();
	stateB = stateA.createCopy();
	activeStateA = true;
	abStatesInitialized = true;
}

void BalancerAudioProcessor::switchABState()
{
	initializeABStates();

	if (activeStateA)
	{
		stateA = parameters.copyState();
		parameters.replaceState(stateB.createCopy());
		activeStateA = false;
	}
	else
	{
		stateB = parameters.copyState();
		parameters.replaceState(stateA.createCopy());
		activeStateA = true;
	}

	syncModeAndProfileFromState();
}

void BalancerAudioProcessor::getStateInformation(
	juce::MemoryBlock& destData)
{
	initializeABStates();

	// Uppdatera snapshoten för det aktiva läget precis innan host-state sparas.
	if (activeStateA)
		stateA = parameters.copyState();
	else
		stateB = parameters.copyState();

	const auto state = parameters.copyState();
	std::unique_ptr<juce::XmlElement> xml(state.createXml());

	// Spara båda A/B-lägena i pluginens host-state, inte i editorns livscykel.
	auto* abXml = xml->createNewChildElement("AB_STATES");
	abXml->setAttribute("version", 1);
	abXml->setAttribute("active", activeStateA ? "A" : "B");

	auto* stateAXml = abXml->createNewChildElement("STATE_A");
	stateAXml->addChildElement(stateA.createXml().release());

	auto* stateBXml = abXml->createNewChildElement("STATE_B");
	stateBXml->addChildElement(stateB.createXml().release());

	// Learn-profilen är plugin-data, inte en vanlig rattparameter.
	// Spara tonal stereo-profil och separat breddprofil tillsammans med APVTS-state.
	const auto learnedProfile = engine.getLearnedProfileForState();
	if (learnedProfile.isValid)
	{
		auto* profileXml = xml->createNewChildElement("LEARNED_PROFILE");
		LearnedProfileState::write(*profileXml, learnedProfile);
	}

	copyXmlToBinary(*xml, destData);
}

void BalancerAudioProcessor::setStateInformation(
	const void* data,
	int sizeInBytes)
{
	std::unique_ptr<juce::XmlElement> xml(
		getXmlFromBinary(data, sizeInBytes));

	if (xml != nullptr && xml->hasTagName(parameters.state.getType()))
	{
		AudioAnalyzer::SpectralProfile restoredProfile;
		auto* profileXml = xml->getChildByName("LEARNED_PROFILE");

		if (profileXml != nullptr)
			restoredProfile = LearnedProfileState::read(*profileXml);

		// Läs in A/B-snapshots innan privata XML-noder tas bort från APVTS-state.
		auto restoredState = juce::ValueTree::fromXml(*xml);
		auto* abXml = xml->getChildByName("AB_STATES");
		bool restoredABStates = false;

		if (abXml != nullptr && abXml->getIntAttribute("version", 0) == 1)
		{
			auto readSnapshot = [&](const juce::String& nodeName) -> juce::ValueTree
			{
				auto* wrapper = abXml->getChildByName(nodeName);
				auto* snapshotXml = wrapper != nullptr ? wrapper->getFirstChildElement() : nullptr;
				if (snapshotXml == nullptr)
					return {};

				auto snapshot = juce::ValueTree::fromXml(*snapshotXml);
				return snapshot.isValid() && snapshot.getType() == parameters.state.getType()
					? snapshot : juce::ValueTree{};
			};

			stateA = readSnapshot("STATE_A");
			stateB = readSnapshot("STATE_B");
			restoredABStates = stateA.isValid() && stateB.isValid();
			activeStateA = abXml->getStringAttribute("active", "A") != "B";
		}

		const auto profileNode = restoredState.getChildWithName("LEARNED_PROFILE");
		if (profileNode.isValid())
			restoredState.removeChild(profileNode, nullptr);
		const auto abNode = restoredState.getChildWithName("AB_STATES");
		if (abNode.isValid())
			restoredState.removeChild(abNode, nullptr);

		parameters.replaceState(restoredState);

		// Äldre sessioner saknar A/B-data. Initiera då båda från det sparade läget.
		if (!restoredABStates)
		{
			stateA = parameters.copyState();
			stateB = stateA.createCopy();
			activeStateA = true;
		}
		abStatesInitialized = true;

		engine.restoreLearnedProfile(restoredProfile);
		syncModeAndProfileFromState();
	}
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
	return new BalancerAudioProcessor();
}