#include "PluginProcessor.h"
#include "PluginEditor.h"

BalancerAudioProcessor::BalancerAudioProcessor()
	: AudioProcessor(BusesProperties()
		.withInput("Input", juce::AudioChannelSet::stereo(), true)
		.withOutput("Output", juce::AudioChannelSet::stereo(), true)),
	parameters(*this, nullptr, "BALANCER_STATE", createParameterLayout())
{
	parameters.state.setProperty(masterModeProp, false, nullptr);
	parameters.state.setProperty(profileIndexProp, 0, nullptr);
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
	const int numChannels = juce::jmax(getTotalNumInputChannels(), getTotalNumOutputChannels());
	engine.prepare(sampleRate, samplesPerBlock, juce::jmax(1, numChannels));
}

void BalancerAudioProcessor::releaseResources()
{
	engine.reset();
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
	params.isMasterMode = masterMode.load(std::memory_order_relaxed);
	params.profileIndex = profileIndex.load(std::memory_order_relaxed);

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
	masterMode.store(enabled, std::memory_order_relaxed);
	parameters.state.setProperty(masterModeProp, enabled, nullptr);
}

void BalancerAudioProcessor::setProfileIndex(int index) noexcept
{
	const int safeIndex = juce::jmax(0, index);
	profileIndex.store(safeIndex, std::memory_order_relaxed);
	parameters.state.setProperty(profileIndexProp, safeIndex, nullptr);
}

void BalancerAudioProcessor::getStateInformation(
	juce::MemoryBlock& destData)
{
	const auto state = parameters.copyState();
	std::unique_ptr<juce::XmlElement> xml(state.createXml());

	// Learn-profilen är plugin-data, inte en vanlig rattparameter.
	// Spara både Mid och Side tillsammans med APVTS-state så DAW-projektet
	// kan återskapa exakt den senast lyckade analysen.
	const auto learnedProfile = engine.getLearnedProfileForState();
	if (learnedProfile.isValid)
	{
		auto* profileXml = xml->createNewChildElement("LEARNED_PROFILE");
		profileXml->setAttribute("version", 1);

		for (int b = 0; b < AudioAnalyzer::numBands; ++b)
		{
			const auto index = static_cast<size_t>(b);
			profileXml->setAttribute("mid" + juce::String(b),
				static_cast<double>(learnedProfile.midDb[index]));
			profileXml->setAttribute("side" + juce::String(b),
				static_cast<double>(learnedProfile.sideDb[index]));
		}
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

		if (profileXml != nullptr && profileXml->getIntAttribute("version", 0) == 1)
		{
			bool isComplete = true;
			for (int b = 0; b < AudioAnalyzer::numBands; ++b)
			{
				const auto index = static_cast<size_t>(b);
				const auto midName = "mid" + juce::String(b);
				const auto sideName = "side" + juce::String(b);

				if (!profileXml->hasAttribute(midName) || !profileXml->hasAttribute(sideName))
				{
					isComplete = false;
					break;
				}

				const double midValue = profileXml->getDoubleAttribute(midName);
				const double sideValue = profileXml->getDoubleAttribute(sideName);
				if (!std::isfinite(midValue) || !std::isfinite(sideValue))
				{
					isComplete = false;
					break;
				}

				restoredProfile.midDb[index] = static_cast<float>(midValue);
				restoredProfile.sideDb[index] = static_cast<float>(sideValue);
			}
			restoredProfile.isValid = isComplete;
		}

		// Läs XML till en ValueTree och ta bort vår privata profilnod innan
		// trädet skickas till APVTS. Då behöver vi inte kopiera XmlElement.
		auto restoredState = juce::ValueTree::fromXml(*xml);
		const auto profileNode = restoredState.getChildWithName("LEARNED_PROFILE");
		if (profileNode.isValid())
			restoredState.removeChild(profileNode, nullptr);

		parameters.replaceState(restoredState);

		// Återställ den sparade Learn-profilen till analysmotorn.
		// Utan detta lästes profilen ur XML men användes aldrig av DSP-motorn.
		engine.restoreLearnedProfile(restoredProfile);

		// ValueTree restore sker utanför processBlock; spegla UI-state till atomics.
		masterMode.store(static_cast<bool>(parameters.state.getProperty(masterModeProp, false)), std::memory_order_relaxed);
		profileIndex.store(juce::jmax(0, static_cast<int>(parameters.state.getProperty(profileIndexProp, 0))), std::memory_order_relaxed);
	}
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
	return new BalancerAudioProcessor();
}