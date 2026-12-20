#include "PluginEditor.h"

void BalancerAudioProcessorEditor::LearnButton::mouseDown(const juce::MouseEvent& event)
{
	popupGesture = event.mods.isPopupMenu();
	if (!popupGesture)
		TextButton::mouseDown(event);
}

void BalancerAudioProcessorEditor::LearnButton::mouseUp(const juce::MouseEvent& event)
{
	if (popupGesture)
	{
		popupGesture = false;
		if (isEnabled() && getLocalBounds().contains(event.getPosition()) && onShowMenu)
			onShowMenu();
		return;
	}
	TextButton::mouseUp(event);
}

bool BalancerAudioProcessorEditor::LearnButton::keyPressed(const juce::KeyPress& key)
{
	if (isEnabled() && key.isKeyCode(juce::KeyPress::F10Key) && key.getModifiers().isShiftDown())
	{
		if (onShowMenu)
			onShowMenu();
		return true;
	}
	return TextButton::keyPressed(key);
}

std::unique_ptr<juce::AccessibilityHandler>
BalancerAudioProcessorEditor::LearnButton::createAccessibilityHandler()
{
	struct Handler : juce::AccessibilityHandler
	{
		Handler(LearnButton& button, juce::AccessibilityActions actions)
			: AccessibilityHandler(button, juce::AccessibilityRole::button, std::move(actions)), owner(button) {}
		juce::AccessibleState getCurrentState() const override
		{
			auto state = AccessibilityHandler::getCurrentState().withExpandable();
			return owner.menuOpen ? state.withExpanded() : state.withCollapsed();
		}
		LearnButton& owner;
	};
	juce::AccessibilityActions actions;
	actions.addAction(juce::AccessibilityActionType::press, [this] { if (isEnabled()) triggerClick(); });
	actions.addAction(juce::AccessibilityActionType::showMenu, [this]
		{ if (isEnabled() && onShowMenu) onShowMenu(); });
	return std::make_unique<Handler>(*this, std::move(actions));
}

BalancerAudioProcessorEditor::BalancerAudioProcessorEditor(BalancerAudioProcessor& processor)
	: AudioProcessorEditor(&processor),
	audioProcessor(processor)
{
	setLookAndFeel(&balancerLookAndFeel);

	auto& apvts = audioProcessor.getParameters();

	// Läs in sparat Track/Master-läge och vald profil från APVTS state.
	isMasterMode = audioProcessor.getMasterMode();

	// A/B-state ägs av processorn och återställs från DAW-sessionens plugin-state.
	audioProcessor.initializeABStates();
	isStateA = audioProcessor.isStateAActive();

	// --- HEADER: TRACK / MASTER ---
	trackModeButton.setClickingTogglesState(false);
	masterModeButton.setClickingTogglesState(false);
	trackModeButton.getProperties().set("pill", true);
	masterModeButton.getProperties().set("pill", true);
	trackModeButton.setToggleState(!isMasterMode, juce::dontSendNotification);
	masterModeButton.setToggleState(isMasterMode, juce::dontSendNotification);

	trackModeButton.onClick = [this]
		{
			isMasterMode = false;
			audioProcessor.setMasterMode(false);
			trackModeButton.setToggleState(true, juce::dontSendNotification);
			masterModeButton.setToggleState(false, juce::dontSendNotification);
			updateProfileList();
			repaint();
		};

	masterModeButton.onClick = [this]
		{
			isMasterMode = true;
			audioProcessor.setMasterMode(true);
			trackModeButton.setToggleState(false, juce::dontSendNotification);
			masterModeButton.setToggleState(true, juce::dontSendNotification);
			updateProfileList();
			repaint();
		};

	addAndMakeVisible(trackModeButton);
	addAndMakeVisible(masterModeButton);

	// --- HEADER: POWER & A/B ---
	powerButton.setClickingTogglesState(true);
	bypassAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
		apvts, BalancerAudioProcessor::bypassId, powerButton);
	powerButton.onClick = [this] { handleBypassClicked(); };
	addAndMakeVisible(powerButton);
	handleBypassClicked(); // Synka initialt UI-tillstånd mot APVTS

	abButton.setToggleState(true, juce::dontSendNotification);
	abButton.setButtonText(""); // Texten ritas skarpt med aktiv halva i paintOverChildren
	abButton.getProperties().set("isABButton", true);
	abButton.getProperties().set("isStateA", isStateA);
	abButton.onClick = [this] { handleABClicked(); };
	addAndMakeVisible(abButton);

	// --- REFERENCE PROFILE ---
	profileComboBox.setJustificationType(juce::Justification::centred);
	updateProfileList();

	profileComboBox.onChange = [this]
		{
			audioProcessor.setProfileIndex(profileComboBox.getSelectedItemIndex());
			displayedProfileIndex = audioProcessor.getProfileIndex();
			profileComboBox.resized();
		};

	addAndMakeVisible(profileComboBox);

	prevProfileButton.onClick = [this]
		{
			int idx = profileComboBox.getSelectedItemIndex();
			int count = profileComboBox.getNumItems();
			if (count > 0)
				profileComboBox.setSelectedItemIndex((idx - 1 + count) % count);
		};

	nextProfileButton.onClick = [this]
		{
			int idx = profileComboBox.getSelectedItemIndex();
			int count = profileComboBox.getNumItems();
			if (count > 0)
				profileComboBox.setSelectedItemIndex((idx + 1) % count);
		};

	addAndMakeVisible(prevProfileButton);
	addAndMakeVisible(nextProfileButton);

	// --- LEARN BUTTON ---
	learnButton.getProperties().set("isLearnButton", true);
	learnButton.onClick = [this] { handleLearnClicked(); };
	learnButton.onShowMenu = [this] { showLearnModeMenu(); };
	addAndMakeVisible(learnButton);
	finishLearnButton.getProperties().set("pill", true);
	finishLearnButton.setTitle("Finish Full Learn");
	finishLearnButton.setDescription("Finish Full Learn and apply the new profile when valid.");
	finishLearnButton.onClick = [this] { handleFinishLearnClicked(); };
	addChildComponent(finishLearnButton);
	updateLearnControls();

	profileCreatorButton.onClick = [this] { handleProfileCreatorClicked(); };
	addAndMakeVisible(profileCreatorButton);

	profileCreatorComponent.onClose = [this]
	{
		profileCreatorComponent.setVisible(false);
	};
	profileCreatorComponent.onSave = [this](bool isMasterProfile,
		const ProfileAnalyzer::ProfileResult& result,
		const juce::String& name, const juce::String& description)
	{
		auto& engine = audioProcessor.getEngine();
		juce::StringArray acceptedTrackNames;
		juce::StringArray skippedTrackDetails;
		int analyzedFrames = 0;
		for (const auto& track : result.tracks)
		{
			if (track.isValid)
			{
				acceptedTrackNames.add(track.fileName);
				analyzedFrames += track.analyzedFrames;
			}
			else
			{
				skippedTrackDetails.add(track.fileName + ": " + track.error);
			}
		}

		if (!engine.addUserProfile(isMasterProfile, name, description, result.stereoDb, result.widthDb,
			acceptedTrackNames, skippedTrackDetails, analyzedFrames,
			static_cast<int>(result.tracks.size())))
			return false;

		isMasterMode = isMasterProfile;
		audioProcessor.setMasterMode(isMasterProfile);
		trackModeButton.setToggleState(!isMasterProfile, juce::dontSendNotification);
		masterModeButton.setToggleState(isMasterProfile, juce::dontSendNotification);
		const int newProfileIndex = engine.getProfileCount(isMasterProfile) - 1;
		audioProcessor.setProfileIndex(newProfileIndex);
		updateProfileList();
		return true;
	};
	addChildComponent(profileCreatorComponent);

	// --- SLIDERS & ATTACHMENTS ---
	auto setupKnob = [this](juce::Slider& slider, bool isBipolar, double defaultValue)
		{
			slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
			slider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
			slider.setRotaryParameters(juce::MathConstants<float>::pi * 1.25f,
				juce::MathConstants<float>::pi * 2.75f, true);
			slider.getProperties().set("bipolar", isBipolar);
			slider.setDoubleClickReturnValue(true, defaultValue);
			addAndMakeVisible(slider);
		};

	setupKnob(matchSlider, false, 75.0);
	setupKnob(stereoMatchSlider, false, 50.0);
	setupKnob(tiltSlider, true, 0.0);
	setupKnob(outputSlider, true, 0.0);

	matchAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, BalancerAudioProcessor::matchAmountId, matchSlider);
	stereoMatchAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, BalancerAudioProcessor::stereoMatchId, stereoMatchSlider);
	tiltAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, BalancerAudioProcessor::tiltId, tiltSlider);
	outputAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, BalancerAudioProcessor::outputId, outputSlider);

	// --- AUTO GAIN ---
	autoGainButton.setClickingTogglesState(true);
	autoGainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, BalancerAudioProcessor::autoGainId, autoGainButton);
	addAndMakeVisible(autoGainButton);

	// --- VÄRDE-ETIKETTER ---
	auto setupValueLabel = [this](juce::Label& label, juce::Colour col = BalancerTheme::textSecondary)
		{
			label.setJustificationType(juce::Justification::centred);
			label.setColour(juce::Label::textColourId, col);
			label.setFont(juce::FontOptions(12.5f, juce::Font::bold));
			addAndMakeVisible(label);
		};

	setupValueLabel(matchValueLabel, BalancerTheme::textPrimary);
	setupValueLabel(stereoMatchValueLabel, BalancerTheme::textSecondary);

	setupValueLabel(tiltValueLabel, BalancerTheme::textPrimary);
	setupValueLabel(outputValueLabel, BalancerTheme::textPrimary);

	autoGainStatusLabel.setJustificationType(juce::Justification::centred);
	autoGainStatusLabel.setColour(juce::Label::textColourId, BalancerTheme::textMuted);
	autoGainStatusLabel.setFont(juce::FontOptions(10.0f, juce::Font::bold));
	addAndMakeVisible(autoGainStatusLabel);

	// Uppdatera textetiketter och glödringar vid rattvridning
	matchSlider.onValueChange = [this]
		{
			matchValueLabel.setText(juce::String(juce::roundToInt(matchSlider.getValue())) + "%", juce::dontSendNotification);
			repaint(mainArea); // Uppdatera de yttre ljusringarna runt MATCH
		};
	stereoMatchSlider.onValueChange = [this]
		{
			stereoMatchValueLabel.setText(juce::String(juce::roundToInt(stereoMatchSlider.getValue())) + "%", juce::dontSendNotification);
		};
	tiltSlider.onValueChange = [this]
		{
			float v = (float)tiltSlider.getValue();
			juce::String prefix = v > 0.05f ? "+" : "";
			tiltValueLabel.setText(prefix + juce::String(v, 1) + " dB", juce::dontSendNotification);
		};
	outputSlider.onValueChange = [this]
		{
			float v = (float)outputSlider.getValue();
			juce::String prefix = v > 0.05f ? "+" : "";
			outputValueLabel.setText(prefix + juce::String(v, 1) + " dB", juce::dontSendNotification);
		};

	// Trigga initial värdevisning
	matchSlider.onValueChange();
	stereoMatchSlider.onValueChange();
	tiltSlider.onValueChange();
	outputSlider.onValueChange();

	setSize(420, 680);
	startTimerHz(30);
}

BalancerAudioProcessorEditor::~BalancerAudioProcessorEditor()
{
	stopTimer();

	setLookAndFeel(nullptr);
}

void BalancerAudioProcessorEditor::updateProfileList()
{
	profileComboBox.clear(juce::dontSendNotification);

	const auto& engine = audioProcessor.getEngine();
	const int profileCount = engine.getProfileCount(isMasterMode);
	for (int index = 0; index < profileCount; ++index)
		profileComboBox.addItem(engine.getProfileName(isMasterMode, index), index + 1);

	if (profileCount > 0)
		profileComboBox.setSelectedItemIndex(audioProcessor.getProfileIndex(), juce::dontSendNotification);
	displayedProfileIndex = audioProcessor.getProfileIndex();
	profileComboBox.resized();
}

void BalancerAudioProcessorEditor::updateLearnControls()
{
	auto& engine = audioProcessor.getEngine();
	const bool learning = engine.isLearning();
	fullLearnSelected = learning ? engine.isFullLearn()
		: static_cast<bool>(audioProcessor.getParameters().state.getProperty(
			BalancerAudioProcessor::fullLearnModeProp, false));

	const juce::String modeName = fullLearnSelected ? "Full Learn" : "Quick Learn";
	learnButton.setEnabled(!isBypassed);
	learnButton.setTitle(learning ? "Cancel " + modeName : "Start " + modeName);
	learnButton.setTooltip(learning ? "Click to cancel and keep the previous profile. Cancellation may be too late once publication begins. Right-click or press Shift+F10 for modes; mode selection is locked during Learn."
		: fullLearnSelected ? "Click to start Full Learn; play the mix, then click the checkmark to finish. Right-click or press Shift+F10 for modes."
		: "Click to start Quick Learn (five seconds). Right-click or press Shift+F10 for modes. Full Learn is recommended for a representative profile.");
	learnButton.setDescription(learnButton.getTooltip());
	learnButton.getProperties().set("isLearning", learning);

	const bool showFinish = learning && engine.isFullLearn();
	finishLearnButton.setVisible(showFinish);
	finishLearnButton.setEnabled(!isBypassed && showFinish && !engine.isFinishingLearn());
	finishLearnButton.setTooltip(engine.isFinishingLearn()
		? "Finishing Full Learn. Playback may be needed to apply the profile."
		: "Finish Full Learn and save the valid profile.");
}

void BalancerAudioProcessorEditor::handleLearnClicked()
{
	if (isBypassed)
		return;

	auto& engine = audioProcessor.getEngine();

	if (engine.isLearning())
	{
		if (engine.stopLearn())
		{
			learnState = engine.hasLearnedProfile() ? LearnState::Learned : LearnState::Idle;
			learnProgress = 0.0f;
			learnFailureTicks = 0;
			learnCancelTooLateTicks = 0;
		}
		else
			learnCancelTooLateTicks = 90;
	}
	else if (learnState == LearnState::Listening)
	{
		learnCancelTooLateTicks = 90;
	}
	else
	{
		learnCancelTooLateTicks = 0;
		engine.clearLearnResult();
		if (fullLearnSelected)
			engine.startFullLearn(!isMasterMode);
		else
			engine.startLearn(!isMasterMode);
		learnState = LearnState::Listening;
		learnProgress = 0.0f;
		learnFailureTicks = 0;
	}

	updateLearnControls();
	repaint();
}

bool BalancerAudioProcessorEditor::canChangeLearnMode() const
{
	return !isBypassed && !audioProcessor.getEngine().isLearning() && learnState != LearnState::Listening;
}

juce::PopupMenu BalancerAudioProcessorEditor::createLearnModeMenu() const
{
	juce::PopupMenu menu;
	const bool enabled = canChangeLearnMode();
	const bool full = audioProcessor.getEngine().isLearning()
		? audioProcessor.getEngine().isFullLearn()
		: static_cast<bool>(audioProcessor.getParameters().state.getProperty(
			BalancerAudioProcessor::fullLearnModeProp, false));
	menu.addItem(1, "Full Learn (recommended)", enabled, full);
	menu.addItem(2, "Quick Learn (5 seconds)", enabled, !full);
	return menu;
}

void BalancerAudioProcessorEditor::showLearnModeMenu()
{
	if (isBypassed || learnButton.menuOpen)
		return;
	auto menu = createLearnModeMenu();
	learnButton.menuOpen = true;
	juce::Component::SafePointer<BalancerAudioProcessorEditor> safeThis(this);
	menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&learnButton),
		[safeThis](int result)
		{
			if (safeThis != nullptr)
			{
				safeThis->learnButton.menuOpen = false;
				safeThis->applyLearnModeSelection(result);
			}
		});
}

void BalancerAudioProcessorEditor::applyLearnModeSelection(int result)
{
	if (!canChangeLearnMode() || (result != 1 && result != 2))
		return;
	audioProcessor.getParameters().state.setProperty(
		BalancerAudioProcessor::fullLearnModeProp, result == 1, nullptr);
	updateLearnControls();
	repaint();
}

void BalancerAudioProcessorEditor::handleFinishLearnClicked()
{
	auto& engine = audioProcessor.getEngine();
	if (!isBypassed && engine.isLearning() && engine.isFullLearn() && !engine.isFinishingLearn())
		engine.finishLearn();
	updateLearnControls();
	repaint();
}

void BalancerAudioProcessorEditor::handleProfileCreatorClicked()
{
	profileCreatorComponent.setMasterMode(isMasterMode);
	profileCreatorComponent.setBounds(getLocalBounds());
	profileCreatorComponent.setVisible(true);
	profileCreatorComponent.toFront(true);
}

void BalancerAudioProcessorEditor::handleABClicked()
{
	audioProcessor.switchABState();
	isStateA = audioProcessor.isStateAActive();

	isMasterMode = audioProcessor.getMasterMode();

	trackModeButton.setToggleState(!isMasterMode, juce::dontSendNotification);
	masterModeButton.setToggleState(isMasterMode, juce::dontSendNotification);
	updateProfileList();

	abButton.getProperties().set("isStateA", isStateA);
	abButton.repaint();

	// Uppdatera etiketter och bypass-status efter byte
	matchSlider.onValueChange();
	stereoMatchSlider.onValueChange();
	tiltSlider.onValueChange();
	outputSlider.onValueChange();
	handleBypassClicked();
}

void BalancerAudioProcessorEditor::handleBypassClicked()
{
	isBypassed = powerButton.getToggleState();

	bool active = !isBypassed;
	matchSlider.setEnabled(active);
	stereoMatchSlider.setEnabled(active);
	tiltSlider.setEnabled(active);
	outputSlider.setEnabled(active);
	autoGainButton.setEnabled(active);
	updateLearnControls();
	profileComboBox.setEnabled(active);
	prevProfileButton.setEnabled(active);
	nextProfileButton.setEnabled(active);

	repaint();
}

void BalancerAudioProcessorEditor::timerCallback()
{
	animPhase += 0.14f;

	// Synka UI om bypass ändrats via DAW-automation eller preset-laddning
	if (isBypassed != powerButton.getToggleState())
		handleBypassClicked();

	const bool processorMasterMode = audioProcessor.getMasterMode();
	const int processorProfileIndex = audioProcessor.getProfileIndex();
	if (isMasterMode != processorMasterMode || displayedProfileIndex != processorProfileIndex)
	{
		isMasterMode = processorMasterMode;
		trackModeButton.setToggleState(!isMasterMode, juce::dontSendNotification);
		masterModeButton.setToggleState(isMasterMode, juce::dontSendNotification);
		updateProfileList();
	}

	auto& engine = audioProcessor.getEngine();

	// Synka Learn-status. Misslyckad analys visas tydligt även om en äldre
	// giltig profil finns kvar och fortsätter användas av DSP-motorn.
	const auto learnResult = engine.getLearnResult();
	if (learnCancelTooLateTicks > 0 && --learnCancelTooLateTicks == 0)
		repaint(learnButton.getBounds());
	updateLearnControls();
	if (engine.isLearning())
	{
		learnState = LearnState::Listening;
		learnProgress = engine.getLearnProgress();
		learnActiveSeconds = engine.getActiveLearnSeconds();
		learnButton.getProperties().set("isLearning", true);
		repaint(learnButton.getBounds());
	}
	else if (learnResult == AudioAnalyzer::LearnResult::FailedNoSignal
		|| learnResult == AudioAnalyzer::LearnResult::FailedOverrun
		|| learnResult == AudioAnalyzer::LearnResult::FailedInvalidData)
	{
		const auto failureState = learnResult == AudioAnalyzer::LearnResult::FailedOverrun
			? LearnState::FailedOverrun : learnResult == AudioAnalyzer::LearnResult::FailedInvalidData
				? LearnState::FailedInvalidData : LearnState::Failed;
		if (learnState != failureState)
		{
			learnState = failureState;
			learnFailureTicks = 90; // Visa felmeddelandet i cirka tre sekunder.
			learnProgress = 0.0f;
			learnButton.getProperties().set("isLearning", false);
			repaint(learnButton.getBounds());
		}
		else if (--learnFailureTicks <= 0)
		{
			engine.clearLearnResult();
			learnState = engine.hasLearnedProfile() ? LearnState::Learned : LearnState::Idle;
			learnButton.getProperties().set("isLearning", false);
			repaint(learnButton.getBounds());
		}
	}
	else if (learnResult == AudioAnalyzer::LearnResult::Succeeded || engine.hasLearnedProfile())
	{
		if (learnState != LearnState::Learned)
		{
			learnState = LearnState::Learned;
			learnProgress = 1.0f;
			learnButton.getProperties().set("isLearning", false);
			repaint(learnButton.getBounds());
		}
	}
	else if (learnState != LearnState::Idle)
	{
		learnState = LearnState::Idle;
		learnProgress = 0.0f;
		learnButton.getProperties().set("isLearning", false);
		repaint(learnButton.getBounds());
	}

	// Läs riktiga realtidsnivåer (IN och OUT) samt Auto Gain-kompensation från BalancerEngine
	inMeterLevelL = engine.getInputLevelL();
	inMeterLevelR = engine.getInputLevelR();
	meterLevelL = engine.getOutputLevelL();
	meterLevelR = engine.getOutputLevelR();

	if (autoGainButton.getToggleState() && !isBypassed)
	{
		const float compDb = engine.getAutoGainCompDb();
		const juce::String prefix = compDb > 0.05f ? "+" : "";
		autoGainStatusLabel.setText(prefix + juce::String(compDb, 1) + " dB COMP", juce::dontSendNotification);
	}
	else
	{
		autoGainStatusLabel.setText(isBypassed ? "BYPASSED" : "OFF", juce::dontSendNotification);
	}

	repaint(meterLeftRect);
	repaint(meterRightRect);
}

void BalancerAudioProcessorEditor::paint(juce::Graphics& g)
{
	auto bounds = getLocalBounds().toFloat();

	// 1. Huvudbakgrund i djup indigo med subtil vinjettering
	juce::ColourGradient bgGrad(BalancerTheme::bgLight, bounds.getCentreX(), bounds.getCentreY() * 0.75f,
		BalancerTheme::bgDark, 0.0f, 0.0f, true);
	g.setGradientFill(bgGrad);
	g.fillAll();

	// Subtil magenta-cyan toppglöd i bakgrunden
	{
		juce::ColourGradient topGlow(
			BalancerTheme::purpleMid.withAlpha(0.14f), bounds.getCentreX() * 0.6f, 0.0f,
			juce::Colours::transparentBlack, bounds.getCentreX(), 220.0f, false);
		g.setGradientFill(topGlow);
		g.fillRect(0, 0, getWidth(), 220);
	}

	// Hjälpfunktion för att rita fasade avdelare
	auto drawDivider = [&g](int yPos, int width)
		{
			g.setColour(BalancerTheme::dividerDark);
			g.drawHorizontalLine(yPos, 0.0f, (float)width);
			g.setColour(BalancerTheme::dividerLight);
			g.drawHorizontalLine(yPos + 1, 0.0f, (float)width);
		};

	drawDivider(headerArea.getBottom(), getWidth());
	drawDivider(profileArea.getBottom(), getWidth());
	drawDivider(mainArea.getBottom(), getWidth());
	drawDivider(bottomArea.getBottom(), getWidth());

	// --- HEADER: ALTERED SOUND / BALANCER (utan ikon) ---
	{
		auto logoZone = headerArea.withTrimmedLeft(18).withWidth(155);

		const juce::Font brandFont(juce::FontOptions(8.5f, juce::Font::bold));
		const juce::Font baseLogoFont(juce::FontOptions(15.5f, juce::Font::bold));
		const float brandWidth = juce::GlyphArrangement::getStringWidth(brandFont, "ALTERED SOUND");
		const float logoWidth = juce::GlyphArrangement::getStringWidth(baseLogoFont, "BALANCER");
		const auto logoFont = logoWidth > 0.0f
			? baseLogoFont.withHeight(baseLogoFont.getHeight() * brandWidth / logoWidth) : baseLogoFont;
		const int brandHeight = juce::roundToInt(std::ceil(brandFont.getHeight()));
		const int logoHeight = juce::roundToInt(std::ceil(logoFont.getHeight()));
		const int logoGap = 2;
		const int brandY = headerArea.getCentreY() - (brandHeight + logoGap + logoHeight) / 2 + 2;
		const int logoY = brandY + brandHeight + logoGap - 4;

		g.setColour(BalancerTheme::textSecondary);
		g.setFont(brandFont);
		g.drawText("ALTERED SOUND", logoZone.getX(), brandY, 145, brandHeight, juce::Justification::left);

		if (!isBypassed)
		{
			juce::ColourGradient titleGrad(
				BalancerTheme::magentaActive, (float)logoZone.getX(), (float)logoY,
				BalancerTheme::cyanBright, (float)logoZone.getX(), (float)(logoY + logoHeight), false);
			g.setGradientFill(titleGrad);
		}
		else
		{
			g.setColour(BalancerTheme::textMuted);
		}
		g.setFont(logoFont);
		g.drawText("BALANCER", logoZone.getX(), logoY, 145, logoHeight, juce::Justification::left);
	}

	// Separata nedsänkta ramar runt TRACK och MASTER.
	{
		for (const auto buttonBounds : { trackModeButton.getBounds(), masterModeButton.getBounds() })
		{
			const auto frame = buttonBounds.expanded(2).toFloat();
			g.setColour(BalancerTheme::panelRecessed);
			g.fillRoundedRectangle(frame, frame.getHeight() * 0.5f);
			g.setColour(BalancerTheme::dividerLight);
			g.drawRoundedRectangle(frame, frame.getHeight() * 0.5f, 1.0f);
		}
	}

	// --- SEKTION 1: REFERENCE PROFILE PANEL ---
	{
		auto box = profileBoxRect.toFloat();
		g.setColour(juce::Colours::black.withAlpha(0.42f));
		g.fillRoundedRectangle(box.translated(0.0f, 3.0f), 8.0f);

		g.setColour(BalancerTheme::panelRaised);
		g.fillRoundedRectangle(box, 8.0f);

		g.setColour(BalancerTheme::dividerLight);
		g.drawRoundedRectangle(box, 8.0f, 1.0f);

		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
		g.drawText("REFERENCE PROFILE", profileBoxRect.getX(), profileBoxRect.getY() + 7, profileBoxRect.getWidth(), 16, juce::Justification::centred);
	}

	// --- SEKTION 2: DYNAMISKA LJUSRINGAR RUNT MATCH + TEXTER ---
	{
		auto mb = matchSlider.getBounds().toFloat();
		float cx = mb.getCentreX();
		float cy = mb.getCentreY();
		float matchNorm = isBypassed ? 0.0f : juce::jlimit(0.0f, 1.0f, (float)matchSlider.getValue() / 100.0f);

		// Yttre koncentriska ljusringar (lyser upp starkare ju mer MATCH dras på)
		float innerHaloR = mb.getWidth() * 0.54f;
		float outerHaloR = mb.getWidth() * 0.66f;

		// Vänster och höger båg-segment (Magenta till vänster, Cyan till höger)
		if (!isBypassed && matchNorm > 0.02f)
		{
			juce::Path leftGlowArc, rightGlowArc;
			leftGlowArc.addCentredArc(cx, cy, innerHaloR, innerHaloR, 0.0f,
				juce::MathConstants<float>::pi * 1.18f, juce::MathConstants<float>::pi * 1.82f, true);
			rightGlowArc.addCentredArc(cx, cy, innerHaloR, innerHaloR, 0.0f,
				juce::MathConstants<float>::pi * 0.18f, juce::MathConstants<float>::pi * 0.82f, true);

			g.setColour(BalancerTheme::magentaActive.withAlpha(0.32f * matchNorm));
			g.strokePath(leftGlowArc, juce::PathStrokeType(9.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
			g.setColour(BalancerTheme::cyanActive.withAlpha(0.32f * matchNorm));
			g.strokePath(rightGlowArc, juce::PathStrokeType(9.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

			// Skarpa lysande inre bågar
			g.setColour(BalancerTheme::magentaActive.withAlpha(0.15f + 0.85f * matchNorm));
			g.strokePath(leftGlowArc, juce::PathStrokeType(2.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
			g.setColour(BalancerTheme::cyanBright.withAlpha(0.15f + 0.85f * matchNorm));
			g.strokePath(rightGlowArc, juce::PathStrokeType(2.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
		}

		// Yttre tunna tekniska bågar + horisontella linjer
		juce::Path outerLeftArc, outerRightArc;
		outerLeftArc.addCentredArc(cx, cy, outerHaloR, outerHaloR, 0.0f,
			juce::MathConstants<float>::pi * 1.24f, juce::MathConstants<float>::pi * 1.76f, true);
		outerRightArc.addCentredArc(cx, cy, outerHaloR, outerHaloR, 0.0f,
			juce::MathConstants<float>::pi * 0.24f, juce::MathConstants<float>::pi * 0.76f, true);

		g.setColour(BalancerTheme::magentaActive.withAlpha(0.18f + 0.45f * matchNorm));
		g.strokePath(outerLeftArc, juce::PathStrokeType(1.3f));
		g.drawLine(24.0f, cy, cx - outerHaloR, cy, 1.1f);

		g.setColour(BalancerTheme::cyanActive.withAlpha(0.18f + 0.45f * matchNorm));
		g.strokePath(outerRightArc, juce::PathStrokeType(1.3f));
		g.drawLine(cx + outerHaloR, cy, (float)getWidth() - 24.0f, cy, 1.1f);

		// MATCH etiketter
		g.setColour(BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
		g.drawText("0%", (int)mb.getX() - 6, (int)mb.getBottom() - 20, 36, 16, juce::Justification::centred);
		g.drawText("100%", (int)mb.getRight() - 30, (int)mb.getBottom() - 20, 42, 16, juce::Justification::centred);

		if (!isBypassed)
		{
			juce::ColourGradient matchTitleGrad(
				BalancerTheme::magentaActive, (float)getWidth() * 0.40f, mb.getBottom() - 2.0f,
				BalancerTheme::cyanBright, (float)getWidth() * 0.60f, mb.getBottom() + 18.0f, false);
			g.setGradientFill(matchTitleGrad);
		}
		else
		{
			g.setColour(BalancerTheme::textMuted);
		}
		g.setFont(juce::FontOptions(18.0f, juce::Font::bold));
		g.drawText("MATCH", 0, (int)mb.getBottom() - 2, getWidth(), 22, juce::Justification::centred);

		g.setColour(BalancerTheme::cyanBright.withAlpha(0.85f));
		g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
		g.drawText("PROPORTIONAL MATCHING AMOUNT", 0, (int)mb.getBottom() + 18, getWidth(), 14, juce::Justification::centred);

		// STEREO MATCH etiketter
		auto sb = stereoMatchSlider.getBounds();
		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
		g.drawText("STEREO MATCH", 0, sb.getY() - 18, getWidth(), 16, juce::Justification::centred);
	}

	// --- SEKTION 3: TILT & OUTPUT ETIKETTER ---
	{
		auto tb = tiltSlider.getBounds();
		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(12.0f, juce::Font::bold));
		g.drawText("TILT", tb.getX() - 10, tb.getY() - 20, tb.getWidth() + 20, 16, juce::Justification::centred);

		g.setColour(BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
		g.drawText("DARK", tb.getX() - 36, tb.getCentreY() - 7, 36, 14, juce::Justification::right);
		g.drawText("BRIGHT", tb.getRight(), tb.getCentreY() - 7, 44, 14, juce::Justification::left);

		g.setColour(BalancerTheme::textMuted);
		g.drawText("-6dB", tb.getX() - 14, tb.getBottom() - 12, 34, 12, juce::Justification::centred);
		g.drawText("+6dB", tb.getRight() - 20, tb.getBottom() - 12, 34, 12, juce::Justification::centred);

		auto ob = outputSlider.getBounds();
		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(12.0f, juce::Font::bold));
		g.drawText("OUTPUT", ob.getX() - 10, ob.getY() - 20, ob.getWidth() + 20, 16, juce::Justification::centred);

		g.setColour(BalancerTheme::textMuted);
		g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
		g.drawText("-12 dB", ob.getX() - 18, ob.getBottom() - 12, 38, 12, juce::Justification::centred);
		g.drawText("+12 dB", ob.getRight() - 20, ob.getBottom() - 12, 38, 12, juce::Justification::centred);

		// Diskreta IN / OUT-etiketter precis ovanför LED-stereomätarna
		g.setFont(juce::FontOptions(7.5f, juce::Font::bold));
		g.drawText("IN", meterLeftRect.getX() - 4, meterLeftRect.getY() - 12, meterLeftRect.getWidth() + 8, 10, juce::Justification::centred);
		g.drawText("OUT", meterRightRect.getX() - 4, meterRightRect.getY() - 12, meterRightRect.getWidth() + 8, 10, juce::Justification::centred);
	}

	// --- SEGMENTERADE LED-STEREOMÄTARE RUNT OUTPUT (Vänster = IN, Höger = OUT) ---
	auto drawSegmentedStereoMeter = [&g](juce::Rectangle<int> area, float levelL, float levelR)
		{
			const int barW = 4;
			const int gap = 3;
			const int totalW = barW * 2 + gap;
			const int startX = area.getCentreX() - totalW / 2;
			const int numSegments = 12;
			const float segGap = 1.5f;
			const float segH = ((float)area.getHeight() - segGap * (numSegments - 1)) / (float)numSegments;

			float levels[2] = { levelL, levelR };
			for (int ch = 0; ch < 2; ++ch)
			{
				float x = (float)(startX + ch * (barW + gap));
				float val = juce::jlimit(0.0f, 1.0f, levels[ch]);

				for (int s = 0; s < numSegments; ++s)
				{
					// s = 0 är längst ner, s = numSegments - 1 är högst upp
					float segProp = (float)(s + 1) / (float)numSegments;
					float y = (float)area.getBottom() - (float)(s + 1) * segH - (float)s * segGap;
					juce::Rectangle<float> segRect(x, y, (float)barW, segH);

					bool isLit = val >= (segProp - (0.5f / (float)numSegments));
					if (isLit)
					{
						juce::Colour segCol = BalancerTheme::meterGreen;
						if (s >= numSegments - 3)
							segCol = BalancerTheme::meterTop;
						else if (s >= numSegments - 5)
							segCol = BalancerTheme::meterYellow;

						g.setColour(segCol);
					}
					else
					{
						g.setColour(BalancerTheme::panelRecessed);
					}

					g.fillRoundedRectangle(segRect, 1.0f);
				}
			}
		};

	drawSegmentedStereoMeter(meterLeftRect, inMeterLevelL, inMeterLevelR);
	drawSegmentedStereoMeter(meterRightRect, meterLevelL, meterLevelR);

	// --- FOOTER ---
	g.setColour(BalancerTheme::textMuted);
	g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
	g.drawText("ALTERED SOUND  //  BALANCER  //  v1.0.0", footerArea, juce::Justification::centred);
}

std::pair<juce::String, juce::String> BalancerAudioProcessorEditor::getLearnStatusText() const
{
	if (learnCancelTooLateTicks > 0)
		return { "TOO LATE TO CANCEL", "CHECK PROFILE STATUS" };
	if (learnState == LearnState::Listening)
	{
		const auto& engine = audioProcessor.getEngine();
		if (engine.isFullLearn())
			return { "CANCEL FULL", engine.isLearnReadyToApply() ? "PLAY TO APPLY"
				: engine.isFinishingLearn() ? "FINALIZING..."
				: !audioProcessor.hasLearnTransportInfo() ? "NO HOST TRANSPORT"
				: "~" + juce::String(learnActiveSeconds, 1) + "s ACTIVE AUDIO" };

		const int secsLeft = juce::jmax(1, 5 - (int)(learnProgress * 5.0f));
		return { "CANCEL QUICK", "QUICK: " + juce::String(secsLeft) + "s" };
	}
	if (learnState == LearnState::Failed)
		return { "NO USABLE SIGNAL", "CHECK INPUT LEVEL" };
	if (learnState == LearnState::FailedOverrun)
		return { "LEARN OVERRUN", "SYSTEM BUSY / TRY AGAIN" };
	if (learnState == LearnState::FailedInvalidData)
		return { "INVALID AUDIO", "CHECK INPUT / TRY AGAIN" };
	return { fullLearnSelected ? "FULL LEARN" : "QUICK LEARN",
		learnState == LearnState::Learned ? "PROFILE READY"
		: fullLearnSelected ? "RECOMMENDED" : "5 SECONDS" };
}

juce::Rectangle<int> BalancerAudioProcessorEditor::getLearnTextBounds(
	const juce::String& text, const juce::Font& font) const
{
	auto bounds = learnButton.getBounds();
	if (!finishLearnButton.isVisible())
		return bounds;
	const int firstIconX = finishLearnButton.getX();
	const int right = firstIconX - 3;
	const int halfWidth = juce::jmax(0, juce::jmin(bounds.getCentreX() - bounds.getX() - 3,
		right - bounds.getCentreX()));
	const auto centred = bounds.withSizeKeepingCentre(halfWidth * 2, bounds.getHeight());
	if (juce::GlyphArrangement::getStringWidth(font, text) * 0.85f <= static_cast<float>(centred.getWidth()))
		return centred;

	bounds.setWidth(juce::jmax(0, right - bounds.getX()));
	bounds.removeFromLeft(3);
	return bounds;
}

void BalancerAudioProcessorEditor::paintOverChildren(juce::Graphics& g)
{
	if (profileCreatorComponent.isVisible())
		return;

	// 1. Power-ikon ovanpå powerButton
	{
		auto pb = powerButton.getBounds().toFloat().reduced(7.5f);
		g.setColour(isBypassed ? BalancerTheme::textMuted : BalancerTheme::cyanBright);
		juce::Path pArc;
		pArc.addCentredArc(pb.getCentreX(), pb.getCentreY(), 5.5f, 5.5f, 0.0f,
			0.55f, juce::MathConstants<float>::twoPi - 0.55f, true);
		g.strokePath(pArc, juce::PathStrokeType(1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
		g.drawLine(pb.getCentreX(), pb.getCentreY() - 7.0f, pb.getCentreX(), pb.getCentreY() - 1.5f, 1.8f);
	}

	// 1b. A/B-text ovanpå delade abButton (vit aktiv bokstav, dämpad inaktiv)
	{
		auto abb = abButton.getBounds();
		auto leftHalf = abb.withWidth(abb.getWidth() / 2);
		auto rightHalf = abb.withTrimmedLeft(abb.getWidth() / 2);

		g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
		g.setColour(isStateA ? BalancerTheme::textPrimary : BalancerTheme::textMuted);
		g.drawText("A", leftHalf, juce::Justification::centred);

		g.setColour(!isStateA ? BalancerTheme::textPrimary : BalancerTheme::textMuted);
		g.drawText("B", rightHalf, juce::Justification::centred);
	}

	// 2. Learn status
	{
		const auto [mainTxt, subTxt] = getLearnStatusText();
		const juce::Font mainFont(juce::FontOptions(11.0f, juce::Font::bold));
		const juce::Font subFont(juce::FontOptions(9.5f, juce::Font::plain));
		const auto mainBounds = getLearnTextBounds(mainTxt, mainFont);
		const auto subBounds = getLearnTextBounds(subTxt, subFont);

		const bool learnFailed = learnState == LearnState::Failed || learnState == LearnState::FailedOverrun
			|| learnState == LearnState::FailedInvalidData;
		g.setColour(learnFailed ? BalancerTheme::meterYellow : BalancerTheme::textPrimary);
		g.setFont(mainFont);
		g.drawFittedText(mainTxt, mainBounds.getX(), mainBounds.getY() + 3, mainBounds.getWidth(), 17, juce::Justification::centred, 1);
		g.setColour(learnState == LearnState::Learned ? BalancerTheme::cyanBright
			: (learnFailed ? BalancerTheme::meterYellow : BalancerTheme::textSecondary));
		g.setFont(subFont);
		g.drawFittedText(subTxt, subBounds.getX(), subBounds.getY() + 19, subBounds.getWidth(), 14, juce::Justification::centred, 1);

		if (learnState == LearnState::Listening && !audioProcessor.getEngine().isFullLearn())
		{
			auto lb = learnButton.getBounds();
			lb.removeFromLeft(3);
			auto barArea = lb.toFloat().reduced(8.0f, 0.0f).removeFromBottom(4.5f).translated(0.0f, -2.5f);
			g.setColour(BalancerTheme::panelRecessed.withAlpha(0.8f));
			g.fillRoundedRectangle(barArea, 2.0f);

			float clampedProg = juce::jlimit(0.02f, 1.0f, learnProgress);
			auto fillRect = barArea.withWidth(barArea.getWidth() * clampedProg);
			juce::ColourGradient progGrad(
				BalancerTheme::magentaActive, barArea.getX(), barArea.getY(),
				BalancerTheme::cyanBright, barArea.getRight(), barArea.getY(), false);
			g.setGradientFill(progGrad);
			g.fillRoundedRectangle(fillRect, 2.0f);
		}
	}
}

void BalancerAudioProcessorEditor::resized()
{
	auto area = getLocalBounds();

	headerArea = area.removeFromTop(54);
	profileArea = area.removeFromTop(144);
	mainArea = area.removeFromTop(320);
	bottomArea = area.removeFromTop(132);
	footerArea = area;

	// Header-komponenter
	const int modeW = 64;
	const int modeH = 24;
	const int modeGap = 10;
	const int modeX = (getWidth() - (modeW * 2 + modeGap)) / 2 + 12;
	const int modeY = headerArea.getCentreY() - modeH / 2;
	trackModeButton.setBounds(modeX, modeY, modeW, modeH);
	masterModeButton.setBounds(modeX + modeW + modeGap, modeY, modeW, modeH);

	abButton.setBounds(getWidth() - 62, modeY, 46, modeH);
	powerButton.setBounds(abButton.getX() - 34, modeY, 26, modeH);

	// Reference Profile Panel
	profileBoxRect = profileArea.withSizeKeepingCentre(336, 66).translated(0, -24);
	int innerY = profileBoxRect.getY() + 27;
	prevProfileButton.setBounds(profileBoxRect.getX() + 10, innerY, 26, 28);
	nextProfileButton.setBounds(profileBoxRect.getRight() - 36, innerY, 26, 28);
	profileComboBox.setBounds(prevProfileButton.getRight() + 6, innerY,
		nextProfileButton.getX() - prevProfileButton.getRight() - 12, 28);

	// Learn-knapp
	const int creatorButtonY = profileArea.withSizeKeepingCentre(210, 36).translated(0, 38).getY();
	const int buttonGap = 8;
	const int buttonGroupX = profileBoxRect.getX() + 2;
	const int buttonGroupWidth = profileBoxRect.getWidth() - 4;
	const int learnWidth = (buttonGroupWidth - buttonGap) / 2;
	learnButton.setBounds(buttonGroupX, creatorButtonY, learnWidth, 36);
	finishLearnButton.setBounds(learnButton.getRight() - 31, creatorButtonY + 7, 24, 22);
	profileCreatorButton.setBounds(learnButton.getRight() + buttonGap, creatorButtonY,
		buttonGroupWidth - learnWidth - buttonGap, 36);
	profileCreatorComponent.setBounds(getLocalBounds());

	// Huvudratt: MATCH
	int matchSize = 152;
	matchSlider.setBounds((getWidth() - matchSize) / 2, mainArea.getY() + 18, matchSize, matchSize);
	matchValueLabel.setBounds((getWidth() - 60) / 2, mainArea.getY() + 2, 60, 16);

	// Sekundär huvudratt: STEREO MATCH (placerad centrerat under MATCH med luft)
	int stereoSize = 66;
	stereoMatchSlider.setBounds((getWidth() - stereoSize) / 2, matchSlider.getBottom() + 58, stereoSize, stereoSize);
	stereoMatchValueLabel.setBounds((getWidth() - 60) / 2, stereoMatchSlider.getBottom() - 4, 60, 15);
	// Nedre kontroller: TILT, AUTO GAIN, OUTPUT
	int sideKnobSize = 72;
	int sideKnobY = bottomArea.getY() + 28;

	tiltSlider.setBounds(48, sideKnobY, sideKnobSize, sideKnobSize);
	tiltValueLabel.setBounds(tiltSlider.getX(), tiltSlider.getBottom() + 2, sideKnobSize, 16);

	autoGainButton.setBounds((getWidth() - 96) / 2, sideKnobY + 20, 96, 28);
	autoGainStatusLabel.setBounds(autoGainButton.getX(), autoGainButton.getBottom() + 4, 96, 14);

	outputSlider.setBounds(getWidth() - 48 - sideKnobSize, sideKnobY, sideKnobSize, sideKnobSize);
	outputValueLabel.setBounds(outputSlider.getX(), outputSlider.getBottom() + 2, sideKnobSize, 16);

	meterLeftRect = juce::Rectangle<int>(outputSlider.getX() - 22, sideKnobY + 12, 14, sideKnobSize - 24);
	meterRightRect = juce::Rectangle<int>(outputSlider.getRight() + 8, sideKnobY + 12, 14, sideKnobSize - 24);
}