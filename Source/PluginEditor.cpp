#include "PluginEditor.h"

BalancerAudioProcessorEditor::BalancerAudioProcessorEditor(BalancerAudioProcessor& processor)
	: AudioProcessorEditor(&processor),
	audioProcessor(processor)
{
	setLookAndFeel(&balancerLookAndFeel);

	auto& apvts = audioProcessor.getParameters();

	// Läs in sparat Track/Master-läge och vald profil från APVTS state
	isMasterMode = (bool)apvts.state.getProperty(BalancerAudioProcessor::masterModeProp, false);
	const int savedProfileIndex = (int)apvts.state.getProperty(BalancerAudioProcessor::profileIndexProp, 0);

	// Spara initialt A/B-state
	storedStateA = apvts.copyState();
	storedStateB = apvts.copyState();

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
			audioProcessor.getParameters().state.setProperty(BalancerAudioProcessor::masterModeProp, false, nullptr);
			audioProcessor.getParameters().state.setProperty(BalancerAudioProcessor::profileIndexProp, 0, nullptr);
			trackModeButton.setToggleState(true, juce::dontSendNotification);
			masterModeButton.setToggleState(false, juce::dontSendNotification);
			updateProfileList();
			repaint();
		};

	masterModeButton.onClick = [this]
		{
			isMasterMode = true;
			audioProcessor.getParameters().state.setProperty(BalancerAudioProcessor::masterModeProp, true, nullptr);
			audioProcessor.getParameters().state.setProperty(BalancerAudioProcessor::profileIndexProp, 0, nullptr);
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
	abButton.setButtonText("A / b");
	abButton.onClick = [this] { handleABClicked(); };
	addAndMakeVisible(abButton);

	// --- REFERENCE PROFILE ---
	updateProfileList();
	if (savedProfileIndex >= 0 && savedProfileIndex < profileComboBox.getNumItems())
		profileComboBox.setSelectedItemIndex(savedProfileIndex, juce::dontSendNotification);

	profileComboBox.onChange = [this]
		{
			audioProcessor.getParameters().state.setProperty(
				BalancerAudioProcessor::profileIndexProp,
				profileComboBox.getSelectedItemIndex(),
				nullptr);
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
	addAndMakeVisible(learnButton);

	// --- SLIDERS & ATTACHMENTS ---
	auto setupKnob = [this](juce::Slider& slider, bool isBipolar)
		{
			slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
			slider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
			slider.setRotaryParameters(juce::MathConstants<float>::pi * 1.25f,
				juce::MathConstants<float>::pi * 2.75f, true);
			slider.getProperties().set("bipolar", isBipolar);
			addAndMakeVisible(slider);
		};

	setupKnob(matchSlider, false);
	setupKnob(stereoMatchSlider, false);
	setupKnob(tiltSlider, true);
	setupKnob(outputSlider, true);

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

	// Uppdatera textetiketter vid rattvridning
	matchSlider.onValueChange = [this]
		{
			matchValueLabel.setText(juce::String(juce::roundToInt(matchSlider.getValue())) + "%", juce::dontSendNotification);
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

	setSize(420, 665);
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

	if (!isMasterMode)
	{
		profileComboBox.addItem("Modern Pop - Male Vocal", 1);
		profileComboBox.addItem("Modern Pop - Female Vocal", 2);
		profileComboBox.addItem("Intimate R&B Vocal", 3);
		profileComboBox.addItem("Punchy Rap / Trap Lead", 4);
		profileComboBox.addItem("Acoustic Guitar - Warm", 5);
		profileComboBox.addItem("Snare Drum - Modern Rock", 6);
	}
	else
	{
		profileComboBox.addItem("Modern Pop - Streaming Master", 1);
		profileComboBox.addItem("Hip-Hop / Trap - Heavy Low", 2);
		profileComboBox.addItem("Melodic House / Techno", 3);
		profileComboBox.addItem("Indie / Alternative Rock", 4);
		profileComboBox.addItem("Acoustic / Singer-Songwriter", 5);
	}

	profileComboBox.setSelectedId(1, juce::dontSendNotification);
}

void BalancerAudioProcessorEditor::handleLearnClicked()
{
	auto& engine = audioProcessor.getEngine();

	if (engine.isLearning())
	{
		engine.stopLearn();
		learnState = LearnState::Idle;
		learnProgress = 0.0f;
	}
	else
	{
		engine.startLearn();
		learnState = LearnState::Listening;
		learnProgress = 0.0f;
	}

	learnButton.getProperties().set("isLearning", engine.isLearning());
	repaint();
}

void BalancerAudioProcessorEditor::handleABClicked()
{
	auto& apvts = audioProcessor.getParameters();

	if (isStateA)
	{
		storedStateA = apvts.copyState();
		apvts.replaceState(storedStateB);
		isStateA = false;
	}
	else
	{
		storedStateB = apvts.copyState();
		apvts.replaceState(storedStateA);
		isStateA = true;
	}

	abButton.setButtonText(isStateA ? "A / b" : "a / B");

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
	learnButton.setEnabled(active);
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

	const auto& engine = audioProcessor.getEngine();

	// Synka Learn-status och progress direkt från AudioAnalyzer i BalancerEngine
	if (engine.isLearning())
	{
		learnState = LearnState::Listening;
		learnProgress = engine.getLearnProgress();
		learnButton.getProperties().set("isLearning", true);
		repaint(learnButton.getBounds());
	}
	else if (engine.hasLearnedProfile())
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

	// Läs riktiga realtidsnivåer och Auto Gain-kompensation från BalancerEngine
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

	// 1. Huvudbakgrund med subtil radiell studio-vinjettering
	juce::ColourGradient bgGrad(BalancerTheme::bgLight, bounds.getCentreX(), bounds.getCentreY() * 0.85f,
		BalancerTheme::bgDark, 0.0f, 0.0f, true);
	g.setGradientFill(bgGrad);
	g.fillAll();

	// Hjälpfunktion för att rita fasade metall-avdelare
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

	// --- HEADER: LOGOTYP & VÅGFORM ---
	{
		auto logoZone = headerArea.withTrimmedLeft(18).withWidth(145);
		float cx = (float)logoZone.getX() + 14.0f;
		float cy = (float)logoZone.getCentreY();

		// Vågformsikon
		juce::Path wave;
		wave.startNewSubPath(cx - 12.0f, cy);
		wave.lineTo(cx - 8.0f, cy - 5.0f);
		wave.lineTo(cx - 4.0f, cy + 9.0f);
		wave.lineTo(cx, cy - 11.0f);
		wave.lineTo(cx + 4.0f, cy + 7.0f);
		wave.lineTo(cx + 8.0f, cy - 4.0f);
		wave.lineTo(cx + 12.0f, cy);

		g.setColour(isBypassed ? BalancerTheme::textMuted : BalancerTheme::cyanActive);
		g.strokePath(wave, juce::PathStrokeType(1.7f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

		g.setColour(BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(8.5f, juce::Font::bold));
		g.drawText("RABB PRODUCTIONS", logoZone.getX() + 32, logoZone.getY() + 13, 120, 12, juce::Justification::left);

		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(14.5f, juce::Font::bold));
		g.drawText("BALANCER", logoZone.getX() + 32, logoZone.getY() + 25, 120, 18, juce::Justification::left);
	}

	// Nedsänkt spår runt TRACK / MASTER-pill
	{
		auto pillTrack = trackModeButton.getBounds().getUnion(masterModeButton.getBounds()).expanded(3).toFloat();
		g.setColour(BalancerTheme::panelRecessed);
		g.fillRoundedRectangle(pillTrack, pillTrack.getHeight() * 0.5f);
		g.setColour(BalancerTheme::dividerLight);
		g.drawRoundedRectangle(pillTrack, pillTrack.getHeight() * 0.5f, 1.0f);
	}

	// --- SEKTION 1: REFERENCE PROFILE PANEL ---
	{
		auto box = profileBoxRect.toFloat();
		g.setColour(juce::Colours::black.withAlpha(0.35f));
		g.fillRoundedRectangle(box.translated(0.0f, 3.0f), 8.0f);

		g.setColour(BalancerTheme::panelRaised);
		g.fillRoundedRectangle(box, 8.0f);

		g.setColour(BalancerTheme::dividerLight);
		g.drawRoundedRectangle(box, 8.0f, 1.0f);

		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
		g.drawText("REFERENCE PROFILE", profileBoxRect.getX(), profileBoxRect.getY() + 7, profileBoxRect.getWidth(), 16, juce::Justification::centred);
	}

	// --- SEKTION 2: MATCH & STEREO MATCH TEXTER ---
	{
		// MATCH etiketter
		auto mb = matchSlider.getBounds();
		g.setColour(BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
		g.drawText("0%", mb.getX() - 6, mb.getBottom() - 20, 36, 16, juce::Justification::centred);
		g.drawText("100%", mb.getRight() - 30, mb.getBottom() - 20, 42, 16, juce::Justification::centred);

		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(18.0f, juce::Font::bold));
		g.drawText("MATCH", 0, mb.getBottom() - 2, getWidth(), 22, juce::Justification::centred);

		g.setColour(BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
		g.drawText("PROPORTIONAL MATCHING AMOUNT", 0, mb.getBottom() + 18, getWidth(), 14, juce::Justification::centred);

		// STEREO MATCH etiketter
		auto sb = stereoMatchSlider.getBounds();
		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
		g.drawText("STEREO MATCH", 0, sb.getY() - 18, getWidth(), 16, juce::Justification::centred);

		g.setColour(BalancerTheme::textMuted);
		g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
		g.drawText("MID / SIDE CORRECTION", 0, stereoMatchValueLabel.getBottom() - 1, getWidth(), 13, juce::Justification::centred);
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
	}

	// --- STEREOMÄTARE RUNT OUTPUT ---
	auto drawStereoMeter = [&g](juce::Rectangle<int> area, float levelL, float levelR)
		{
			int barW = 4;
			int gap = 3;
			int totalW = barW * 2 + gap;
			int startX = area.getCentreX() - totalW / 2;

			float levels[2] = { levelL, levelR };
			for (int ch = 0; ch < 2; ++ch)
			{
				juce::Rectangle<float> track((float)(startX + ch * (barW + gap)), (float)area.getY(), (float)barW, (float)area.getHeight());
				g.setColour(BalancerTheme::panelRecessed);
				g.fillRoundedRectangle(track, 2.0f);

				float h = track.getHeight() * juce::jlimit(0.0f, 1.0f, levels[ch]);
				if (h > 1.0f)
				{
					auto fillRect = track.removeFromBottom(h);
					juce::ColourGradient mGrad(BalancerTheme::meterGreen, fillRect.getX(), track.getBottom(),
						BalancerTheme::meterYellow, fillRect.getX(), track.getY(), false);
					g.setGradientFill(mGrad);
					g.fillRoundedRectangle(fillRect, 2.0f);
				}
			}
		};

	drawStereoMeter(meterLeftRect, meterLevelL, meterLevelR);
	drawStereoMeter(meterRightRect, meterLevelL * 0.96f, meterLevelR * 1.02f);

	// --- FOOTER ---
	g.setColour(BalancerTheme::textMuted);
	g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
	g.drawText("RABB PRODUCTIONS  //  BALANCER  //  v1.0.0", footerArea, juce::Justification::centred);
}

void BalancerAudioProcessorEditor::paintOverChildren(juce::Graphics& g)
{
	// 1. Power-ikon ovanpå powerButton
	{
		auto pb = powerButton.getBounds().toFloat().reduced(7.5f);
		g.setColour(isBypassed ? BalancerTheme::textMuted : BalancerTheme::cyanActive);
		juce::Path pArc;
		pArc.addCentredArc(pb.getCentreX(), pb.getCentreY(), 5.5f, 5.5f, 0.0f,
			0.55f, juce::MathConstants<float>::twoPi - 0.55f, true);
		g.strokePath(pArc, juce::PathStrokeType(1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
		g.drawLine(pb.getCentreX(), pb.getCentreY() - 7.0f, pb.getCentreX(), pb.getCentreY() - 1.5f, 1.8f);
	}

	// 2. LEARN-knappens text & vågformsikon ovanpå learnButton
	{
		auto lb = learnButton.getBounds();
		g.setColour(BalancerTheme::textPrimary);
		g.setFont(juce::FontOptions(13.0f, juce::Font::bold));

		juce::String mainTxt = "LEARN";
		juce::String subTxt = "CLICK TO ANALYZE (5s)";

		if (learnState == LearnState::Listening)
		{
			int secsLeft = juce::jmax(1, 5 - (int)(learnProgress * 5.0f));
			mainTxt = "LISTENING...";
			subTxt = "ANALYZING SPECTRUM (" + juce::String(secsLeft) + "s)";
		}
		else if (learnState == LearnState::Learned)
		{
			mainTxt = "PROFILE MATCHED";
			subTxt = "CLICK TO RE-ANALYZE";
		}

		g.drawText(mainTxt, lb.getX(), lb.getY() + 5, lb.getWidth() - 28, 18, juce::Justification::centred);
		g.setColour(learnState == LearnState::Learned ? BalancerTheme::cyanActive : BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(9.5f, juce::Font::plain));
		g.drawText(subTxt, lb.getX(), lb.getY() + 22, lb.getWidth() - 28, 14, juce::Justification::centred);

		float wx = (float)lb.getRight() - 26.0f;
		float wy = (float)lb.getCentreY();
		g.setColour(BalancerTheme::cyanActive);
		for (int i = -3; i <= 3; ++i)
		{
			float amp = (learnState == LearnState::Listening)
				? (4.0f + 6.0f * std::abs(std::sin(animPhase * 2.0f + (float)i)))
				: (10.0f - std::abs((float)i) * 2.2f);
			g.drawLine(wx + (float)i * 3.5f, wy - amp * 0.5f, wx + (float)i * 3.5f, wy + amp * 0.5f, 1.5f);
		}
	}
}

void BalancerAudioProcessorEditor::resized()
{
	auto area = getLocalBounds();

	headerArea = area.removeFromTop(54);
	profileArea = area.removeFromTop(144);
	mainArea = area.removeFromTop(308);
	bottomArea = area.removeFromTop(132);
	footerArea = area;

	// Header-komponenter
	int modeW = 64;
	int modeH = 24;
	int modeX = (getWidth() - modeW * 2) / 2 + 12;
	int modeY = headerArea.getCentreY() - modeH / 2;
	trackModeButton.setBounds(modeX, modeY, modeW, modeH);
	masterModeButton.setBounds(modeX + modeW, modeY, modeW, modeH);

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
	learnButton.setBounds(profileArea.withSizeKeepingCentre(236, 40).translated(0, 38));

	// Huvudratt: MATCH
	int matchSize = 152;
	matchSlider.setBounds((getWidth() - matchSize) / 2, mainArea.getY() + 18, matchSize, matchSize);
	matchValueLabel.setBounds((getWidth() - 60) / 2, mainArea.getY() + 2, 60, 16);

	// Sekundär huvudratt: STEREO MATCH (placerad centrerat under MATCH med mer luft)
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