#include "PluginEditor.h"

BalancerAudioProcessorEditor::BalancerAudioProcessorEditor(BalancerAudioProcessor& processor)
	: AudioProcessorEditor(&processor),
	audioProcessor(processor)
{
	setLookAndFeel(&balancerLookAndFeel);

	auto& apvts = audioProcessor.getParameters();

	// Läs in sparat Track/Master-läge och vald profil från APVTS state.
	isMasterMode = (bool)apvts.state.getProperty(BalancerAudioProcessor::masterModeProp, false);
	const int savedProfileIndex = (int)apvts.state.getProperty(BalancerAudioProcessor::profileIndexProp, 0);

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
			audioProcessor.setProfileIndex(0);
			trackModeButton.setToggleState(true, juce::dontSendNotification);
			masterModeButton.setToggleState(false, juce::dontSendNotification);
			updateProfileList();
			repaint();
		};

	masterModeButton.onClick = [this]
		{
			isMasterMode = true;
			audioProcessor.setMasterMode(true);
			audioProcessor.setProfileIndex(0);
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
	updateProfileList();
	if (savedProfileIndex >= 0 && savedProfileIndex < profileComboBox.getNumItems())
		profileComboBox.setSelectedItemIndex(savedProfileIndex, juce::dontSendNotification);

	profileComboBox.onChange = [this]
		{
			audioProcessor.setProfileIndex(profileComboBox.getSelectedItemIndex());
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
		updateProfileList();
		const int newProfileIndex = engine.getProfileCount(isMasterProfile) - 1;
		profileComboBox.setSelectedItemIndex(newProfileIndex, juce::dontSendNotification);
		audioProcessor.setProfileIndex(newProfileIndex);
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

	stereoDiagnosticLabel.setJustificationType(juce::Justification::centred);
	stereoDiagnosticLabel.setColour(juce::Label::textColourId, BalancerTheme::textMuted);
	stereoDiagnosticLabel.setFont(juce::FontOptions(5.8f, juce::Font::bold));
	addAndMakeVisible(stereoDiagnosticLabel);
	stereoDiagnosticLabel.setText("LEARN: WAITING  |  LOW: -- dB  |  HIGH: -- dB",
		juce::dontSendNotification);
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

	trackDiagnosticsButton.setClickingTogglesState(true);
	trackDiagnosticsButton.setTooltip("Track Match diagnostics per band");
	trackDiagnosticsButton.onClick = [this]
		{
			const bool show = trackDiagnosticsButton.getToggleState();
			trackDiagnosticsView.setVisible(show);
			audioProcessor.getEngine().setTonalMeasurementEnabled(show);
			if (show)
			{
				trackDiagnosticsView.toFront(false);
				updateTrackDiagnosticsView();
			}
		};
	addAndMakeVisible(trackDiagnosticsButton);

	trackDiagnosticsView.setViewedComponent(&trackDiagnosticsTable, false);
	trackDiagnosticsView.setScrollBarsShown(true, false);
	trackDiagnosticsView.setScrollBarThickness(8);
	addChildComponent(trackDiagnosticsView);

	setSize(420, 820);
	startTimerHz(30);
}

void BalancerAudioProcessorEditor::updateTrackDiagnosticsView()
{
	// One complete snapshot from a single control update; on a failed read the
	// previous snapshot is kept rather than mixing values from two updates.
	auto data = trackDiagnosticsTable.getData();
	MatchProcessor::TrackDiagnosticsSnapshot snapshot;
	if (audioProcessor.getEngine().copyTrackDiagnosticsSnapshot(snapshot))
	{
		data.snapshot = snapshot;
		data.valid = true;
	}
	else
	{
		++data.failedReads;
	}
	if (!audioProcessor.getEngine().copyTonalMeasurement(data.measurement))
		data.measurement = {};
	trackDiagnosticsTable.setData(data);
}

void TrackDiagnosticsTable::paint(juce::Graphics& g)
{
	g.fillAll(juce::Colours::black);
	g.setColour(BalancerTheme::textMuted);
	g.drawRect(getLocalBounds());

	// Column right edges; every cell is drawn separately, so no printf-style
	// formatting (which is wide-char on Windows) is involved.
	static constexpr int columnRight[] = { 18, 50, 86, 102, 132, 160, 190, 218, 246, 276, 298, 320, 356, 384 };
	static constexpr const char* headers[] = { "B", "FREQ", "STAT", "LE", "FULL", "AMT", "RESP", "ACT", "RES", "CAP", "BLK", "LIM", "DRIFT", "N" };
	static constexpr const char* statusNames[] = { "INACT", "ACTIV", "HELD", "LOCK", "LOCKH", "BLOCK", "LIMIT", "FIT" };
	constexpr int numColumns = 14;
	constexpr int x0 = 4;

	const auto drawCell = [&g](int column, int y, const juce::String& text)
	{
		const int left = column == 0 ? x0 : columnRight[column - 1] + 2;
		g.drawText(text, left, y, columnRight[column] - left, rowHeight, juce::Justification::centredRight, false);
	};
	const auto drawLine = [&g, this](int y, const juce::String& text)
	{
		g.drawText(text, x0 + 2, y, getWidth() - 2 * x0, rowHeight, juce::Justification::centredLeft, false);
	};
	const auto db = [](float value) { return juce::String(value, 1); };
	const auto band = [](int value) { return value >= 0 ? juce::String(value) : juce::String("-"); };

	const auto& s = data.snapshot;
	float worstDrift = 0.0f;
	for (const auto& b : s.bands)
		worstDrift = juce::jmax(worstDrift, b.maxDriftExcessDb);

	g.setFont(juce::FontOptions(10.0f, juce::Font::plain));
	g.setColour(data.valid ? BalancerTheme::textPrimary : BalancerTheme::meterYellow);
	int y = 4;
	drawLine(y, (data.valid ? juce::String() : juce::String("NO SNAPSHOT YET  "))
		+ "UPD " + juce::String(static_cast<juce::int64>(s.update))
		+ "  EPOCH " + juce::String(static_cast<juce::int64>(s.epoch))
		+ "  MATCH " + juce::String(s.matchAmountPct, 1) + "%"
		+ "  MAX DRIFT " + juce::String(worstDrift, 3) + " dB"
		+ (data.failedReads > 0 ? "  RETRIES " + juce::String(data.failedReads) : juce::String()));
	y += rowHeight;
	g.setColour(BalancerTheme::textSecondary);
	drawLine(y, "FULL=ref diff  AMT=amount target  RESP=model response  ACT=active target");
	y += rowHeight;
	drawLine(y, "RES=ACT-RESP  HELD=near target  LIMIT=gain bound  FIT=solver stopped");
	y += rowHeight;
	drawLine(y, "Legacy lock / block / drift columns are inactive in joint Track Match");
	y += rowHeight;
	const auto& measurement = data.measurement;
	const bool hasCompleteWindow = measurement.sampleRate > 0.0
		&& measurement.elapsedSeconds * measurement.sampleRate >= AudioAnalyzer::fftSize;
	const juce::String measurementStatus = !measurement.active ? "OFF"
		: measurement.unsupportedRate ? "RATE UNSUPPORTED"
		: !hasCompleteWindow ? "WAITING"
		: measurement.weak ? "WEAK"
		: measurement.ready ? "READY" : "WAITING";
	drawLine(y, "MEASURE " + measurementStatus
		+ (measurement.interrupted ? "  INTERRUPTED" : "")
		+ "  FR " + juce::String(static_cast<juce::int64>(measurement.frames))
		+ "  " + juce::String(measurement.elapsedSeconds, 1) + "s"
		+ "  " + juce::String(juce::roundToInt(measurement.sampleRate)) + "Hz");
	y += rowHeight;
	drawLine(y, "IN / OUT = normalized spectra; REF = selected profile");
	y += rowHeight;
	drawLine(y, "DELTA=OUT-REF  TRANS=OUT-IN (relative, not absolute)");
	y += rowHeight;
	drawLine(y, "32768 FFT / 50% overlap; IN and OUT share valid windows");
	y += rowHeight;
	drawLine(y, "Average since DIAG/profile reset; REF may be a track median");
	y += rowHeight;

	g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
	g.setColour(BalancerTheme::cyanBright);
	for (int column = 0; column < numColumns; ++column)
		drawCell(column, y, headers[column]);
	y += rowHeight;

	g.setFont(juce::FontOptions(10.0f, juce::Font::plain));
	for (int index = 0; index < numBands; ++index, y += 2 * rowHeight)
	{
		const auto& b = s.bands[static_cast<size_t>(index)];
		if ((index & 1) != 0)
		{
			g.setColour(juce::Colours::white.withAlpha(0.05f));
			g.fillRect(1, y, getWidth() - 2, 2 * rowHeight);
		}

		const float hz = AudioAnalyzer::getBandCenterFrequency(index);
		const int statusIndex = juce::jlimit(0, 7, b.status);
		const juce::String values[] = {
			juce::String(index),
			hz >= 1000.0f ? juce::String(hz / 1000.0f, 1) + "k" : juce::String(juce::roundToInt(hz)),
			statusNames[statusIndex],
			juce::String(b.locked ? "L" : "") + (b.lockEngaged ? "E" : ""),
			db(b.fullDifferenceDb),
			db(b.amountTargetDb),
			db(b.normalisedResponseDb),
			db(b.activeTargetDb),
			db(b.residualDb),
			b.locked ? db(b.permanentCapDb) : juce::String("--"),
			band(b.blockedByBand),
			band(b.limitedByBand),
			b.locked || b.driftEvents > 0 ? juce::String(b.maxDriftExcessDb, 3) : juce::String("-"),
			juce::String(static_cast<int>(b.driftEvents))
		};

		const auto rowColour = statusIndex == 5 ? BalancerTheme::meterYellow
			: b.locked ? BalancerTheme::cyanBright : BalancerTheme::textPrimary;
		for (int column = 0; column < numColumns; ++column)
		{
			const bool driftColumn = column == 12 || column == 13;
			g.setColour(driftColumn && b.driftEvents > 0 ? BalancerTheme::meterYellow
				: column == 2 || column == 3 || column == 10 || column == 11 ? rowColour
				: BalancerTheme::textPrimary);
			drawCell(column, y, values[column]);
		}
		const auto measurementIndex = static_cast<size_t>(index);
		const auto measured = [&db, &measurement](float value)
		{
			return measurement.ready && !measurement.weak ? db(value) : juce::String("--");
		};
		g.setColour(BalancerTheme::textSecondary);
		drawLine(y + rowHeight,
			"    IN " + measured(measurement.inputDb[measurementIndex])
			+ "  OUT " + measured(measurement.outputDb[measurementIndex])
			+ "  REF " + measured(measurement.referenceDb[measurementIndex])
			+ "  DELTA " + measured(measurement.outputDb[measurementIndex] - measurement.referenceDb[measurementIndex])
			+ "  TRANS " + measured(measurement.outputDb[measurementIndex] - measurement.inputDb[measurementIndex]));
	}
}
BalancerAudioProcessorEditor::~BalancerAudioProcessorEditor()
{
	stopTimer();
	if (trackDiagnosticsButton.getToggleState())
		audioProcessor.getEngine().setTonalMeasurementEnabled(false);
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
		learnFailureTicks = 0;
	}
	else
	{
		engine.clearLearnResult();
		engine.startLearn();
		learnState = LearnState::Listening;
		learnProgress = 0.0f;
		learnFailureTicks = 0;
	}

	learnButton.getProperties().set("isLearning", engine.isLearning());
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

	auto& apvts = audioProcessor.getParameters();

	// APVTS återställer ValueTree-state, och processorn synkar mode/profile-atomics.
	isMasterMode = static_cast<bool>(
		apvts.state.getProperty(BalancerAudioProcessor::masterModeProp, false));
	const int restoredProfileIndex = juce::jmax(0, static_cast<int>(
		apvts.state.getProperty(BalancerAudioProcessor::profileIndexProp, 0)));

	audioProcessor.setMasterMode(isMasterMode);
	audioProcessor.setProfileIndex(restoredProfileIndex);

	trackModeButton.setToggleState(!isMasterMode, juce::dontSendNotification);
	masterModeButton.setToggleState(isMasterMode, juce::dontSendNotification);
	updateProfileList();
	const int lastProfileIndex = juce::jmax(0, profileComboBox.getNumItems() - 1);
	profileComboBox.setSelectedItemIndex(
		juce::jlimit(0, lastProfileIndex, restoredProfileIndex),
		juce::dontSendNotification);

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

	auto& engine = audioProcessor.getEngine();

	// Synka Learn-status. Misslyckad analys visas tydligt även om en äldre
	// giltig profil finns kvar och fortsätter användas av DSP-motorn.
	const auto learnResult = engine.getLearnResult();
	if (engine.isLearning())
	{
		learnState = LearnState::Listening;
		learnProgress = engine.getLearnProgress();
		learnButton.getProperties().set("isLearning", true);
		repaint(learnButton.getBounds());
	}
	else if (learnResult == AudioAnalyzer::LearnResult::FailedNoSignal
		|| learnResult == AudioAnalyzer::LearnResult::FailedOverrun)
	{
		const auto failureState = learnResult == AudioAnalyzer::LearnResult::FailedOverrun
			? LearnState::FailedOverrun : LearnState::Failed;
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

	// Visa de korrigeringar som Learn faktiskt beräknar för Stereo Match.
	const float effectiveMatchAmount = engine.getMatchAmountPct();
	const float matchEqLrResponseDifferenceDb = engine.getMatchEqLrResponseDifferenceDb();
	const bool hasStereoLearn = engine.hasLearnedStereoProfile();
	const float lowCorrection = engine.getStereoLowCorrectionDb();
	const float highCorrection = engine.getStereoHighCorrectionDb();
	const auto signedDb = [](float value)
	{
		const auto prefix = value > 0.05f ? "+" : "";
		return prefix + juce::String(value, 1) + " dB";
	};
	const auto compactDb = [](float value)
	{
		const auto prefix = value > 0.05f ? "+" : "";
		return prefix + juce::String(value, 1);
	};
	std::array<float, MatchProcessor::numDiagnosticBands> midInputDb{};
	std::array<float, MatchProcessor::numDiagnosticBands> midOutputDb{};
	std::array<float, MatchProcessor::numDiagnosticBands> sideInputDb{};
	std::array<float, MatchProcessor::numDiagnosticBands> sideOutputDb{};
	engine.copyMidSideSignalDiagnostics(midInputDb, midOutputDb, sideInputDb, sideOutputDb);

	// Real input/output deltas. Positive WIDTH means Side increased relative to Mid.
	const std::array<juce::String, MatchProcessor::numDiagnosticBands> bandNames{
		"LOW", "MID", "HIGH"
	};
	juce::String signalDiagnosticLines = "M/S DELTA:";
	for (int band = 0; band < MatchProcessor::numDiagnosticBands; ++band)
	{
		const auto index = static_cast<size_t>(band);
		const float midDelta = midOutputDb[index] - midInputDb[index];
		const float sideDelta = sideOutputDb[index] - sideInputDb[index];
		const bool hasSideSignal = sideInputDb[index] > -110.0f;
		const juce::String sideText = hasSideSignal ? compactDb(sideDelta) : juce::String("--");
		const juce::String widthText = hasSideSignal ? compactDb(sideDelta - midDelta) : juce::String("--");
		signalDiagnosticLines += (band == 0 ? " " : " | ") + bandNames[index]
			+ " MID " + compactDb(midDelta) + " SIDE " + sideText + " WIDTH " + widthText;
	}

	stereoDiagnosticLabel.setText(
		juce::String(hasStereoLearn ? "LEARN: READY" : "LEARN: WAITING")
		+ " | 80 Hz " + signedDb(lowCorrection)
		+ " | 8 kHz " + signedDb(highCorrection)
		+ "\nMATCH INPUT " + juce::String(effectiveMatchAmount, 1) + "%"
		+ " | L/R EQ DIFF " + juce::String(matchEqLrResponseDifferenceDb, 4) + " dB"
		+ "\nMEASURED SHAPE: open TRACK DIAG"
		+ "\n" + signalDiagnosticLines,
		juce::dontSendNotification);

	// 10 Hz keeps the table live but readable; repaint happens only on change.
	if (trackDiagnosticsView.isVisible() && ++trackDiagnosticsTicks >= 3)
	{
		trackDiagnosticsTicks = 0;
		updateTrackDiagnosticsView();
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

		g.setColour(BalancerTheme::textSecondary);
		g.setFont(juce::FontOptions(8.5f, juce::Font::bold));
		g.drawText("ALTERED SOUND", logoZone.getX(), logoZone.getY() + 13, 145, 12, juce::Justification::left);

		if (!isBypassed)
		{
			juce::ColourGradient titleGrad(
				BalancerTheme::magentaActive, (float)logoZone.getX(), (float)logoZone.getY() + 24.0f,
				BalancerTheme::cyanBright, (float)logoZone.getX(), (float)logoZone.getY() + 42.0f, false);
			g.setGradientFill(titleGrad);
		}
		else
		{
			g.setColour(BalancerTheme::textMuted);
		}
		g.setFont(juce::FontOptions(15.5f, juce::Font::bold));
		g.drawText("BALANCER", logoZone.getX(), logoZone.getY() + 24, 145, 19, juce::Justification::left);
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

		g.setColour(BalancerTheme::textMuted);
		g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
		g.drawText("MATCH / STEREO DIAGNOSTICS", 0, stereoMatchValueLabel.getBottom() - 1, getWidth(), 13, juce::Justification::centred);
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

void BalancerAudioProcessorEditor::paintOverChildren(juce::Graphics& g)
{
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

	// 2. LEARN-knappens centrerade text + progress-bar under 5s-analys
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
		else if (learnState == LearnState::Failed)
		{
			mainTxt = "NO USABLE SIGNAL";
			subTxt = "PLAY AUDIO / CHECK INPUT LEVEL";
		}
		else if (learnState == LearnState::FailedOverrun)
		{
			mainTxt = "LEARN OVERRUN";
			subTxt = "SYSTEM BUSY / TRY AGAIN";
		}

		const bool learnFailed = learnState == LearnState::Failed || learnState == LearnState::FailedOverrun;
		g.setColour(learnFailed ? BalancerTheme::meterYellow : BalancerTheme::textPrimary);
		g.drawText(mainTxt, lb.getX(), lb.getY() + 5, lb.getWidth(), 18, juce::Justification::centred);
		g.setColour(learnState == LearnState::Learned ? BalancerTheme::cyanBright
			: (learnFailed ? BalancerTheme::meterYellow : BalancerTheme::textSecondary));
		g.setFont(juce::FontOptions(9.5f, juce::Font::plain));
		g.drawText(subTxt, lb.getX(), lb.getY() + 22, lb.getWidth(), 14, juce::Justification::centred);

		if (learnState == LearnState::Listening)
		{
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
	mainArea = area.removeFromTop(463);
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
	const int creatorButtonY = profileArea.withSizeKeepingCentre(236, 40).translated(0, 38).getY();
	const int buttonGroupX = (getWidth() - 300) / 2;
	learnButton.setBounds(buttonGroupX, creatorButtonY, 146, 40);
	profileCreatorButton.setBounds(buttonGroupX + 156, creatorButtonY, 144, 40);
	profileCreatorComponent.setBounds(getLocalBounds());

	// Huvudratt: MATCH
	int matchSize = 152;
	matchSlider.setBounds((getWidth() - matchSize) / 2, mainArea.getY() + 18, matchSize, matchSize);
	matchValueLabel.setBounds((getWidth() - 60) / 2, mainArea.getY() + 2, 60, 16);

	// Sekundär huvudratt: STEREO MATCH (placerad centrerat under MATCH med luft)
	int stereoSize = 66;
	stereoMatchSlider.setBounds((getWidth() - stereoSize) / 2, matchSlider.getBottom() + 58, stereoSize, stereoSize);
	stereoMatchValueLabel.setBounds((getWidth() - 60) / 2, stereoMatchSlider.getBottom() - 4, 60, 15);
	stereoDiagnosticLabel.setBounds(8, stereoMatchSlider.getBottom() + 5, getWidth() - 16, 164);
	trackDiagnosticsView.setBounds(mainArea.reduced(4, 2));
	trackDiagnosticsTable.setSize(trackDiagnosticsView.getWidth() - trackDiagnosticsView.getScrollBarThickness(),
		TrackDiagnosticsTable::getContentHeight());
	// Top-right corner of the reference profile panel: reachable without scrolling the plugin window.
	trackDiagnosticsButton.setBounds(profileBoxRect.getRight() - 48, profileBoxRect.getY() + 5, 40, 17);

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