#include "../Source/PluginEditor.h"
#include <cstdlib>
#include <cstdio>

struct ProfileSelectionTestAccess
{
    static void switchMode(BalancerAudioProcessorEditor& editor, bool master)
    {
        if (master)
            editor.masterModeButton.onClick();
        else
            editor.trackModeButton.onClick();
    }

    static void select(BalancerAudioProcessorEditor& editor, int index)
    {
        editor.profileComboBox.setSelectedItemIndex(index, juce::sendNotificationSync);
    }

    static int selectedIndex(const BalancerAudioProcessorEditor& editor)
    {
        return editor.profileComboBox.getSelectedItemIndex();
    }

    static juce::String selectedName(const BalancerAudioProcessorEditor& editor)
    {
        return editor.profileComboBox.getText();
    }

    static void switchAB(BalancerAudioProcessorEditor& editor)
    {
        editor.abButton.onClick();
    }

    static void refresh(BalancerAudioProcessorEditor& editor)
    {
        editor.timerCallback();
    }

    static void clickLearn(BalancerAudioProcessorEditor& editor)
    {
        editor.learnButton.onClick();
    }

    static void selectLearnMode(BalancerAudioProcessorEditor& editor, bool full)
    {
        editor.applyLearnModeSelection(full ? 1 : 2);
    }

    static void setBypassed(BalancerAudioProcessorEditor& editor, bool bypassed)
    {
        editor.powerButton.setToggleState(bypassed, juce::dontSendNotification);
        editor.handleBypassClicked();
    }

    static bool learnModeIs(const BalancerAudioProcessorEditor& editor, bool full, bool enabled)
    {
        auto menu = editor.createLearnModeMenu();
        juce::PopupMenu::MenuItemIterator items(menu);
        if (!items.next())
            return false;
        const auto& first = items.getItem();
        const bool firstMatches = first.itemID == 1 && first.isEnabled == enabled && first.isTicked == full;
        if (!items.next())
            return false;
        const auto& second = items.getItem();
        return firstMatches && second.itemID == 2 && second.isEnabled == enabled && second.isTicked == !full
            && !items.next();
    }

    static bool finishIs(const BalancerAudioProcessorEditor& editor, bool visible, bool enabled)
    {
        return editor.finishLearnButton.isVisible() == visible
            && editor.finishLearnButton.isEnabled() == enabled;
    }

    static bool separateLearnHitTargets(BalancerAudioProcessorEditor& editor)
    {
        const auto learn = editor.learnButton.getBounds();
        const auto finish = editor.finishLearnButton.getBounds();
        return learn.contains(finish) && editor.getComponentAt(finish.getCentre()) == &editor.finishLearnButton
            && editor.getComponentAt(learn.getX() + 8, learn.getCentreY()) == &editor.learnButton;
    }

    static bool clickButtonAt(BalancerAudioProcessorEditor& editor, juce::Point<int> point,
                              juce::Button& expected)
    {
        auto* button = dynamic_cast<juce::Button*>(editor.getComponentAt(point));
        if (button != &expected)
            return false;
        const auto local = button->getLocalPoint(&editor, point).toFloat();
        const auto time = juce::Time::getCurrentTime();
        juce::MouseEvent event(juce::Desktop::getInstance().getMainMouseSource(), local,
            juce::ModifierKeys(juce::ModifierKeys::leftButtonModifier), 1.0f,
            0.0f, 0.0f, 0.0f, 0.0f, button, button, time, local, time, 1, false);
        auto* listener = static_cast<juce::MouseListener*>(button);
        listener->mouseDown(event);
        listener->mouseUp(event);
        return true;
    }

    static bool clickLearnSurface(BalancerAudioProcessorEditor& editor)
    {
        const auto bounds = editor.learnButton.getBounds();
        return clickButtonAt(editor, { bounds.getX() + 8, bounds.getCentreY() }, editor.learnButton);
    }

    static bool modeMenuInputs(BalancerAudioProcessorEditor& editor)
    {
        int requests = 0;
        auto original = editor.learnButton.onShowMenu;
        editor.learnButton.onShowMenu = [&requests] { ++requests; };
        auto& button = editor.learnButton;
        const auto point = button.getLocalBounds().getCentre().toFloat();
        const auto time = juce::Time::getCurrentTime();
        juce::MouseEvent event(juce::Desktop::getInstance().getMainMouseSource(), point,
            juce::ModifierKeys(juce::ModifierKeys::rightButtonModifier), 1.0f,
            0.0f, 0.0f, 0.0f, 0.0f, &button, &button, time, point, time, 1, false);
        button.mouseDown(event);
        button.mouseUp(event);
        const bool keyboard = button.keyPressed(juce::KeyPress(juce::KeyPress::F10Key,
            juce::ModifierKeys(juce::ModifierKeys::shiftModifier), 0));
        auto accessibility = button.createAccessibilityHandler();
        const bool accessible = accessibility != nullptr
            && accessibility->getCurrentState().isExpandable()
            && accessibility->getActions().invoke(juce::AccessibilityActionType::showMenu);
        button.onShowMenu = original;
        return requests == 3 && keyboard && accessible;
    }

    static bool clickFinishSurface(BalancerAudioProcessorEditor& editor)
    {
        return clickButtonAt(editor, editor.finishLearnButton.getBounds().getCentre(), editor.finishLearnButton);
    }

    static bool compactLayoutFits(BalancerAudioProcessorEditor& editor)
    {
        const auto all = editor.getLocalBounds();
        const auto panel = editor.profileBoxRect;
        const auto learn = editor.learnButton.getBounds();
        const auto creator = editor.profileCreatorButton.getBounds();
        return all.contains(editor.profileComboBox.getBounds())
            && all.contains(learn) && all.contains(creator)
            && learn.getX() >= panel.getX() && creator.getRight() <= panel.getRight()
            && learn.getY() == creator.getY()
            && creator.getX() - learn.getRight() >= 6
            && std::abs(learn.getWidth() - creator.getWidth()) <= 1
            && all.contains(editor.matchSlider.getBounds())
            && all.contains(editor.stereoMatchValueLabel.getBounds())
            && all.contains(editor.tiltValueLabel.getBounds())
            && all.contains(editor.outputValueLabel.getBounds())
            && all.contains(editor.autoGainStatusLabel.getBounds())
            && !editor.learnButton.getBounds().intersects(editor.profileCreatorButton.getBounds())
            && editor.stereoMatchValueLabel.getBottom() <= editor.bottomArea.getY()
            && editor.outputValueLabel.getBottom() <= editor.footerArea.getY()
            && editor.footerArea.getHeight() >= 20;
    }

    static bool statusIs(const BalancerAudioProcessorEditor& editor, const char* text)
    {
        return editor.getLearnStatusText().first == text;
    }

    static bool learnTextFits(const BalancerAudioProcessorEditor& editor)
    {
        const int firstIconX = editor.finishLearnButton.isVisible()
            ? editor.finishLearnButton.getX() : editor.learnButton.getRight();
        const auto fits = [&editor, firstIconX](const juce::String& text, const juce::Font& font, float height)
        {
            const auto bounds = editor.getLearnTextBounds(text, font);
            if (bounds.getX() < editor.learnButton.getX() || bounds.getRight() > firstIconX)
                return false;
            juce::GlyphArrangement glyphs;
            glyphs.addFittedText(font, text, 0.0f, 0.0f, static_cast<float>(bounds.getWidth()), height,
                juce::Justification::centred, 1);
            juce::String rendered;
            for (const auto& glyph : glyphs)
                rendered += juce::String::charToString(glyph.getCharacter());
            return rendered.removeCharacters(" ") == text.removeCharacters(" ");
        };
        const juce::Font mainFont(juce::FontOptions(11.0f, juce::Font::bold));
        const juce::Font subFont(juce::FontOptions(9.5f, juce::Font::plain));
        for (const auto* text : { "FULL LEARN", "QUICK LEARN", "CANCEL FULL", "CANCEL QUICK",
                                  "TOO LATE TO CANCEL", "NO USABLE SIGNAL",
                                  "LEARN OVERRUN", "INVALID AUDIO" })
            if (!fits(text, mainFont, 17.0f))
                return false;
        for (const auto* text : { "PROFILE READY", "RECOMMENDED", "5 SECONDS",
                                  "NO HOST TRANSPORT", "PLAY TO APPLY", "FINALIZING...",
                                  "CHECK PROFILE STATUS", "SYSTEM BUSY / TRY AGAIN",
                                  "CHECK INPUT LEVEL", "CHECK INPUT / TRY AGAIN" })
            if (!fits(text, subFont, 14.0f))
                return false;
        return true;
    }

    static bool idleLearnTextCentred(const BalancerAudioProcessorEditor& editor)
    {
        const juce::Font mainFont(juce::FontOptions(11.0f, juce::Font::bold));
        const juce::Font subFont(juce::FontOptions(9.5f, juce::Font::plain));
        const auto centre = editor.learnButton.getBounds().getCentreX();
        return editor.getLearnTextBounds("FULL LEARN", mainFont).getCentreX() == centre
            && editor.getLearnTextBounds("QUICK LEARN", mainFont).getCentreX() == centre
            && editor.getLearnTextBounds("PROFILE READY", subFont).getCentreX() == centre;
    }

    static bool profileTextCentred(BalancerAudioProcessorEditor& editor)
    {
        auto& box = editor.profileComboBox;
        juce::Label* label = nullptr;
        for (auto* child : box.getChildren())
            if (auto* candidate = dynamic_cast<juce::Label*>(child))
                label = candidate;
        if (label == nullptr || box.getNumItems() == 0
            || !label->getJustificationType().testFlags(juce::Justification::horizontallyCentred))
            return false;
        const int original = box.getSelectedItemIndex();
        bool ok = true, sawCentred = false;
        for (int item = 0; item < box.getNumItems(); ++item)
        {
            box.setSelectedItemIndex(item, juce::dontSendNotification);
            box.resized();
            const auto bounds = label->getBounds();
            const auto textWidth = juce::GlyphArrangement::getStringWidth(label->getFont(), box.getText());
            ok = ok && bounds.getX() >= 7 && bounds.getRight() <= box.getWidth() - 29
                && textWidth <= static_cast<float>(bounds.getWidth());
            if (std::abs(bounds.getCentreX() - box.getWidth() / 2) <= 1)
                sawCentred = true;
        }
        box.setSelectedItemIndex(original, juce::dontSendNotification);
        box.resized();
        return ok && sawCentred;
    }

    static bool profileCreatorFits(BalancerAudioProcessorEditor& editor)
    {
        editor.profileCreatorButton.onClick();
        const auto bounds = editor.profileCreatorComponent.getLocalBounds();
        bool fits = editor.profileCreatorComponent.isVisible();
        for (auto* child : editor.profileCreatorComponent.getChildren())
            if (child->isVisible())
                fits = fits && !child->getBounds().isEmpty() && bounds.contains(child->getBounds());
        editor.profileCreatorComponent.setVisible(false);
        return fits;
    }

    static bool saveSnapshot(BalancerAudioProcessorEditor& editor, const juce::File& destination)
    {
        juce::FileOutputStream stream(destination);
        if (!stream.openedOk())
            return false;
        juce::PNGImageFormat png;
        return png.writeImageToStream(editor.createComponentSnapshot(editor.getLocalBounds()), stream);
    }

    static bool dspUsesProfile(BalancerAudioProcessor& processor, bool master, int index)
    {
        juce::AudioBuffer<float> buffer(2, 64);
        buffer.clear();
        juce::MidiBuffer midi;
        processor.processBlock(buffer, midi);

        const auto& engine = processor.getEngine();
        const auto& expected = engine.profileManager.getProfile(master, index);
        const auto& match = engine.matchProcessor;
        if (match.controlMasterMode.load(std::memory_order_relaxed) != master
            || match.controlProfileIndex.load(std::memory_order_relaxed) != index)
            return false;
        for (size_t band = 0; band < expected.targetStereoDb.size(); ++band)
        {
            if (match.controlReferenceStereoDb[band].load(std::memory_order_relaxed) != expected.targetStereoDb[band]
                || match.stereoReferenceWidth[band].load(std::memory_order_relaxed) != expected.targetWidthDb[band])
                return false;
        }
        return true;
    }
};

int runProfileSelectionTests()
{
    int failures = 0;
    const auto check = [&failures](bool passed, const char* message)
    {
        std::printf("  [%s] %s\n", passed ? "PASS" : "FAIL", message);
        if (!passed)
            ++failures;
    };
    const auto matches = [](BalancerAudioProcessor& processor, BalancerAudioProcessorEditor& editor,
                            bool master, int index)
    {
        return processor.getMasterMode() == master
            && processor.getProfileIndex() == index
            && ProfileSelectionTestAccess::selectedIndex(editor) == index
            && ProfileSelectionTestAccess::selectedName(editor) == processor.getEngine().getProfileName(master, index)
            && ProfileSelectionTestAccess::dspUsesProfile(processor, master, index);
    };

    auto processorStorage = std::make_unique<BalancerAudioProcessor>();
    auto& processor = *processorStorage;
    processor.prepareToPlay(48000.0, 64);
    BalancerAudioProcessorEditor editor(processor);
    ProfileSelectionTestAccess::switchMode(editor, true);
    ProfileSelectionTestAccess::select(editor, 2);
    check(matches(processor, editor, true, 2), "Master non-first profile reaches UI and DSP");
    ProfileSelectionTestAccess::switchMode(editor, false);
    ProfileSelectionTestAccess::select(editor, 3);
    check(matches(processor, editor, false, 3), "Track has an independent profile");
    ProfileSelectionTestAccess::switchMode(editor, true);
    check(matches(processor, editor, true, 2), "Master selection survives Track round trip");
    ProfileSelectionTestAccess::switchMode(editor, false);
    check(matches(processor, editor, false, 3), "Track selection survives Master round trip");
    ProfileSelectionTestAccess::switchMode(editor, true);

    juce::MemoryBlock state;
    processor.getStateInformation(state);
    auto restoredStorage = std::make_unique<BalancerAudioProcessor>();
    auto& restored = *restoredStorage;
    restored.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    restored.prepareToPlay(48000.0, 64);
    BalancerAudioProcessorEditor restoredEditor(restored);
    check(matches(restored, restoredEditor, true, 2), "State restores Master selection to UI and DSP");
    ProfileSelectionTestAccess::switchMode(restoredEditor, false);
    check(matches(restored, restoredEditor, false, 3), "State restores independent Track selection");
    ProfileSelectionTestAccess::switchMode(restoredEditor, true);
    check(matches(restored, restoredEditor, true, 2), "Restored Master selection survives another mode switch");

    ProfileSelectionTestAccess::select(restoredEditor, 1);
    restored.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    ProfileSelectionTestAccess::refresh(restoredEditor);
    check(matches(restored, restoredEditor, true, 2), "Host state restore refreshes an open editor and DSP");

    ProfileSelectionTestAccess::switchAB(restoredEditor);
    ProfileSelectionTestAccess::switchMode(restoredEditor, true);
    ProfileSelectionTestAccess::select(restoredEditor, 1);
    ProfileSelectionTestAccess::switchAB(restoredEditor);
    check(matches(restored, restoredEditor, true, 2), "A/B restores both mode and Master selection");

    auto& oldState = processor.getParameters().state;
    oldState.removeProperty(BalancerAudioProcessor::trackProfileIndexProp, nullptr);
    oldState.removeProperty(BalancerAudioProcessor::masterProfileIndexProp, nullptr);
    juce::MemoryBlock legacyState;
    processor.getStateInformation(legacyState);
    auto legacyStorage = std::make_unique<BalancerAudioProcessor>();
    auto& legacy = *legacyStorage;
    legacy.setStateInformation(legacyState.getData(), static_cast<int>(legacyState.getSize()));
    legacy.prepareToPlay(48000.0, 64);
    BalancerAudioProcessorEditor legacyEditor(legacy);
    check(matches(legacy, legacyEditor, true, 2), "Legacy active profile remains selected after restore");
    ProfileSelectionTestAccess::switchMode(legacyEditor, false);
    check(matches(legacy, legacyEditor, false, 0), "Legacy state initializes the other mode independently");

    legacy.releaseResources();
    restored.releaseResources();
    processor.releaseResources();

    {
        auto source = std::make_unique<BalancerAudioProcessor>();
        juce::MemoryBlock stateWithoutMode;
        source->getStateInformation(stateWithoutMode);
        auto target = std::make_unique<BalancerAudioProcessor>();
        target->getParameters().state.setProperty(BalancerAudioProcessor::fullLearnModeProp, true, nullptr);
        target->setStateInformation(stateWithoutMode.getData(), static_cast<int>(stateWithoutMode.getSize()));
        target->prepareToPlay(48000.0, 64);
        {
            BalancerAudioProcessorEditor targetEditor(*target);
            check(ProfileSelectionTestAccess::learnModeIs(targetEditor, false, true)
                  && ProfileSelectionTestAccess::statusIs(targetEditor, "QUICK LEARN"),
                  "Restoring state without a saved mode uses Quick");
        }
        target->releaseResources();
    }

    for (const bool master : { false, true })
    {
        auto learnProcessorStorage = std::make_unique<BalancerAudioProcessor>();
        auto& learnProcessor = *learnProcessorStorage;
        learnProcessor.prepareToPlay(48000.0, 64);
        auto& engine = learnProcessor.getEngine();
        AudioAnalyzer::SpectralProfile previous;
        previous.isValid = true;
        previous.stereoDb[0] = -12.0f;
        engine.restoreLearnedProfile(previous);
        juce::AudioBuffer<float> restoreBlock(2, 64);
        restoreBlock.clear();
        juce::MidiBuffer restoreMidi;
        learnProcessor.processBlock(restoreBlock, restoreMidi);
        BalancerAudioProcessorEditor learnEditor(learnProcessor);
        learnEditor.setVisible(true);
        ProfileSelectionTestAccess::switchMode(learnEditor, master);
        ProfileSelectionTestAccess::refresh(learnEditor);

        check(ProfileSelectionTestAccess::compactLayoutFits(learnEditor),
              "Equal-width buttons fit inside the profile panel at the default size");
        check(ProfileSelectionTestAccess::learnTextFits(learnEditor),
              "Idle Learn labels fit without truncation");
        check(ProfileSelectionTestAccess::idleLearnTextCentred(learnEditor),
              "Idle Learn labels are centred on the entire button");
        check(ProfileSelectionTestAccess::profileTextCentred(learnEditor),
              "Profile names are centred without reaching the arrow");
        check(ProfileSelectionTestAccess::profileCreatorFits(learnEditor),
              "Profile Creator controls fit in the compact editor");
        learnEditor.setSize(500, 760);
        check(ProfileSelectionTestAccess::compactLayoutFits(learnEditor),
              "Equal-width buttons fit inside the profile panel at a larger host size");
        learnEditor.setSize(420, 680);
        if (master)
            if (const char* previewDir = std::getenv("BALANCER_UI_PREVIEW_DIR"))
                check(ProfileSelectionTestAccess::saveSnapshot(learnEditor,
                      juce::File(juce::String::fromUTF8(previewDir)).getChildFile("row-idle.png")),
                      "Save idle Learn row preview");
        check(ProfileSelectionTestAccess::learnModeIs(learnEditor, false, true)
              && ProfileSelectionTestAccess::statusIs(learnEditor, "QUICK LEARN"),
              "New instances default to Quick Learn in Track and Master");
        check(ProfileSelectionTestAccess::modeMenuInputs(learnEditor) && !engine.isLearning(),
              "Right click, keyboard and accessibility open the menu without starting Learn");
        ProfileSelectionTestAccess::setBypassed(learnEditor, true);
        ProfileSelectionTestAccess::selectLearnMode(learnEditor, true);
        check(ProfileSelectionTestAccess::learnModeIs(learnEditor, false, false) && !engine.isLearning(),
              "A menu result cannot change Learn mode while bypassed");
        ProfileSelectionTestAccess::setBypassed(learnEditor, false);
        for (const bool full : { true, false })
        {
            ProfileSelectionTestAccess::selectLearnMode(learnEditor, full);
            check(ProfileSelectionTestAccess::learnModeIs(learnEditor, full, true) && !engine.isLearning()
                  && ProfileSelectionTestAccess::statusIs(learnEditor, full ? "FULL LEARN" : "QUICK LEARN"),
                  full ? "Menu selects Full without starting Learn" : "Menu selects Quick without starting Learn");
            juce::MemoryBlock learnModeState;
            learnProcessor.getStateInformation(learnModeState);
            auto savedProcessor = std::make_unique<BalancerAudioProcessor>();
            savedProcessor->setStateInformation(learnModeState.getData(), static_cast<int>(learnModeState.getSize()));
            savedProcessor->prepareToPlay(48000.0, 64);
            {
                BalancerAudioProcessorEditor savedEditor(*savedProcessor);
                check(ProfileSelectionTestAccess::learnModeIs(savedEditor, full, true)
                      && ProfileSelectionTestAccess::statusIs(savedEditor, full ? "FULL LEARN" : "QUICK LEARN"),
                      full ? "Saved Full Learn mode round-trips" : "Saved Quick Learn mode round-trips");
                ProfileSelectionTestAccess::clickLearn(savedEditor);
                check(savedProcessor->getEngine().isLearning()
                      && savedProcessor->getEngine().isFullLearn() == full,
                      full ? "Restored Full starts Full Learn" : "Restored Quick starts Quick Learn");
                savedProcessor->getEngine().stopLearn();
            }
            savedProcessor->releaseResources();
        }
        check(ProfileSelectionTestAccess::clickLearnSurface(learnEditor),
              "Quick Learn main surface receives a mouse click");
        check(engine.isLearning() && !engine.isFullLearn()
              && ProfileSelectionTestAccess::learnModeIs(learnEditor, false, false)
              && ProfileSelectionTestAccess::finishIs(learnEditor, false, false)
              && ProfileSelectionTestAccess::statusIs(learnEditor, "CANCEL QUICK"),
              "Quick starts with mode locked and no Finish button");
        if (master)
            if (const char* previewDir = std::getenv("BALANCER_UI_PREVIEW_DIR"))
                check(ProfileSelectionTestAccess::saveSnapshot(learnEditor,
                      juce::File(juce::String::fromUTF8(previewDir)).getChildFile("row-quick.png")),
                      "Save active Quick Learn row preview");
        check(ProfileSelectionTestAccess::modeMenuInputs(learnEditor) && engine.isLearning(),
              "Menu inputs do not cancel active Quick Learn");
        ProfileSelectionTestAccess::selectLearnMode(learnEditor, true);
        check(!engine.isFullLearn() && ProfileSelectionTestAccess::learnModeIs(learnEditor, false, false),
              "Mode cannot change during Quick Learn");
        check(ProfileSelectionTestAccess::clickLearnSurface(learnEditor),
              "Quick cancel uses the actual Learn hit target");
        check(!engine.isLearning() && engine.getLearnedProfileForState().isValid
              && engine.getLearnedProfileForState().stereoDb[0] == -12.0f,
              "Cancelling Quick retains the previous profile");

        ProfileSelectionTestAccess::selectLearnMode(learnEditor, true);
        check(ProfileSelectionTestAccess::learnModeIs(learnEditor, true, true) && !engine.isLearning(),
              "Menu returns to Full without starting Learn");
        check(ProfileSelectionTestAccess::clickLearnSurface(learnEditor),
              "Full Learn main surface receives a mouse click");
        check(engine.isLearning() && engine.isFullLearn()
              && ProfileSelectionTestAccess::learnModeIs(learnEditor, true, false)
              && ProfileSelectionTestAccess::finishIs(learnEditor, true, true)
              && ProfileSelectionTestAccess::statusIs(learnEditor, "CANCEL FULL"),
              "Full starts with mode locked and Finish available");
        check(ProfileSelectionTestAccess::learnTextFits(learnEditor),
              "Learn status and error labels fit alongside the Finish icon");
        if (master)
            if (const char* previewDir = std::getenv("BALANCER_UI_PREVIEW_DIR"))
                check(ProfileSelectionTestAccess::saveSnapshot(learnEditor,
                      juce::File(juce::String::fromUTF8(previewDir)).getChildFile("row-full.png")),
                      "Save compact active Learn preview");
        check(ProfileSelectionTestAccess::separateLearnHitTargets(learnEditor),
              "Learn and Finish have separate hit targets");
        ProfileSelectionTestAccess::selectLearnMode(learnEditor, false);
        check(engine.isFullLearn() && ProfileSelectionTestAccess::learnModeIs(learnEditor, true, false),
              "Mode cannot change during Full Learn");
        {
            BalancerAudioProcessorEditor reopened(learnProcessor);
            check(ProfileSelectionTestAccess::learnModeIs(reopened, true, false)
                  && ProfileSelectionTestAccess::finishIs(reopened, true, true),
                  "Reopened editor displays the active Full Learn controls");
        }
        check(ProfileSelectionTestAccess::clickFinishSurface(learnEditor),
              "Finish icon has a separate mouse hit target");
        check(engine.isFinishingLearn() && ProfileSelectionTestAccess::finishIs(learnEditor, true, false),
              "Finish requests completion and cannot be requested twice");
        check(ProfileSelectionTestAccess::clickLearnSurface(learnEditor),
              "Full cancel uses the actual Learn hit target");
        check(!engine.isLearning() && engine.getLearnedProfileForState().isValid
              && engine.getLearnedProfileForState().stereoDb[0] == -12.0f,
              "Cancelling before publication retains the previous profile");
        ProfileSelectionTestAccess::clickLearn(learnEditor);
        engine.stopLearn();
        check(ProfileSelectionTestAccess::clickLearnSurface(learnEditor)
              && !engine.isLearning()
              && ProfileSelectionTestAccess::statusIs(learnEditor, "TOO LATE TO CANCEL"),
              "A stale active Learn click cannot start a new capture or claim cancellation");
        learnProcessor.releaseResources();
    }
    return failures;
}
