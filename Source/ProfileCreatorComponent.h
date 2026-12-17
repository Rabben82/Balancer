#pragma once

#include <JuceHeader.h>
#include "DSP/ProfileAnalyzer.h"
#include <atomic>
#include <functional>
#include <memory>
#include <utility>

class ProfileCreatorComponent final : public juce::Component,
    private juce::ListBoxModel,
    private juce::Timer
{
public:
    ProfileCreatorComponent()
        : progressBar(progressForDisplay)
    {
        titleLabel.setText("PROFILE CREATOR", juce::dontSendNotification);
        titleLabel.setFont(juce::FontOptions(20.0f, juce::Font::bold));
        titleLabel.setColour(juce::Label::textColourId, juce::Colours::white);
        addAndMakeVisible(titleLabel);

        descriptionLabel.setText(
            "Build a reference profile from multiple full-length audio files. "
            "Files are analyzed locally and are not copied into the profile.",
            juce::dontSendNotification);
        descriptionLabel.setJustificationType(juce::Justification::topLeft);
        descriptionLabel.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        descriptionLabel.setFont(juce::FontOptions(12.0f));
        addAndMakeVisible(descriptionLabel);

        fileList.setModel(this);
        fileList.setMultipleSelectionEnabled(true);
        fileList.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff171a28));
        fileList.setColour(juce::ListBox::outlineColourId, juce::Colour(0xff41465d));
        addAndMakeVisible(fileList);

        addButton.setButtonText("ADD FILES");
        addButton.onClick = [this] { chooseFiles(); };
        addAndMakeVisible(addButton);

        removeButton.setButtonText("REMOVE SELECTED");
        removeButton.onClick = [this] { removeSelectedFiles(); };
        addAndMakeVisible(removeButton);

        analyzeButton.setButtonText("ANALYZE REFERENCES");
        analyzeButton.onClick = [this] { startAnalysis(); };
        addAndMakeVisible(analyzeButton);

        cancelButton.setButtonText("CANCEL ANALYSIS");
        cancelButton.onClick = [this] { cancelAnalysis(); };
        cancelButton.setEnabled(false);
        addAndMakeVisible(cancelButton);

        closeButton.setButtonText("CLOSE");
        closeButton.onClick = [this]
        {
            if (onClose)
                onClose();
        };
        addAndMakeVisible(closeButton);

        statusLabel.setText("Add at least two stereo reference tracks to begin.",
            juce::dontSendNotification);
        statusLabel.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        statusLabel.setFont(juce::FontOptions(11.5f));
        statusLabel.setJustificationType(juce::Justification::topLeft);
        addAndMakeVisible(statusLabel);

        profileNameLabel.setText("PROFILE NAME", juce::dontSendNotification);
        profileNameLabel.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        profileNameLabel.setFont(juce::FontOptions(10.0f, juce::Font::bold));
        addAndMakeVisible(profileNameLabel);

        profileNameEditor.setText("Atmospheric Modern Metal", juce::dontSendNotification);
        profileNameEditor.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff171a28));
        profileNameEditor.setColour(juce::TextEditor::textColourId, juce::Colours::white);
        profileNameEditor.setColour(juce::TextEditor::outlineColourId, juce::Colour(0xff41465d));
        addAndMakeVisible(profileNameEditor);

        profileDescriptionLabel.setText("PROFILE DESCRIPTION", juce::dontSendNotification);
        profileDescriptionLabel.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        profileDescriptionLabel.setFont(juce::FontOptions(10.0f, juce::Font::bold));
        addAndMakeVisible(profileDescriptionLabel);

        profileDescriptionEditor.setMultiLine(true);
        profileDescriptionEditor.setReturnKeyStartsNewLine(true);
        profileDescriptionEditor.setText(
            "Wide atmospheric guitars, controlled low-end, punchy drums, polished vocals and modern electronic textures. Inspired by the production aesthetics of Dayseeker, Bad Omens, Bring Me The Horizon, Wind Walkers, Sleep Theory and Sleep Token.",
            juce::dontSendNotification);
        profileDescriptionEditor.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff171a28));
        profileDescriptionEditor.setColour(juce::TextEditor::textColourId, juce::Colours::white);
        profileDescriptionEditor.setColour(juce::TextEditor::outlineColourId, juce::Colour(0xff41465d));
        addAndMakeVisible(profileDescriptionEditor);

        saveButton.setButtonText("SAVE MASTER PROFILE");
        saveButton.setEnabled(false);
        saveButton.onClick = [this] { saveProfile(); };
        addAndMakeVisible(saveButton);

        progressBar.setColour(juce::ProgressBar::backgroundColourId, juce::Colour(0xff171a28));
        progressBar.setColour(juce::ProgressBar::foregroundColourId, juce::Colour(0xff28c7d9));
        addAndMakeVisible(progressBar);

        setSize(420, 685);
        startTimerHz(15);
    }

    ~ProfileCreatorComponent() override
    {
        stopTimer();
        if (cancelRequested)
            cancelRequested->store(true, std::memory_order_release);
        threadPool.removeAllJobs(true, 5000);
    }

    std::function<void()> onClose;
    std::function<bool(const ProfileAnalyzer::ProfileResult&, const juce::String&,
        const juce::String&)> onSave;

    const ProfileAnalyzer::ProfileResult* getLastResult() const noexcept
    {
        return lastResult.get();
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff101321));
        g.setColour(juce::Colour(0xff252a40));
        g.drawRoundedRectangle(getLocalBounds().toFloat().reduced(8.0f), 10.0f, 1.0f);
        g.setColour(juce::Colour(0xff28c7d9).withAlpha(0.7f));
        g.drawHorizontalLine(58, 18.0f, static_cast<float>(getWidth() - 18));
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(20);
        titleLabel.setBounds(area.removeFromTop(34));
        area.removeFromTop(8);
        descriptionLabel.setBounds(area.removeFromTop(42));
        area.removeFromTop(8);
        fileList.setBounds(area.removeFromTop(185));
        area.removeFromTop(8);

        auto fileButtons = area.removeFromTop(30);
        addButton.setBounds(fileButtons.removeFromLeft(112));
        fileButtons.removeFromLeft(8);
        removeButton.setBounds(fileButtons.removeFromLeft(156));
        fileButtons.removeFromLeft(8);
        closeButton.setBounds(fileButtons.removeFromLeft(92));

        area.removeFromTop(10);
        auto analysisButtons = area.removeFromTop(34);
        analyzeButton.setBounds(analysisButtons.removeFromLeft(210));
        analysisButtons.removeFromLeft(10);
        cancelButton.setBounds(analysisButtons.removeFromLeft(150));
        area.removeFromTop(8);
        progressBar.setBounds(area.removeFromTop(18));
        area.removeFromTop(8);
        statusLabel.setBounds(area.removeFromTop(52));
        area.removeFromTop(8);
        profileNameLabel.setBounds(area.removeFromTop(16));
        area.removeFromTop(4);
        profileNameEditor.setBounds(area.removeFromTop(28));
        area.removeFromTop(6);
        profileDescriptionLabel.setBounds(area.removeFromTop(16));
        area.removeFromTop(4);
        profileDescriptionEditor.setBounds(area.removeFromTop(42));
        area.removeFromTop(8);
        saveButton.setBounds(area.removeFromTop(32));
    }

private:
    class AnalysisJob final : public juce::ThreadPoolJob
    {
    public:
        AnalysisJob(ProfileCreatorComponent& owner,
            juce::Array<juce::File> selectedFiles,
            std::shared_ptr<std::atomic<bool>> cancel,
            std::shared_ptr<std::atomic<float>> progress)
            : juce::ThreadPoolJob("Balancer profile analysis"),
              safeOwner(&owner),
              files(std::move(selectedFiles)),
              cancelRequested(std::move(cancel)),
              progressValue(std::move(progress))
        {
        }

        JobStatus runJob() override
        {
            auto result = ProfileAnalyzer::analyzeFiles(
                files, cancelRequested.get(), progressValue.get());

            juce::MessageManager::callAsync(
                [safe = safeOwner, completed = std::move(result)]() mutable
                {
                    if (safe != nullptr)
                        safe->analysisFinished(std::move(completed));
                });

            return jobHasFinished;
        }

    private:
        juce::Component::SafePointer<ProfileCreatorComponent> safeOwner;
        juce::Array<juce::File> files;
        std::shared_ptr<std::atomic<bool>> cancelRequested;
        std::shared_ptr<std::atomic<float>> progressValue;
    };

    int getNumRows() override
    {
        return referenceFiles.size();
    }

    void paintListBoxItem(int row, juce::Graphics& g,
        int width, int height, bool rowIsSelected) override
    {
        if (!juce::isPositiveAndBelow(row, referenceFiles.size()))
            return;

        if (rowIsSelected)
            g.fillAll(juce::Colour(0xff303850));

        g.setColour(juce::Colours::white);
        g.setFont(juce::FontOptions(12.0f));
        g.drawText(referenceFiles.getReference(row).getFileName(),
            10, 0, width - 20, height, juce::Justification::centredLeft, true);
    }

    void chooseFiles()
    {
        if (isAnalyzing)
            return;

        fileChooser = std::make_unique<juce::FileChooser>(
            "Choose reference audio files", juce::File{},
            "*.wav;*.aif;*.aiff;*.flac;*.ogg");

        juce::Component::SafePointer<ProfileCreatorComponent> safeThis(this);
        fileChooser->launchAsync(
            juce::FileBrowserComponent::openMode
            | juce::FileBrowserComponent::canSelectFiles
            | juce::FileBrowserComponent::canSelectMultipleItems,
            [safeThis](const juce::FileChooser& chooser)
            {
                if (safeThis == nullptr)
                    return;

                for (const auto& file : chooser.getResults())
                {
                    bool alreadyAdded = false;
                    for (const auto& existing : safeThis->referenceFiles)
                        alreadyAdded = alreadyAdded || existing == file;

                    if (!alreadyAdded)
                        safeThis->referenceFiles.add(file);
                }

                safeThis->fileList.updateContent();
                safeThis->statusLabel.setText(
                    juce::String(safeThis->referenceFiles.size()) + " reference file(s) selected.",
                    juce::dontSendNotification);
                safeThis->fileChooser.reset();
            });
    }

    void removeSelectedFiles()
    {
        if (isAnalyzing)
            return;

        auto selectedRows = fileList.getSelectedRows();
        for (int i = selectedRows.size(); --i >= 0;)
            referenceFiles.remove(selectedRows[i]);

        fileList.deselectAllRows();
        fileList.updateContent();
        statusLabel.setText(
            juce::String(referenceFiles.size()) + " reference file(s) selected.",
            juce::dontSendNotification);
    }

    void startAnalysis()
    {
        if (isAnalyzing || referenceFiles.size() < 2)
        {
            statusLabel.setText("Please add at least two reference files.",
                juce::dontSendNotification);
            return;
        }

        lastResult.reset();
        saveButton.setEnabled(false);
        cancelRequested = std::make_shared<std::atomic<bool>>(false);
        progressValue = std::make_shared<std::atomic<float>>(0.0f);
        progressForDisplay = 0.0;
        isAnalyzing = true;
        setFileControlsEnabled(false);
        cancelButton.setEnabled(true);
        statusLabel.setText("Analyzing full-length tracks in the background...",
            juce::dontSendNotification);

        threadPool.addJob(new AnalysisJob(*this, referenceFiles,
            cancelRequested, progressValue), true);
    }

    void cancelAnalysis()
    {
        if (isAnalyzing && cancelRequested)
        {
            cancelRequested->store(true, std::memory_order_release);
            cancelButton.setEnabled(false);
            statusLabel.setText("Cancelling analysis...", juce::dontSendNotification);
        }
    }

    void analysisFinished(ProfileAnalyzer::ProfileResult result)
    {
        isAnalyzing = false;
        cancelButton.setEnabled(false);
        setFileControlsEnabled(true);
        progressForDisplay = result.wasCancelled ? 0.0 : 1.0;

        if (result.wasCancelled)
        {
            statusLabel.setText("Analysis cancelled. Your selected files are still in the list.",
                juce::dontSendNotification);
            return;
        }

        lastResult = std::make_unique<ProfileAnalyzer::ProfileResult>(std::move(result));
        saveButton.setEnabled(lastResult->isValid);

        int validCount = 0;
        for (const auto& track : lastResult->tracks)
            if (track.isValid)
                ++validCount;

        juce::String summary = lastResult->isValid
            ? "Analysis complete: " + juce::String(validCount) + " of "
                + juce::String(static_cast<int>(lastResult->tracks.size())) + " tracks accepted."
            : "Analysis could not create a profile. At least two valid tracks are required.";

        for (const auto& error : lastResult->errors)
            summary += "\n• " + error;

        statusLabel.setText(summary, juce::dontSendNotification);
    }

    void saveProfile()
    {
        if (lastResult == nullptr || !lastResult->isValid)
            return;

        const auto name = profileNameEditor.getText().trim();
        if (name.isEmpty())
        {
            statusLabel.setText("Enter a profile name before saving.", juce::dontSendNotification);
            return;
        }

        if (onSave && onSave(*lastResult, name, profileDescriptionEditor.getText()))
        {
            statusLabel.setText("Profile saved and added to the Master profile list.",
                juce::dontSendNotification);
            saveButton.setEnabled(false);
        }
        else
        {
            statusLabel.setText("Could not save the profile. Check the name and available profile slots.",
                juce::dontSendNotification);
        }
    }

    void setFileControlsEnabled(bool enabled)
    {
        addButton.setEnabled(enabled);
        removeButton.setEnabled(enabled);
        analyzeButton.setEnabled(enabled);
    }

    void timerCallback() override
    {
        if (isAnalyzing && progressValue)
            progressForDisplay = static_cast<double>(
                progressValue->load(std::memory_order_acquire));
    }

    juce::Label titleLabel;
    juce::Label descriptionLabel;
    juce::Label statusLabel;
    juce::Label profileNameLabel;
    juce::Label profileDescriptionLabel;
    juce::TextEditor profileNameEditor;
    juce::TextEditor profileDescriptionEditor;
    juce::TextButton saveButton;
    juce::ListBox fileList;
    juce::TextButton addButton;
    juce::TextButton removeButton;
    juce::TextButton analyzeButton;
    juce::TextButton cancelButton;
    juce::TextButton closeButton;
    double progressForDisplay = 0.0;
    juce::ProgressBar progressBar;
    juce::Array<juce::File> referenceFiles;
    std::unique_ptr<juce::FileChooser> fileChooser;
    juce::ThreadPool threadPool{ 1 };
    std::shared_ptr<std::atomic<bool>> cancelRequested;
    std::shared_ptr<std::atomic<float>> progressValue;
    std::unique_ptr<ProfileAnalyzer::ProfileResult> lastResult;
    bool isAnalyzing = false;
};
