#include "Analysis.h"

struct Clonify : juce::AudioProcessor, juce::Thread
{
    Clonify() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                                 .withOutput ("Out", juce::AudioChannelSet::stereo())),
                Thread ("analysis") {}
    ~Clonify() override { stopThread (4000); }

    // shared state
    juce::SpinLock lock;
    Profile reference;                 // guarded by lock
    Analyzer input;                    // guarded by lock
    juce::String songName;             // guarded by lock
    std::atomic<bool> hasRef { false }, loading { false }, failed { false };
    std::atomic<float> progress { 0 }, amount { 1.0f };
    std::atomic<float> threshold { 0 }, ratio { 1 }, makeup { 0 }, widthGain { 1 };
    std::array<std::atomic<float>, 1024> scope {};
    std::atomic<int> scopePos { 0 };

    juce::dsp::Convolution eq;
    juce::dsp::Compressor<float> comp;
    juce::SmoothedValue<float> gain, side;
    juce::File file;
    double rate = 44100;

    void load (const juce::File& f)
    {
        if (loading) return;
        stopThread (4000);
        file = f; progress = 0; failed = false; loading = true;
        startThread();
    }

    void run() override
    {
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (file));
        if (reader == nullptr || reader->lengthInSamples <= 0) { failed = true; loading = false; return; }

        auto a = std::make_unique<Analyzer>();
        a->reset (reader->sampleRate);
        juce::AudioBuffer<float> block (2, 32768);
        for (juce::int64 p = 0; p < reader->lengthInSamples && ! threadShouldExit(); p += 32768)
        {
            const int n = (int) juce::jmin ((juce::int64) 32768, reader->lengthInSamples - p);
            reader->read (&block, 0, n, p, true, true);
            for (int i = 0; i < n; ++i)
                a->push (block.getSample (0, i), block.getSample (reader->numChannels > 1 ? 1 : 0, i));
            progress = (float) (p + n) / (float) reader->lengthInSamples;
        }
        if (a->profile.frames > 0 && ! threadShouldExit())
        {
            const juce::SpinLock::ScopedLockType l (lock);
            reference = a->profile;
            songName = file.getFileNameWithoutExtension();
            input.reset (rate);        // relearn your track for the new song
            hasRef = true;
        }
        else failed = true;
        loading = false;
    }

    // Builds the "preset" from reference vs. your track. Called on the message thread.
    void match()
    {
        Profile ref, in;
        {
            const juce::SpinLock::ScopedLockType l (lock);
            ref = reference; in = input.profile;
        }
        std::array<float, numBands> curve {};
        const bool ready = hasRef && in.frames >= 10;
        if (ready)
        {
            float mean = 0;
            for (int b = 0; b < numBands; ++b) { curve[(size_t) b] = ref.bandDb (b) - in.bandDb (b); mean += curve[(size_t) b] / numBands; }
            for (auto& c : curve) c = juce::jlimit (-18.0f, 18.0f, c - mean) * amount.load();

            const float extra = juce::jmax (0.0f, in.crestDb() - ref.crestDb()) * amount.load();
            ratio = juce::jlimit (1.0f, 6.0f, 1.0f + extra * 0.5f);
            threshold = juce::jlimit (-60.0f, 0.0f, in.rmsDb() + 3.0f);
            makeup = juce::jlimit (-18.0f, 18.0f, ref.rmsDb() - in.rmsDb()) * amount.load();
            const float w = juce::jlimit (0.0f, 2.5f, ref.width() / (in.width() + 1e-4f));
            widthGain = 1.0f + (w - 1.0f) * amount.load();
        }
        else { ratio = 1; threshold = 0; makeup = 0; widthGain = 1; }
        makeFilter (curve);
    }

    void makeFilter (const std::array<float, numBands>& curve)
    {
        constexpr int n = 2048;
        juce::dsp::FFT fft (11);
        std::vector<float> d ((size_t) n * 2, 0.0f);
        for (int i = 0; i <= n / 2; ++i)
        {
            const float f = juce::jmax (30.0f, (float) (i * rate / n));
            const float x = juce::jlimit (0.0f, float (numBands - 1), std::log (f / 30.0f) / std::log (600.0f) * (numBands - 1));
            const int b = juce::jmin (numBands - 2, (int) x);
            const float db = curve[(size_t) b] + (x - b) * (curve[(size_t) b + 1] - curve[(size_t) b]);
            d[(size_t) i * 2] = juce::Decibels::decibelsToGain (db);
        }
        fft.performRealOnlyInverseTransform (d.data());
        juce::AudioBuffer<float> ir (1, n);
        for (int i = 0; i < n; ++i)
        {
            const float hann = 0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * i / n);
            ir.setSample (0, i, d[(size_t) ((i + n / 2) % n)] * hann);
        }
        using C = juce::dsp::Convolution;
        eq.loadImpulseResponse (std::move (ir), rate, C::Stereo::no, C::Trim::no, C::Normalise::no);
    }

    void prepareToPlay (double sr, int blockSize) override
    {
        rate = sr;
        juce::dsp::ProcessSpec spec { sr, (juce::uint32) blockSize, 2 };
        eq.prepare (spec); comp.prepare (spec);
        comp.setAttack (15.0f); comp.setRelease (150.0f);
        gain.reset (sr, 0.2); side.reset (sr, 0.2);
        gain.setCurrentAndTargetValue (1); side.setCurrentAndTargetValue (1);
        { const juce::SpinLock::ScopedLockType l (lock); input.reset (sr); }
        setLatencySamples (1024);
        match();
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        return b.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const int n = buffer.getNumSamples();
        {
            const juce::SpinLock::ScopedTryLockType l (lock);
            if (l.isLocked() && hasRef)   // learn about 20 seconds of your audio, then hold
                for (int i = 0; i < n && input.profile.frames < (int) (20 * rate / fftSize); ++i)
                    input.push (L[i], R[i]);
        }
        juce::dsp::AudioBlock<float> block (buffer);
        juce::dsp::ProcessContextReplacing<float> context (block);
        eq.process (context);
        comp.setThreshold (threshold); comp.setRatio (ratio);
        comp.process (context);

        gain.setTargetValue (juce::Decibels::decibelsToGain (makeup.load()));
        side.setTargetValue (widthGain);
        auto clip = [] (float x) { const float a = std::abs (x);
            return a < 0.9f ? x : std::copysign (0.9f + 0.1f * std::tanh ((a - 0.9f) * 10.0f), x); };
        int p = scopePos;
        for (int i = 0; i < n; ++i)
        {
            const float g = gain.getNextValue(), m = 0.5f * (L[i] + R[i]), s = 0.5f * (L[i] - R[i]) * side.getNextValue();
            L[i] = clip ((m + s) * g); R[i] = clip ((m - s) * g);
            if ((i & 3) == 0) { scope[(size_t) p] = 0.5f * (L[i] + R[i]); p = (p + 1) % 1024; }
        }
        scopePos = p;
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Clonify"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.05; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    // Saved inside your FL project (and FL's own preset menu)
    void getStateInformation (juce::MemoryBlock& out) override
    {
        juce::MemoryOutputStream s (out, false);
        const juce::SpinLock::ScopedLockType l (lock);
        s.writeBool (hasRef); s.writeFloat (amount); s.writeString (songName);
        s.write (&reference, sizeof (Profile));
        s.write (&input.profile, sizeof (Profile));
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream s (data, (size_t) size, false);
        if ((size_t) size < 2 * sizeof (Profile)) return;
        {
            const juce::SpinLock::ScopedLockType l (lock);
            hasRef = s.readBool(); amount = s.readFloat(); songName = s.readString();
            s.read (&reference, sizeof (Profile));
            s.read (&input.profile, sizeof (Profile));
        }
        match();
    }
};

struct Editor : juce::AudioProcessorEditor, juce::FileDragAndDropTarget, juce::Timer
{
    Clonify& p;
    juce::Slider amount;
    juce::TextButton choose { "CHOOSE SONG" }, relearn { "RELEARN MY TRACK" };
    std::unique_ptr<juce::FileChooser> chooser;
    float spin = 0; int ticks = 0, lastFrames = -1; float lastAmount = -1; bool hover = false;

    Editor (Clonify& c) : AudioProcessorEditor (c), p (c)
    {
        auto& lf = getLookAndFeel();
        lf.setColour (juce::TextButton::buttonColourId, juce::Colours::black);
        lf.setColour (juce::ComboBox::outlineColourId, juce::Colours::white);
        lf.setColour (juce::Slider::trackColourId, juce::Colours::white);
        lf.setColour (juce::Slider::backgroundColourId, juce::Colours::darkgrey);
        lf.setColour (juce::Slider::thumbColourId, juce::Colours::white);
        lf.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::black);
        amount.setRange (0, 100, 1);
        amount.setValue (p.amount * 100, juce::dontSendNotification);
        amount.setTextValueSuffix ("% match");
        amount.onValueChange = [this] { p.amount = (float) amount.getValue() / 100.0f; };
        relearn.onClick = [this] { const juce::SpinLock::ScopedLockType l (p.lock); p.input.reset (p.rate); };
        choose.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser> ("Pick a song", juce::File(), "*.wav;*.mp3;*.flac;*.aif;*.aiff;*.ogg");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this] (const juce::FileChooser& fc) { if (fc.getResult().existsAsFile()) p.load (fc.getResult()); });
        };
        addAndMakeVisible (amount); addAndMakeVisible (choose); addAndMakeVisible (relearn);
        setSize (640, 420);
        startTimerHz (30);
    }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void fileDragEnter (const juce::StringArray&, int, int) override { hover = true; }
    void fileDragExit (const juce::StringArray&) override { hover = false; }
    void filesDropped (const juce::StringArray& f, int, int) override { hover = false; p.load (juce::File (f[0])); }

    void timerCallback() override
    {
        spin += 0.2f;
        if (++ticks % 15 == 0 && ! p.loading)
        {
            int frames;
            { const juce::SpinLock::ScopedLockType l (p.lock); frames = p.input.profile.frames; }
            if (frames != lastFrames || p.amount != lastAmount) { p.match(); lastFrames = frames; lastAmount = p.amount; }
        }
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        namespace Colours = juce::Colours;
        g.fillAll (Colours::black);
        g.setColour (Colours::white);
        g.setFont (juce::FontOptions (38.0f, juce::Font::bold));
        g.drawText ("CLONIFY", 0, 14, getWidth(), 44, juce::Justification::centred);

        juce::Rectangle<float> drop (30, 70, 580, 120);
        g.drawRoundedRectangle (drop, 10, hover ? 4.0f : 1.0f);
        g.setFont (juce::FontOptions (17.0f));

        juce::String name; int frames;
        { const juce::SpinLock::ScopedLockType l (p.lock); name = p.songName; frames = p.input.profile.frames; }

        if (p.loading)
        {
            juce::Path arc;
            arc.addCentredArc (320, 112, 22, 22, spin, 0, 4.5f, true);
            g.strokePath (arc, juce::PathStrokeType (4));
            g.drawRect (170, 148, 300, 8);
            g.fillRect (170.0f, 148.0f, 300.0f * p.progress, 8.0f);
            g.drawText ("CLONING... " + juce::String ((int) (p.progress * 100)) + "%", 30, 160, 580, 24, juce::Justification::centred);
        }
        else
        {
            const int need = (int) (20 * p.rate / fftSize);
            juce::String text = p.failed ? "Could not read that file. Try WAV or MP3."
                : ! p.hasRef ? "DROP A SONG HERE"
                : frames < 10 ? name + "  |  now press play on your track"
                : frames < need ? name + "  |  matching " + juce::String (100 * frames / need) + "%"
                : name + "  |  CLONED";
            g.drawFittedText (text, drop.toNearestInt().reduced (12), juce::Justification::centred, 2);
        }

        juce::Path line;
        const int start = p.scopePos;
        for (int i = 0; i < 1024; ++i)
        {
            const float x = 30.0f + i * 580.0f / 1023.0f;
            const float y = 260.0f - juce::jlimit (-1.0f, 1.0f, p.scope[(size_t) ((start + i) % 1024)].load()) * 55.0f;
            if (i == 0) line.startNewSubPath (x, y); else line.lineTo (x, y);
        }
        g.strokePath (line, juce::PathStrokeType (1.5f));
    }

    void resized() override
    {
        amount.setBounds (30, 325, 580, 30);
        choose.setBounds (120, 367, 190, 34);
        relearn.setBounds (330, 367, 190, 34);
    }
};

juce::AudioProcessorEditor* Clonify::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Clonify(); }
