#pragma once
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <array>

constexpr int fftOrder = 12, fftSize = 1 << fftOrder, numBands = 32;

struct Profile
{
    std::array<double, fftSize / 2> power {};
    double energy = 0, crest = 0, mid = 0, side = 0, sampleRate = 44100;
    int frames = 0;

    float rmsDb() const   { return (float) (10.0 * std::log10 (energy / juce::jmax (1, frames) + 1e-12)); }
    float crestDb() const { return (float) (crest / juce::jmax (1, frames)); }
    float width() const   { return (float) std::sqrt (side / (mid + 1e-12)); }

    static float bandFreq (int b) { return 30.0f * std::pow (600.0f, b / float (numBands - 1)); }

    float bandDb (int b) const
    {
        const double binHz = sampleRate / fftSize, f = bandFreq (b);
        int lo = juce::jlimit (1, fftSize / 2 - 1, (int) (f * 0.89 / binHz));
        int hi = juce::jlimit (lo, fftSize / 2 - 1, (int) (f * 1.12 / binHz));
        double sum = 0;
        for (int i = lo; i <= hi; ++i) sum += power[(size_t) i];
        return (float) (10.0 * std::log10 (sum / ((hi - lo + 1) * juce::jmax (1, frames)) + 1e-12));
    }
};

class Analyzer
{
public:
    Profile profile;

    void reset (double sr) { profile = {}; profile.sampleRate = sr; pos = 0; }

    void push (float l, float r)
    {
        left[(size_t) pos] = l; right[(size_t) pos] = r;
        if (++pos == fftSize) { analyse(); pos = 0; }
    }

private:
    std::array<float, fftSize> left {}, right {};
    std::array<float, fftSize * 2> data {};
    juce::dsp::FFT fft { fftOrder };
    juce::dsp::WindowingFunction<float> window { (size_t) fftSize, juce::dsp::WindowingFunction<float>::hann };
    int pos = 0;

    void analyse()
    {
        double sq = 0, m = 0, s = 0; float peak = 0;
        data.fill (0.0f);
        for (size_t i = 0; i < fftSize; ++i)
        {
            const float mm = 0.5f * (left[i] + right[i]), ss = 0.5f * (left[i] - right[i]);
            data[i] = mm; m += mm * mm; s += ss * ss;
            sq += 0.5 * (left[i] * left[i] + right[i] * right[i]);
            peak = juce::jmax (peak, std::abs (left[i]), std::abs (right[i]));
        }
        sq /= fftSize;
        if (sq < 1e-5) return; // ignore silence

        window.multiplyWithWindowingTable (data.data(), fftSize);
        fft.performFrequencyOnlyForwardTransform (data.data());
        for (size_t i = 0; i < fftSize / 2; ++i) profile.power[i] += data[i] * data[i];

        profile.energy += sq; profile.mid += m; profile.side += s;
        profile.crest += 20.0 * std::log10 (peak / std::sqrt (sq));
        ++profile.frames;
    }
};
