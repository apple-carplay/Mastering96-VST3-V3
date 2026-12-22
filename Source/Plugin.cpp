#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;

static APVTS::ParameterLayout layout()
{
    APVTS::ParameterLayout l;
    auto add = [&](const char* id, const char* name, float lo, float hi, float def) {
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name,
              juce::NormalisableRange<float>(lo, hi, 0.1f), def));
    };
    add("in", "Gain entree (dB)", -12, 12, 0);
    add("eqLo", "EQ grave 100 Hz (dB)", -12, 12, 0);
    add("eqMid", "EQ medium (dB)", -12, 12, 0);
    add("eqFreq", "EQ frequence medium (Hz)", 200, 8000, 1000);
    add("eqHi", "EQ aigu 8 kHz (dB)", -12, 12, 0);
    add("width", "Largeur stereo (%)", 0, 200, 100);
    add("x1", "Coupure grave/medium (Hz)", 60, 500, 150);
    add("x2", "Coupure medium/aigu (Hz)", 1000, 10000, 4000);
    const char* b[] = {"Grave", "Medium", "Aigu"};
    for (int i = 0; i < 3; ++i) {
        auto n = juce::String(i);
        auto s = juce::String(b[i]);
        add(("thr" + n).toRawUTF8(), (s + " seuil (dB)").toRawUTF8(), -40, 0, -18);
        add(("rat" + n).toRawUTF8(), (s + " ratio").toRawUTF8(), 1, 10, 2);
        add(("gain" + n).toRawUTF8(), (s + " gain (dB)").toRawUTF8(), -12, 12, 0);
    }
    add("att", "Attaque (ms)", 0.5f, 100, 20);
    add("rel", "Release compresseur (ms)", 20, 1000, 200);
    add("limrel", "Release limiteur (ms)", 10, 500, 50);
    add("drive", "Maximiseur (dB)", 0, 18, 0);
    add("ceil", "Plafond (dB)", -6, 0, -1);
    add("clip", "Ecretage doux (%)", 0, 100, 0);
    l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"dith", 1}, "Dither",
          juce::StringArray{"Off", "24 bits", "16 bits"}, 0));
    return l;
}

class Mastering96 : public juce::AudioProcessor
{
public:
    Mastering96() : AudioProcessor(BusesProperties()
        .withInput("In", juce::AudioChannelSet::stereo())
        .withOutput("Out", juce::AudioChannelSet::stereo())),
        state(*this, nullptr, "P", layout()) {}

    float p(const juce::String& id) const { return state.getRawParameterValue(id)->load(); }

    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void prepareToPlay(double rate, int block) override {
        sr = rate;
        juce::dsp::ProcessSpec spec{rate, (juce::uint32) block, 2};
        updateEq();
        for (auto& f : eq) f.prepare(spec);
        for (auto* f : {&split1, &split2, &allpass}) { f->prepare(spec); f->reset(); }
        allpass.setType(juce::dsp::LinkwitzRileyFilterType::allpass);
        const int order = rate < 80000.0 ? 2 : (rate < 160000.0 ? 1 : 0);
        factor = 1 << order;
        os = std::make_unique<juce::dsp::Oversampling<float>>(2, order,
             juce::dsp::Oversampling<float>::filterHalfBandFIREquiripple, true, true);
        os->initProcessing((size_t) block);
        look = (int) (rate * 0.002) * factor + 1;
        slow = 1.0f;
        delay.setSize(2, look); delay.clear();
        req.assign((size_t) look, 1.0f); mins.assign((size_t) look, 1.0f);
        sum = look; held = 1.0f; pos = 0;
        for (auto& e : env) e = 0.0f;
        inGain.reset(rate, 0.02); drive.reset(rate, 0.02);
        setLatencySamples((look - 1) / factor + (int) os->getLatencyInSamples());
        widthS.reset(rate, 0.02); clipS.reset(rate * factor, 0.02);
    }
    void releaseResources() override {}

    void updateEq() {
        using C = juce::dsp::IIR::ArrayCoefficients<float>;
        auto g = [this](const char* id) { return juce::Decibels::decibelsToGain(p(id)); };
        *eq[0].state = C::makeLowShelf(sr, 100.0f, 0.707f, g("eqLo"));
        *eq[1].state = C::makePeakFilter(sr, p("eqFreq"), 0.8f, g("eqMid"));
        *eq[2].state = C::makeHighShelf(sr, 8000.0f, 0.707f, g("eqHi"));
    }

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        const int n = buf.getNumSamples();
        inGain.setTargetValue(juce::Decibels::decibelsToGain(p("in")));
        inGain.applyGain(buf, n);
        updateEq();
        juce::dsp::AudioBlock<float> block(buf);
        for (auto& f : eq) f.process(juce::dsp::ProcessContextReplacing<float>(block));

        split1.setCutoffFrequency(p("x1"));
        split2.setCutoffFrequency(p("x2"));
        allpass.setCutoffFrequency(p("x2"));
        float thr[3], slope[3], makeup[3];
        for (int i = 0; i < 3; ++i) {
            auto s = juce::String(i);
            thr[i] = p("thr" + s);
            slope[i] = 1.0f - 1.0f / p("rat" + s);
            makeup[i] = p("gain" + s);
        }
        auto coef = [this](float ms) { return std::exp(-1.0f / (float) (sr * ms * 0.001)); };
        const float att = coef(p("att")), rel = coef(p("rel"));
        const float osSr = (float) (sr * factor);
        const float fast = 1.0f - std::exp(-1.0f / (osSr * p("limrel") * 0.001f));
        const float slowAtt = 1.0f - std::exp(-1.0f / (osSr * 0.1f));
        const float slowRel = 1.0f - std::exp(-1.0f / (osSr * p("limrel") * 0.012f));
        widthS.setTargetValue(p("width") * 0.01f);
        clipS.setTargetValue(p("clip") * 0.01f);
        const float ceil = juce::Decibels::decibelsToGain(p("ceil"));
        drive.setTargetValue(juce::Decibels::decibelsToGain(p("drive")));
        const int dith = (int) p("dith");
        const float lsb = dith == 2 ? 1.0f / 32768.0f : 1.0f / 8388608.0f;
        auto* L = buf.getWritePointer(0);
        auto* R = buf.getWritePointer(1);

        for (int i = 0; i < n; ++i) {
            const float mid = 0.5f * (L[i] + R[i]), side = 0.5f * (L[i] - R[i]) * widthS.getNextValue();
            const float in[2] = {mid + side, mid - side};
            float band[3][2];
            for (int c = 0; c < 2; ++c) {
                float low, rest;
                split1.processSample(c, in[c], low, rest);
                split2.processSample(c, rest, band[1][c], band[2][c]);
                band[0][c] = allpass.processSample(c, low);
            }
            float out[2] = {0.0f, 0.0f};
            for (int b = 0; b < 3; ++b) {
                const float pk = juce::jmax(std::abs(band[b][0]), std::abs(band[b][1]));
                const float a = pk > env[b] ? att : rel;
                env[b] = pk + a * (env[b] - pk);
                const float x = juce::Decibels::gainToDecibels(env[b]) - thr[b];
                // genou doux de 6 dB
                const float over = x <= -3.0f ? 0.0f : (x >= 3.0f ? x : (x + 3.0f) * (x + 3.0f) / 12.0f);
                const float g = juce::Decibels::decibelsToGain(makeup[b] - over * slope[b]);
                out[0] += band[b][0] * g;
                out[1] += band[b][1] * g;
            }
            const float d = drive.getNextValue();
            L[i] = out[0] * d; R[i] = out[1] * d;
        }

        // Ecretage et limiteur en surechantillonnage
        auto up = os->processSamplesUp(block);
        float* u[2] = {up.getChannelPointer(0), up.getChannelPointer(1)};
        const float knee = 0.8f * ceil, room = ceil - knee;
        for (size_t i = 0; i < up.getNumSamples(); ++i) {
            float out[2];
            const float amt = clipS.getNextValue();
            for (int c = 0; c < 2; ++c) {
                const float v = u[c][i], mag = std::abs(v);
                const float soft = mag > knee
                    ? std::copysign(knee + room * std::tanh((mag - knee) / room), v) : v;
                out[c] = v + amt * (soft - v);
            }
            const float peak = juce::jmax(std::abs(out[0]), std::abs(out[1]));
            req[(size_t) pos] = peak > ceil ? ceil / peak : 1.0f;
            const float m = *std::min_element(req.begin(), req.end());
            held = m < held ? m : held + (m - held) * fast;
            slow += (m - slow) * (m < slow ? slowAtt : slowRel);
            const float both = juce::jmin(held, slow);
            sum += both - mins[(size_t) pos];
            mins[(size_t) pos] = both;
            const float gain = (float) (sum / look);
            const int next = (pos + 1) % look;
            for (int c = 0; c < 2; ++c) {
                delay.setSample(c, pos, out[c]);
                u[c][i] = delay.getSample(c, next) * gain;
            }
            pos = next;
        }
        os->processSamplesDown(block);

        // Securite au plafond, puis dither
        for (int c = 0; c < 2; ++c) {
            auto* w = buf.getWritePointer(c);
            for (int i = 0; i < n; ++i) {
                float y = juce::jlimit(-ceil, ceil, w[i]);
                if (dith > 0)
                    y = juce::jlimit(-1.0f, 1.0f - lsb,
                        std::round(y / lsb + rng.nextFloat() - rng.nextFloat()) * lsb);
                w[i] = y;
            }
        }
    }

    juce::AudioProcessorEditor* createEditor() override {
        auto* e = new juce::GenericAudioProcessorEditor(*this);
        e->setSize(520, 700);
        return e;
    }
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Mastering96"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& d) override {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, d);
    }
    void setStateInformation(const void* data, int size) override {
        if (auto xml = getXmlFromBinary(data, size)) state.replaceState(juce::ValueTree::fromXml(*xml));
    }

private:
    APVTS state;
    juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>> eq[3];
    juce::dsp::LinkwitzRileyFilter<float> split1, split2, allpass;
    juce::SmoothedValue<float> inGain{1.0f}, drive{1.0f};
    juce::AudioBuffer<float> delay;
    std::vector<float> req, mins;
    juce::Random rng;
    double sr = 96000.0, sum = 0.0;
    float env[3] = {}, held = 1.0f;
    int look = 2, pos = 0, factor = 1;
    float slow = 1.0f;
    std::unique_ptr<juce::dsp::Oversampling<float>> os;
    juce::SmoothedValue<float> widthS{1.0f}, clipS{0.0f};
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Mastering96(); }
