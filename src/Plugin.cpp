#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_gui_extra/juce_gui_extra.h>
#include "GrooveEngine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

namespace {
const auto lime=juce::Colour(0xffdaf775);
const auto bg=juce::Colour(0xff151719);
const auto panel=juce::Colour(0xff202427);
const auto muted=juce::Colour(0xffa4acaa);
const auto ink=juce::Colour(0xffedf0e9);

class Processor final:public juce::AudioProcessor {
    juce::SpinLock lock;
    groove::Audio audition;
    double sourceRate=48000,hostRate=48000,cursor=0;
    bool playing=false,loopPlayback=true;
public:
    Processor():AudioProcessor(BusesProperties().withOutput("Output",juce::AudioChannelSet::stereo(),true)) {}
    const juce::String getName() const override{return "The Groove";}
    void prepareToPlay(double sr,int) override{hostRate=sr;}
    void releaseResources() override{}
    bool isBusesLayoutSupported(const BusesLayout& l)const override{return l.getMainOutputChannelSet()==juce::AudioChannelSet::stereo();}
    void processBlock(juce::AudioBuffer<float>& buffer,juce::MidiBuffer&) override{
        buffer.clear();
        const juce::SpinLock::ScopedTryLockType guard(lock);
        if(!guard.isLocked()||!playing||audition.empty())return;
        const int length=int(audition[0].size());
        for(int i=0;i<buffer.getNumSamples();++i){
            if(cursor>=length){if(loopPlayback)cursor=std::fmod(cursor,double(length));else{playing=false;cursor=0;break;}}
            int index=int(cursor);float f=float(cursor-index);
            for(int c=0;c<buffer.getNumChannels();++c){
                auto& channel=audition[std::min(size_t(c),audition.size()-1)];
                buffer.setSample(c,i,channel[size_t(index)]*(1-f)+channel[size_t(index+1<length?index+1:(loopPlayback?0:length-1))]*f);
            }cursor+=sourceRate/std::max(1.,hostRate);
        }
    }
    void setAudio(const groove::Audio& a,double sr){
        auto copy=a;
        const juce::SpinLock::ScopedLockType guard(lock);
        bool keep=playing&&!audition.empty()&&!copy.empty()&&audition[0].size()==copy[0].size()&&sourceRate==sr;
        audition.swap(copy);sourceRate=sr;if(!keep){cursor=0;playing=false;}
    }
    void setLoopPlayback(bool on){const juce::SpinLock::ScopedLockType guard(lock);loopPlayback=on;}
    void play(){const juce::SpinLock::ScopedLockType guard(lock);cursor=0;playing=!audition.empty();}
    void stop(){const juce::SpinLock::ScopedLockType guard(lock);playing=false;cursor=0;}
    bool hasEditor() const override{return true;}
    juce::AudioProcessorEditor* createEditor() override;
    double getTailLengthSeconds() const override{return 0;}
    bool acceptsMidi()const override{return false;}
    bool producesMidi()const override{return false;}
    bool isMidiEffect() const override{return false;}
    int getNumPrograms()override{return 1;}
    int getCurrentProgram()override{return 0;}
    void setCurrentProgram(int)override{}
    const juce::String getProgramName(int)override{return {};}
    void changeProgramName(int,const juce::String&)override{}
    void getStateInformation(juce::MemoryBlock& b)override{b.reset();}
    void setStateInformation(const void*,int)override{}
};
juce::Colour instrumentColour(groove::Instrument inst){
    using I=groove::Instrument;
    switch(inst){
        case I::Kick:return juce::Colour(0xff70a7ff);
        case I::HiHat:return lime;
        case I::Shaker:return juce::Colour(0xff68e4d8);
        case I::Conga:return juce::Colour(0xffffb16e);
        case I::Bongo:return juce::Colour(0xffffd66b);
        case I::Timbale:return juce::Colour(0xffc7a0ff);
        case I::HandDrum:return juce::Colour(0xffe6a980);
        case I::TopPerc:return juce::Colour(0xff91d6b8);
        default:return juce::Colour(0xffb0b7b6);
    }
}
class Wave final:public juce::Component {
public:
    const groove::Audio* audio=nullptr;
    const std::vector<groove::Hit>* hits=nullptr;
    const std::vector<int>* targets=nullptr;
    double sr=48000;
    bool freeMode=false;
    groove::Instrument filter=groove::Instrument::All;
    int selected=-1;
    std::function<void(int,double)> move;
    std::function<void(int)> lockHit,remove;
    std::function<void(int,groove::Instrument)> changeInstrument;
    std::function<void(int)> add;
    std::function<void()> changed,onSelection;
    Wave(){setMouseCursor(juce::MouseCursor::CrosshairCursor);}
    void paint(juce::Graphics& g)override{
        const auto bounds=getLocalBounds().toFloat();
        g.setColour(panel);g.fillRoundedRectangle(bounds,8);
        if(!audio||audio->empty()||audio->front().empty()){
            g.setColour(muted);g.setFont(18);g.drawFittedText("DROP A PERCUSSION LOOP HERE",getLocalBounds(),juce::Justification::centred,1);
            return;
        }
        const int n=int(audio->front().size()),w=getWidth();const float top=43.f,half=(getHeight()+top)*.5f,amp=std::max(5.f,(getHeight()-top)*.44f);
        g.setColour(juce::Colour(0xff343b3c));g.drawHorizontalLine(int(half),0,float(w));
        g.setColour(juce::Colour(0xff636e69));
        for(int x=0;x<w;++x){
            int a=int(int64_t(x)*n/std::max(w,1)),b=std::min(n,std::max(a+1,int(int64_t(x+1)*n/std::max(w,1))));
            float lo=0,hi=0;for(auto& channel:*audio)for(int j=a;j<b;++j){lo=std::min(lo,channel[size_t(j)]);hi=std::max(hi,channel[size_t(j)]);}
            g.drawVerticalLine(x,half-clampValue(hi)*amp,half-clampValue(lo)*amp);
        }
        if(!hits)return;
        // Two collision-aware lanes keep labels attached to their markers.
        // Selection is always labelled; very close neighbours remain visible
        // as coloured dots and can be clicked to inspect their full name.
        std::array<float,2> endOfLane{-100.f,-100.f};g.setFont(juce::FontOptions(10.5f,juce::Font::bold));
        for(size_t i=0;i<hits->size();++i){
            const auto& hit=(*hits)[i];
            float x=float(hit.sample)*w/n,y=float(targets&&i<targets->size()?(*targets)[i]:hit.sample)*w/n;
            bool active=groove::instrumentMatches(filter,hit.instrument);
            bool sel=int(i)==selected;
            auto colour=instrumentColour(hit.instrument).withAlpha(active?1.f:.25f);
            g.setColour(colour.withAlpha(active?.22f:.09f));g.drawVerticalLine(int(x),43,float(getHeight()-7));
            g.setColour(colour);g.drawVerticalLine(int(y),37,float(getHeight()-8));g.fillEllipse(y-3.5f,31,7,7);
            if(hit.locked||sel){g.setColour(sel?juce::Colours::white:juce::Colour(0xffa4acaa));g.drawEllipse(y-5.5f,29,11,11,1.2f);}
            juce::String label(groove::instrumentShort(hit.instrument));
            if(hit.instrument==groove::Instrument::Kick&&!hit.instrumentManual)label+="?";
            float width=std::max(29.f,float(label.length())*6.4f+5.f);
            width=std::min(width,float(w));float left=juce::jlimit(0.f,std::max(0.f,w-width),y-width*.5f);
            int lane=-1;for(int l=0;l<2;++l)if(left>=endOfLane[size_t(l)]+2){lane=l;break;}
            if(lane<0&&sel)lane=0;
            if(lane>=0){
                float labelY=lane==0?1.f:15.f;
                if(sel){g.setColour(juce::Colour(0xff343d38));g.fillRoundedRectangle(left,labelY,width,14,2);}
                g.setColour(sel?juce::Colours::white:colour);
                g.drawFittedText(label,juce::Rectangle<int>(int(left),int(labelY),int(width),14),juce::Justification::centred,1);
                endOfLane[size_t(lane)]=std::max(endOfLane[size_t(lane)],left+width);
            }
        }
    }
    static float clampValue(float x){return juce::jlimit(-1.f,1.f,x);}
    int nearest(float x)const{
        if(!hits||!audio||audio->empty())return -1;int best=-1;float distance=12;
        for(size_t i=0;i<hits->size();++i){
            int p=targets&&i<targets->size()?(*targets)[i]:(*hits)[i].sample;
            float diff=std::abs(x-float(p)*getWidth()/audio->front().size());
            if(diff<distance){distance=diff;best=int(i);}
        }return best;
    }
    void showMarkerMenu(int i){
        if(!hits||i<0||i>=int(hits->size()))return;
        const auto& h=(*hits)[size_t(i)];
        juce::PopupMenu menu;
        menu.addSectionHeader("Transient instrument");
        for(int j=int(groove::Instrument::Unknown);j<=int(groove::Instrument::TopPerc);++j){
            auto inst=groove::Instrument(j);menu.addItem(100+j,groove::instrumentName(inst),true,h.instrument==inst);
        }
        menu.addSeparator();menu.addItem(1,h.locked?"Unlock transient":"Lock transient");menu.addItem(2,"Remove transient");
        auto safe=juce::Component::SafePointer<Wave>(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),[safe,i](int result){
            if(!safe||!safe->hits||i<0||i>=int(safe->hits->size())||result==0)return;
            if(result==1&&safe->lockHit)safe->lockHit(i);
            else if(result==2&&safe->remove){safe->selected=-1;safe->remove(i);}
            else if(result>=100&&safe->changeInstrument)safe->changeInstrument(i,groove::Instrument(result-100));
            if(safe->onSelection)safe->onSelection();
        });
    }
    void mouseDown(const juce::MouseEvent& e)override{
        selected=nearest(e.position.x);
        if(e.mods.isShiftDown()&&audio&&!audio->empty()&&add){
            add(juce::jlimit(0,int(audio->front().size())-1,int(e.position.x*audio->front().size()/std::max(1,getWidth()))));return;
        }
        if(onSelection)onSelection();
        if(e.mods.isPopupMenu()&&selected>=0){showMarkerMenu(selected);return;}
        repaint();
    }
    void mouseDrag(const juce::MouseEvent& e)override{
        if(!freeMode||selected<0||!hits||!audio||audio->empty()||!move||e.mods.isPopupMenu())return;
        if(!groove::instrumentMatches(filter,(*hits)[size_t(selected)].instrument))return;
        const double desired=e.position.x*audio->front().size()/std::max(1,getWidth());
        move(selected,1000*(desired-(*hits)[size_t(selected)].sample)/sr);
        repaint();
    }
    void mouseUp(const juce::MouseEvent& e)override{if(changed&&!e.mods.isPopupMenu())changed();}
    void mouseDoubleClick(const juce::MouseEvent& e)override{int i=nearest(e.position.x);if(i>=0&&lockHit)lockHit(i);}
};
class DragButton final:public juce::TextButton {
public:
    std::function<juce::File()> produce;
    bool triggered=false;
    DragButton():TextButton("DRAG WAV ↗"){}
    void mouseDown(const juce::MouseEvent& e)override{triggered=false;TextButton::mouseDown(e);}
    void mouseDrag(const juce::MouseEvent& e)override{
        if(!triggered&&e.getDistanceFromDragStart()>5&&produce){
            triggered=true;auto file=produce();
            if(file.existsAsFile())juce::DragAndDropContainer::performExternalDragDropOfFiles(juce::StringArray{file.getFullPathName()},false,this);
        }
    }
};
class Editor final:public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget {
    Processor& proc;
    juce::AudioFormatManager formats;
    juce::LookAndFeel_V4 style;
    juce::TextButton load{"LOAD LOOP"},play{"PREVIEW"},stop{"STOP"},reset{"RESET"},save{"EXPORT WAV"},original{"ORIGINAL"},loadRef{"LOAD REFERENCE"};
    DragButton drag;
    juce::ComboBox mode,profile,preset,grid,applyTo;
    juce::Slider bpm,swing,intensity,human,sense,refBpm;
    juce::ToggleButton kick{"LOCK KICK"},loopPreview{"LOOP PREVIEW"};
    juce::Label fileName,info,refInfo,markerInfo;
    Wave wave;
    juce::Rectangle<int> mapArea;
    std::unique_ptr<juce::FileChooser> chooser;
    groove::Audio source,rendered,referenceAudio;
    groove::GrooveMap referenceMap;
    double referenceSr=48000;
    juce::String referenceName;
    std::vector<groove::Hit> hits;
    std::vector<int> dest;
    groove::Settings settings;
    double sr=48000;
    juce::String stem="Loop";
    bool sourcePreview=false;
    bool sourceMayHaveKick=true;
    juce::String bpmStatus="Set source BPM";
    std::vector<std::unique_ptr<juce::Label>> labels;
    void setupLabel(juce::Component& target,const juce::String& text){
        auto lbl=std::make_unique<juce::Label>();lbl->setText(text,juce::dontSendNotification);lbl->setColour(juce::Label::textColourId,muted);lbl->setFont(12);lbl->setJustificationType(juce::Justification::centred);lbl->attachToComponent(&target,false);addAndMakeVisible(*lbl);labels.push_back(std::move(lbl));
    }
    void combo(juce::ComboBox& c,const juce::StringArray& options,int initial,const juce::String& name){
        addAndMakeVisible(c);for(int i=0;i<options.size();++i)c.addItem(options[i],i+1);c.setSelectedId(initial,juce::dontSendNotification);setupLabel(c,name);
    }
    void setupSlider(juce::Slider& c,double min,double max,double step,double initial,const juce::String& name,const juce::String& suffix={}){
        addAndMakeVisible(c);c.setRange(min,max,step);c.setValue(initial,juce::dontSendNotification);c.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);c.setTextBoxStyle(juce::Slider::TextBoxBelow,false,74,22);c.setTextValueSuffix(suffix);setupLabel(c,name);
    }
    void updateSettings(){
        settings.bpm=bpm.getValue();settings.swing=swing.getValue();settings.strength=intensity.getValue();settings.humanize=human.getValue();
        settings.divisions=grid.getSelectedId()==1?4:2;
        settings.freeMode=mode.getSelectedId()==2;settings.referenceMode=mode.getSelectedId()==3;
        settings.reference=referenceMap;settings.lockKicks=kick.getToggleState();settings.allowBassLock=sourceMayHaveKick;settings.preset=groove::Preset(std::max(0,preset.getSelectedId()-1));
        bool genre=settings.preset==groove::Preset::House2026||settings.preset==groove::Preset::TechHouseGroove;
        if(settings.referenceMode||genre)settings.divisions=4;
        settings.applyTo=groove::Instrument(std::max(0,applyTo.getSelectedId()-1));
        wave.filter=settings.applyTo;wave.freeMode=settings.freeMode;
        swing.setEnabled(!settings.freeMode&&!settings.referenceMode);
        for(auto* c:{&intensity,&human})c->setEnabled(!settings.freeMode);
        preset.setEnabled(!settings.freeMode&&!settings.referenceMode);
        grid.setEnabled(!settings.freeMode&&!settings.referenceMode&&!genre);
        refBpm.setEnabled(!referenceAudio.empty());
        kick.setEnabled(!settings.freeMode);
    }
    void refresh(bool audioToo=true){
        updateSettings();repaint(mapArea);if(source.empty()){wave.repaint();return;}
        dest=groove::targets(hits,int(source.front().size()),sr,settings);
        wave.repaint();
        if(audioToo){rendered=groove::render(source,hits,sr,settings);proc.setAudio(sourcePreview?source:rendered,sr);}
        if(wave.selected>=0&&wave.selected<int(hits.size())){
            const auto& hit=hits[size_t(wave.selected)];
            markerInfo.setColour(juce::Label::textColourId,instrumentColour(hit.instrument));
            markerInfo.setText(juce::String(groove::instrumentName(hit.instrument))+(hit.instrumentManual?" (manual)":" (estimate)")+(hit.locked?" | locked":""),juce::dontSendNotification);
        }else{markerInfo.setColour(juce::Label::textColourId,muted);markerInfo.setText("Click a marker to inspect",juce::dontSendNotification);}
        info.setText(juce::String(int(hits.size()))+" transients  |  "+juce::String(source.front().size()/sr,2)+" s  |  "+juce::String(int(sr))+" Hz  |  "+bpmStatus,juce::dontSendNotification);
    }
    void analyse(){
        if(source.empty())return;
        auto old=std::move(hits);
        hits=groove::detect(source,sr,groove::Profile(std::max(0,profile.getSelectedId()-1)),sense.getValue());
        groove::classifyInstruments(source,sr,hits,sourceMayHaveKick);
        for(auto& h:hits){
            auto best=std::min_element(old.begin(),old.end(),[&](const auto& a,const auto& b){return std::abs(a.sample-h.sample)<std::abs(b.sample-h.sample);});
            if(best!=old.end()&&std::abs(best->sample-h.sample)<sr*.008){
                h.locked=best->locked;h.manualMs=best->manualMs;
                if(best->instrumentManual){h.instrument=best->instrument;h.instrumentConfidence=1;h.instrumentManual=true;}
            }
        }
        wave.selected=-1;refresh();
    }
    void loadFile(const juce::File& f){
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(f));
        if(!reader||reader->lengthInSamples<=0||reader->sampleRate<=0){info.setText("Cannot open this audio file",juce::dontSendNotification);return;}
        if(reader->lengthInSamples>reader->sampleRate*30){info.setText("Prototype accepts loops up to 30 seconds",juce::dontSendNotification);return;}
        int n=int(reader->lengthInSamples),ch=std::min(2,int(reader->numChannels));
        juce::AudioBuffer<float> buffer(ch,n);if(!reader->read(&buffer,0,n,0,true,true)){info.setText("Audio read failed",juce::dontSendNotification);return;}
        proc.stop();hits.clear();source.assign(size_t(ch),std::vector<float>(size_t(n)));
        for(int c=0;c<ch;++c)std::copy(buffer.getReadPointer(c),buffer.getReadPointer(c)+n,source[size_t(c)].begin());
        sr=reader->sampleRate;stem=f.getFileNameWithoutExtension();wave.sr=sr;
        auto lowerName=stem.toLowerCase();
        sourceMayHaveKick=!(lowerName.contains("no_kick")||lowerName.contains("no-kick")||lowerName.contains("no kick")||lowerName.contains("nokick"));
        if(auto suggestion=groove::tempoHintFromFilename(stem.toStdString(),double(n)/sr)){
            bpm.setValue(*suggestion,juce::dontSendNotification);
            bpmStatus="BPM hinted by filename";
        }else bpmStatus="Check source BPM";
        fileName.setText(f.getFileName(),juce::dontSendNotification);analyse();
    }
    void analyseReference(){
        if(referenceAudio.empty())return;
        referenceMap=groove::extractGroove(referenceAudio,referenceSr,refBpm.getValue());
        int supported=0;for(double confidence:referenceMap.confidence)if(confidence>=.35)++supported;
        juce::String message=referenceName;
        if(referenceMap.valid)message+="  |  "+juce::String(supported)+"/16 slots detected";
        else message+="  |  check BPM and loop start";
        refInfo.setText(message,juce::dontSendNotification);
        refresh();
    }
    void loadReference(const juce::File& f){
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(f));
        if(!reader||reader->lengthInSamples<=0||reader->sampleRate<=0||reader->lengthInSamples>reader->sampleRate*30){
            refInfo.setText("Reference must be a readable loop up to 30 s",juce::dontSendNotification);return;
        }
        int n=int(reader->lengthInSamples),ch=std::min(2,int(reader->numChannels));
        juce::AudioBuffer<float> buffer(ch,n);if(!reader->read(&buffer,0,n,0,true,true))return;
        referenceAudio.assign(size_t(ch),std::vector<float>(size_t(n)));
        for(int c=0;c<ch;++c)std::copy(buffer.getReadPointer(c),buffer.getReadPointer(c)+n,referenceAudio[size_t(c)].begin());
        referenceSr=reader->sampleRate;referenceName=f.getFileNameWithoutExtension();
        // Allow a filename's explicit BPM tag even for MP3 padding: the user
        // sees and can correct the inferred reference BPM.
        if(auto suggestion=groove::tempoHintFromFilename(referenceName.toStdString(),double(n)/referenceSr)){
            refBpm.setValue(*suggestion,juce::dontSendNotification);
        }else refBpm.setValue(bpm.getValue(),juce::dontSendNotification);
        mode.setSelectedId(3,juce::dontSendNotification);
        intensity.setValue(65,juce::dontSendNotification);
        analyseReference();
    }
    bool writeWave(const juce::File& f){
        if(rendered.empty())return false;
        if(f.existsAsFile()&&!f.deleteFile())return false;
        auto stream=std::unique_ptr<juce::FileOutputStream>(f.createOutputStream());
        if(!stream||!stream->openedOk())return false;
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatWriter> writer(wav.createWriterFor(stream.get(),sr,unsigned(rendered.size()),24,{},0));
        if(!writer)return false;
        stream.release();
        juce::AudioBuffer<float> buffer(int(rendered.size()),int(rendered.front().size()));
        for(int c=0;c<buffer.getNumChannels();++c)buffer.copyFrom(c,0,rendered[size_t(c)].data(),buffer.getNumSamples());
        return writer->writeFromAudioSampleBuffer(buffer,0,buffer.getNumSamples());
    }
    juce::File tempWave(){
        if(rendered.empty())return {};
        // Preserve the temporary file for an external DAW's asynchronous import.
        auto dir=juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("OFFGRID-TheGroove");
        dir.createDirectory();
        auto f=dir.getNonexistentChildFile(stem+"_Groove",".wav");
        if(writeWave(f))return f;info.setText("Export failed",juce::dontSendNotification);return {};
    }
public:
    explicit Editor(Processor& p):AudioProcessorEditor(p),proc(p){
        formats.registerBasicFormats();
        style.setColour(juce::Slider::rotarySliderFillColourId,lime);
        style.setColour(juce::Slider::rotarySliderOutlineColourId,juce::Colour(0xff3d4644));
        style.setColour(juce::Slider::thumbColourId,lime);
        style.setColour(juce::Slider::textBoxTextColourId,ink);
        style.setColour(juce::Slider::textBoxOutlineColourId,panel);
        style.setColour(juce::ComboBox::backgroundColourId,panel);
        style.setColour(juce::ComboBox::outlineColourId,juce::Colour(0xff363d3c));
        style.setColour(juce::ComboBox::textColourId,ink);
        style.setColour(juce::TextButton::buttonColourId,panel);
        style.setColour(juce::TextButton::textColourOffId,ink);
        style.setColour(juce::ToggleButton::textColourId,ink);
        style.setColour(juce::ToggleButton::tickColourId,lime);
        setLookAndFeel(&style);
        for(auto* button:{&load,&play,&stop,&reset,&save,&original,&loadRef,static_cast<juce::TextButton*>(&drag)})addAndMakeVisible(*button);
        for(auto* label:{&fileName,&info,&refInfo,&markerInfo}){addAndMakeVisible(*label);label->setColour(juce::Label::textColourId,muted);}
        fileName.setText("No sample loaded",juce::dontSendNotification);
        refInfo.setText("Optional: load a loop to extract its groove",juce::dontSendNotification);
        addAndMakeVisible(wave);wave.audio=&source;wave.hits=&hits;wave.targets=&dest;
        wave.move=[this](int i,double ms){hits[size_t(i)].manualMs=juce::jlimit(-500.,500.,ms);refresh(false);};
        wave.changed=[this]{refresh();};
        wave.onSelection=[this]{refresh(false);};
        wave.changeInstrument=[this](int i,groove::Instrument inst){
            auto& h=hits[size_t(i)];h.instrument=inst;h.instrumentConfidence=1;h.instrumentManual=true;refresh();
        };
        wave.lockHit=[this](int i){hits[size_t(i)].locked=!hits[size_t(i)].locked;refresh();};
        wave.remove=[this](int i){hits.erase(hits.begin()+i);refresh();};
        wave.add=[this](int pos){
            if(std::any_of(hits.begin(),hits.end(),[&](auto& h){return std::abs(h.sample-pos)<sr*.004;}))return;
            std::vector<groove::Hit> one{{pos,1,0,false,0}};
            groove::classifyInstruments(source,sr,one,sourceMayHaveKick);hits.push_back(one.front());
            std::sort(hits.begin(),hits.end(),[](auto& a,auto& b){return a.sample<b.sample;});refresh();
        };
        combo(mode,{"House","Free","Groove Extract"},1,"MODE");combo(profile,{"Auto","Hi-hats","Shakers","Percussion"},1,"DETECTION");
        combo(preset,{"Straight swing","Underground","Latin Pocket","UK Shuffle","Funky Pocket","Loose Groove","Tight Club","House 2026","Tech House Groove"},2,"GROOVE");
        combo(grid,{"1/16","1/8"},1,"GRID");
        combo(applyTo,{"All instruments","Other percussion","Kick","Hi-hat","Shaker","Conga","Bongo","Timbale","Hand drum","Top percussion"},1,"APPLY TO");
        applyTo.onChange=[this]{refresh();};
        setupSlider(bpm,60,200,.1,128,"SOURCE BPM");setupSlider(swing,50,75,.1,58,"SWING","%");
        setupSlider(intensity,0,100,1,85,"INTENSITY","%");setupSlider(human,0,100,1,0,"HUMANIZE","%");setupSlider(sense,0,100,1,55,"DETECT","%");
        addAndMakeVisible(refBpm);refBpm.setRange(60,200,.1);refBpm.setValue(128,juce::dontSendNotification);
        refBpm.setSliderStyle(juce::Slider::IncDecButtons);refBpm.setTextBoxStyle(juce::Slider::TextBoxLeft,false,75,24);
        refBpm.setTextValueSuffix(" BPM");refBpm.onValueChange=[this]{analyseReference();};
        addAndMakeVisible(kick);kick.setToggleState(true,juce::dontSendNotification);
        addAndMakeVisible(loopPreview);loopPreview.setToggleState(true,juce::dontSendNotification);
        loopPreview.onClick=[this]{proc.setLoopPlayback(loopPreview.getToggleState());};
        mode.onChange=[this]{refresh();};grid.onChange=[this]{refresh();};preset.onChange=[this]{
            const std::array<double,9> amounts={50,58,56,66.7,60,55,53,50,50};
            swing.setValue(amounts[size_t(std::max(0,preset.getSelectedId()-1))],juce::dontSendNotification);refresh();
        };
        profile.onChange=[this]{analyse();};
        bpm.onValueChange=[this]{bpmStatus="Manual BPM";refresh();};
        for(auto* slider:{&swing,&intensity,&human})slider->onValueChange=[this]{refresh();};
        sense.onDragEnd=[this]{analyse();};sense.onValueChange=[this]{if(!sense.isMouseButtonDown())analyse();};
        kick.onClick=[this]{refresh();};play.onClick=[this]{proc.play();};stop.onClick=[this]{proc.stop();};
        reset.onClick=[this]{for(auto& h:hits){h.manualMs=0;h.locked=false;}swing.setValue(50,juce::dontSendNotification);intensity.setValue(0,juce::dontSendNotification);human.setValue(0,juce::dontSendNotification);refresh();};
        original.setClickingTogglesState(true);original.onClick=[this]{sourcePreview=original.getToggleState();refresh();};
        load.onClick=[this]{
            chooser=std::make_unique<juce::FileChooser>("Choose a loop",juce::File{},"*.wav;*.aif;*.aiff;*.flac;*.mp3");
            auto safe=juce::Component::SafePointer<Editor>(this);
            chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles,[safe](const juce::FileChooser& f){if(safe&&f.getResult().existsAsFile())safe->loadFile(f.getResult());});
        };
        loadRef.onClick=[this]{
            chooser=std::make_unique<juce::FileChooser>("Choose reference loop",juce::File{},"*.wav;*.aif;*.aiff;*.flac;*.mp3");
            auto safe=juce::Component::SafePointer<Editor>(this);
            chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles,[safe](const juce::FileChooser& f){if(safe&&f.getResult().existsAsFile())safe->loadReference(f.getResult());});
        };
        save.onClick=[this]{
            if(rendered.empty())return;
            chooser=std::make_unique<juce::FileChooser>("Export processed loop",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile(stem+"_Groove.wav"),"*.wav");
            auto safe=juce::Component::SafePointer<Editor>(this);
            chooser->launchAsync(juce::FileBrowserComponent::saveMode|juce::FileBrowserComponent::canSelectFiles|juce::FileBrowserComponent::warnAboutOverwriting,[safe](const juce::FileChooser& f){if(safe&&f.getResult()!=juce::File{}){bool ok=safe->writeWave(f.getResult().withFileExtension(".wav"));safe->info.setText(ok?"WAV exported":"Export failed",juce::dontSendNotification);}});
        };
        drag.produce=[this]{return tempWave();};
        info.setText("Load a loop to begin",juce::dontSendNotification);
        setSize(1000,690);setResizable(true,true);setResizeLimits(820,640,1500,960);updateSettings();
    }
    ~Editor()override{proc.stop();setLookAndFeel(nullptr);}
    bool isInterestedInFileDrag(const juce::StringArray& files) override{return !files.isEmpty();}
    void filesDropped(const juce::StringArray& files,int x,int y)override{
        if(files.isEmpty())return;
        if(loadRef.getBounds().contains(x,y)||refInfo.getBounds().contains(x,y)||refBpm.getBounds().contains(x,y))
            loadReference(juce::File(files[0]));
        else loadFile(juce::File(files[0]));
    }
    void paint(juce::Graphics& g)override{
        g.fillAll(bg);g.setColour(lime);g.setFont(juce::FontOptions(30.f,juce::Font::bold));g.drawText("THE GROOVE",20,10,getWidth()-40,40,juce::Justification::centredLeft);
        g.setFont(12);g.setColour(muted);g.drawText("OFFGRID AUDIO  ·  0.4",20,47,250,20,juce::Justification::centredLeft);
        if(!mapArea.isEmpty()){
            g.setColour(panel);g.fillRoundedRectangle(mapArea.toFloat(),5);
            auto view=mapArea.reduced(10,4);
            auto map=settings.referenceMode?referenceMap:groove::genreGroove(settings.preset);
            bool standard=!settings.freeMode&&!settings.referenceMode&&!map.valid;
            if(standard){
                map.valid=true;
                for(size_t i=0;i<16;++i){
                    bool eighth=settings.divisions==2;
                    map.offsets[i]=eighth?(i%4==2?2*(2*settings.swing/100.-1):0):(i%2?2*settings.swing/100.-1:0);
                    map.confidence[i]=(!eighth||i%2==0)?1:0;
                }
            }
            if(map.valid&&!settings.referenceMode&&!standard){
                for(size_t i=1;i<16;i+=2)map.offsets[i]=juce::jlimit(-.38,.38,map.offsets[i]+2*settings.swing/100.-1.);
            }
            if(map.valid&&!settings.freeMode){
                float half=view.getCentreY(),cell=float(view.getWidth())/16;
                g.setColour(juce::Colour(0xff48514e));g.drawHorizontalLine(int(half),float(view.getX()),float(view.getRight()));
                for(int i=0;i<16;++i){
                    float x=view.getX()+cell*(i+.5f);
                    if(i%4==0){g.setColour(muted.withAlpha(.22f));g.drawVerticalLine(int(view.getX()+cell*i),float(view.getY()),float(view.getBottom()));}
                    if(map.confidence[size_t(i)]<.35)continue;
                    float dy=float(juce::jlimit(-.5,.5,map.offsets[size_t(i)])*view.getHeight()*.9);
                    g.setColour(lime.withAlpha(float(.5+.5*map.confidence[size_t(i)])));
                    g.drawLine(x,half,x,half-dy,2);g.fillEllipse(x-2,half-dy-2,4,4);
                }
            }else{
                g.setColour(muted);g.drawFittedText(settings.freeMode?"FREE — drag the waveform markers":"Load a reference with a clear rhythm",view,juce::Justification::centred,1);
            }
        }
        g.drawText("Shift-click: add  •  Right-click: instrument / lock / remove  •  Double-click: lock  •  Free: drag markers",20,getHeight()-27,getWidth()-40,18,juce::Justification::centredLeft);
    }
    void resized()override{
        auto r=getLocalBounds().reduced(20);r.removeFromTop(48);
        auto toolbar=r.removeFromTop(32);
        load.setBounds(toolbar.removeFromLeft(112));toolbar.removeFromLeft(7);
        fileName.setBounds(toolbar.removeFromLeft(std::max(100,toolbar.getWidth()-305)));
        play.setBounds(toolbar.removeFromLeft(85).reduced(2,0));stop.setBounds(toolbar.removeFromLeft(62).reduced(2,0));original.setBounds(toolbar.removeFromLeft(92).reduced(2,0));reset.setBounds(toolbar.removeFromLeft(66).reduced(2,0));
        r.removeFromTop(10);wave.setBounds(r.removeFromTop(std::max(110,getHeight()-504)));
        r.removeFromTop(2);auto statusRow=r.removeFromTop(22);
        markerInfo.setBounds(statusRow.removeFromRight(std::min(250,statusRow.getWidth()/3)));
        info.setBounds(statusRow);
        r.removeFromTop(6);auto refRow=r.removeFromTop(34);
        loadRef.setBounds(refRow.removeFromLeft(145));refRow.removeFromLeft(6);
        refBpm.setBounds(refRow.removeFromRight(135));refRow.removeFromRight(6);refInfo.setBounds(refRow);
        r.removeFromTop(6);mapArea=r.removeFromTop(46);
        r.removeFromTop(20);auto combos=r.removeFromTop(33);
        const int w=combos.getWidth()/5;
        for(auto* c:{&mode,&profile,&preset,&grid,&applyTo})c->setBounds(combos.removeFromLeft(w).reduced(4,0));
        r.removeFromTop(25);auto knobs=r.removeFromTop(107);const int kw=knobs.getWidth()/5;
        for(auto* s:{&bpm,&swing,&intensity,&human,&sense})s->setBounds(knobs.removeFromLeft(kw).reduced(4,0));
        r.removeFromTop(7);auto bottom=r.removeFromTop(32);kick.setBounds(bottom.removeFromLeft(135));loopPreview.setBounds(bottom.removeFromLeft(145));drag.setBounds(bottom.removeFromRight(135));bottom.removeFromRight(8);save.setBounds(bottom.removeFromRight(120));
    }
};
juce::AudioProcessorEditor* Processor::createEditor(){return new Editor(*this);}
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new Processor();}
