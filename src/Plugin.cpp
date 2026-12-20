#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_gui_extra/juce_gui_extra.h>
#include "GrooveEngine.h"
#include "DrumEngine.h"
#include "OffgridEngine.h"
#include "CreativeEngine.h"
#include <atomic>
#include <thread>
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
    // Instrument hosts can send MIDI; this sample editor intentionally ignores it.
    bool acceptsMidi()const override{return true;}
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
using I=groove::Instrument;
static constexpr std::array<I,18> laneTypes={I::Kick,I::Clap,I::Snare,I::OpenHat,I::ClosedHat,I::HiHat,I::Shaker,I::Conga,I::Bongo,I::Timbale,I::Tom,I::Crash,I::Rimshot,I::Clave,I::Cowbell,I::HandDrum,I::TopPerc,I::Unknown};
static I laneOf(I i){return i;}
static juce::String laneName(I i){return i==I::HandDrum?"Conga / Bongo":groove::instrumentName(i);}
juce::Colour instrumentColour(I inst){
    switch(inst){
        case I::Kick:return juce::Colour(0xfffa8c73);
        case I::HiHat:return juce::Colour(0xfff5a1d2);
        case I::Shaker:return juce::Colour(0xff75c4fa);
        case I::Clap:return juce::Colour(0xffb8a2f5);
        case I::Snare:return juce::Colour(0xffed9b55);
        case I::OpenHat:return juce::Colour(0xffff81b5);
        case I::ClosedHat:return juce::Colour(0xffc19bdf);
        case I::Conga:return juce::Colour(0xffbe926e);
        case I::Bongo:return juce::Colour(0xffd5a77e);
        case I::HandDrum:return juce::Colour(0xffb49c81);
        case I::Tom:return juce::Colour(0xff9d9cf0);
        case I::Crash:return juce::Colour(0xfff0d7a2);
        case I::Rimshot:return juce::Colour(0xffedb296);
        case I::Clave:return juce::Colour(0xffe6d677);
        case I::Cowbell:return juce::Colour(0xff92d4c8);
        case I::Timbale:return juce::Colour(0xfff2ca78);
        case I::TopPerc:return juce::Colour(0xff81d7b6);
        default:return juce::Colour(0xff9ba8a4);
    }
}
class Wave final:public juce::Component {
public:
    const groove::Audio* audio=nullptr;
    const groove::Audio* processed=nullptr;
    const std::vector<groove::Hit>* hits=nullptr;
    const std::vector<int>* targets=nullptr;
    const groove::DrumAnalysis* drums=nullptr;
    const groove::Settings* settings=nullptr;
    double sr=48000;
    double zoom=1,pan=0;
    bool freeMode=false,isolated=false;
    const groove::NeuralSeparation* separation=nullptr;
    I filter=I::All;
    int selected=-1;
    std::function<void(int,double)> move;
    std::function<void(int)> lockHit,remove;
    std::function<void(int,I)> changeInstrument;
    std::function<void(I)> toggleGroup;
    std::function<void(int,I)> add;
    std::function<void()> changed,onSelection;
    int plotX()const{return juce::jlimit(170,245,getWidth()/5);}
    int plotW()const{return std::max(1,getWidth()-plotX()-4);}
    int waveHeight()const{return std::max(42,(getHeight()-24)/7);}
    int laneTop()const{return 22+waveHeight()*2;}
    int laneHeight()const{return std::max(12,(getHeight()-laneTop()-3)/int(laneTypes.size()));}
    bool hasAudio()const{return audio&&!audio->empty()&&!audio->front().empty();}
    int len()const{return hasAudio()?int(audio->front().size()):1;}
    double span()const{return std::max(1.,len()/zoom);}
    double start()const{return (len()-span())*pan;}
    float xpos(int p)const{return plotX()+float((p-start())*plotW()/span());}
    double sampleAt(float x)const{return start()+(x-plotX())*span()/plotW();}
    bool visible(float x)const{return x>=plotX()&&x<=plotX()+plotW();}
    int endPos(int i)const{return targets&&i<int(targets->size())?(*targets)[size_t(i)]:(*hits)[size_t(i)].sample;}
    bool removed(I inst)const{
        if(!settings)return false;
        if(inst==I::Kick)return settings->removeKick;
        if(inst==I::Clap)return settings->removeClap;
        return settings->removed[size_t(laneOf(inst))]||(groove::instrumentMatches(I::HandDrum,inst)&&settings->removed[size_t(I::HandDrum)])||(groove::instrumentMatches(I::TopPerc,inst)&&settings->removed[size_t(I::TopPerc)]);
    }
    bool dedicatedNear(const groove::Hit& hit)const{
        return drums&&std::any_of(drums->events.begin(),drums->events.end(),[&](const auto&e){return e.instrument==hit.instrument&&std::abs(e.sample-hit.sample)<sr*.025;});
    }
    void paint(juce::Graphics& g)override{
        g.setColour(panel);g.fillRoundedRectangle(getLocalBounds().toFloat(),7);
        if(!hasAudio()){
            g.setColour(muted);g.setFont(19);g.drawFittedText("DROP A PERCUSSION LOOP HERE",getLocalBounds(),juce::Justification::centred,1);
            return;
        }
        const int x=plotX(),w=plotW(),wh=waveHeight(),lt=laneTop(),lh=laneHeight(),n=len();
        const int graphBottom=std::min(getHeight()-2,lt+lh*int(laneTypes.size()));
        g.setColour(juce::Colour(0xff182021));g.fillRect(x,0,w,graphBottom);
        // Same ruler for both forms of the waveform and every lane.
        double bpm=settings?settings->bpm:128,beat=sr*60./std::max(1.,bpm),unit=beat/std::max(1,settings?settings->divisions:4);
        int div=std::max(1,settings?settings->divisions:4);
        int gridCount=int(std::ceil(std::min(double(n),start()+span())/unit))+1;
        for(int i=std::max(0,int(start()/unit)-div);i<gridCount;++i){
            float xx=xpos(int(std::lround(i*unit)));
            if(i%div==0){
                float next=xpos(std::min(n,int(std::lround((i+div)*unit))));
                if((i/div)%2==0){g.setColour(juce::Colour(0xff202a2a));g.fillRect(std::max(float(x),xx),0.f,std::max(0.f,std::min(float(x+w),next)-std::max(float(x),xx)),float(graphBottom));}
                g.setColour(muted);g.setFont(11.f);
                if(visible(xx)&&next-xx>27)g.drawText(juce::String(i/div/4+1)+"."+juce::String(i/div%4+1),int(xx)+4,1,int(next-xx)-4,19,juce::Justification::centredLeft);
            }
            g.setColour(i%div==0?juce::Colour(0xff465551):juce::Colour(0xff303b3a));
            if(visible(xx))g.drawVerticalLine(int(xx),20.f,float(graphBottom));
        }
        g.setFont(13.f);g.setColour(muted);g.drawText("ORIGINAL",12,22,plotX()-16,wh,juce::Justification::centredLeft);
        g.setColour(lime);g.drawText("PROCESSED",12,22+wh,plotX()-16,wh,juce::Justification::centredLeft);
        auto drawWave=[&](const groove::Audio& a,bool after,int top){
            if(a.empty())return;
            int vn=int(a.front().size());float half=top+wh*.5f,amp=wh*.45f;
            std::vector<std::pair<int,I>> marks;
            if(hits)for(size_t i=0;i<hits->size();++i){auto& h=(*hits)[i];if(after&&removed(h.instrument))continue;marks.emplace_back(after?endPos(int(i)):h.sample,h.instrument);}
            if(drums)for(auto& e:drums->events)if(!after||!removed(e.instrument))marks.emplace_back(e.sample,e.instrument);
            std::sort(marks.begin(),marks.end(),[](auto a,auto b){return a.first<b.first;});
            size_t mark=0;I current=I::Unknown;int last=-1000000;
            g.setColour(juce::Colour(0xff46514e));g.drawHorizontalLine(int(half),float(x),float(x+w));
            for(int j=0;j<w;++j){
                int lo=juce::jlimit(0,vn-1,int(start()+j*span()/w)),hi=std::min(vn,std::max(lo+1,int(start()+(j+1)*span()/w)));
                while(mark<marks.size()&&marks[mark].first<=hi){last=marks[mark].first;current=marks[mark++].second;}
                float mn=0,mx=0;for(auto& c:a)for(int k=lo;k<hi;++k){mn=std::min(mn,c[size_t(k)]);mx=std::max(mx,c[size_t(k)]);}
                auto colour=lo-last>sr*.18?muted:instrumentColour(current);
                g.setColour(colour.withAlpha(after?.95f:.82f));
                g.drawVerticalLine(x+j,half-juce::jlimit(-1.f,1.f,mx)*amp,half-juce::jlimit(-1.f,1.f,mn)*amp);
            }
            // One colour per marker, no repeated text clutter.
            for(auto& m:marks){float xx=xpos(m.first);if(!visible(xx))continue;g.setColour(instrumentColour(m.second).withAlpha(.62f));g.drawVerticalLine(int(xx),float(top+4),float(top+wh-4));g.fillEllipse(xx-2.5f,float(top+2),5,5);}
        };
        drawWave(*audio,false,22);
        if(processed&&!processed->empty())drawWave(*processed,true,22+wh);else drawWave(*audio,false,22+wh);
        g.setColour(juce::Colour(0xff52605c));g.drawHorizontalLine(22+wh,float(x),float(x+w));
        g.drawHorizontalLine(lt,0.f,float(getWidth()));
        for(size_t row=0;row<laneTypes.size();++row){
            I inst=laneTypes[row];int y=lt+int(row)*lh,cy=y+lh/2;
            auto col=instrumentColour(inst);bool off=removed(inst);bool supported=!isolated||(separation&&groove::supportsInstrument(*separation,inst));
            g.setColour(off?juce::Colour(0xff30292e):juce::Colour(0xff232c2b));g.fillRoundedRectangle(3.f,float(y+1),float(x-9),float(lh-2),3.f);
            if(off){g.setColour(juce::Colour(0xff30292e).withAlpha(.50f));g.fillRect(x,y,w,lh);}
            g.setColour(col);g.fillEllipse(9.f,float(cy-3.5f),7,7);
            g.setFont(juce::FontOptions(float(std::min(13,lh-2))));
            g.setColour(off||!supported?muted:ink);
            g.drawFittedText(laneName(inst),22,y,x-94,lh,juce::Justification::centredLeft,1);
            auto btn=juce::Rectangle<int>(x-70,y+2,61,std::max(10,lh-4));
            g.setColour(off?juce::Colour(0xff453746):juce::Colour(0xff303a38));g.fillRoundedRectangle(btn.toFloat(),3);
            g.setColour(off?col:muted);g.setFont(juce::FontOptions(float(std::min(11,lh-2))));
            g.drawFittedText(!supported?"–":off?"Restore":"Remove",btn,juce::Justification::centred,1);
            g.setColour(juce::Colour(0xff3a4542));g.drawHorizontalLine(y,float(x),float(x+w));
            auto drawHit=[&](int p,int dest,bool sel){
                float a=xpos(p),b=xpos(dest);
                if(!visible(a)&&!visible(b))return;
                a=juce::jlimit(float(x),float(x+w),a);b=juce::jlimit(float(x),float(x+w),b);
                g.setColour(muted.withAlpha(.65f));g.drawVerticalLine(int(a),cy-5.f,cy+5.f);
                g.setColour(col.withAlpha(off?.28f:1.f));
                if(off){g.drawEllipse(a-3,cy-5.f,6,10,1.f);g.drawLine(a-4,cy+5.f,a+4,cy-5.f,1.f);}
                else{g.drawLine(a,float(cy),b,float(cy),1.5f);g.fillRoundedRectangle(b-2.7f,cy-5.f,5.4f,10,2);}
                if(sel){g.setColour(ink);g.drawEllipse(b-6,cy-7.f,12,14,1.2f);}
            };
            if(hits)for(size_t i=0;i<hits->size();++i){
                auto& h=(*hits)[i];
                if(laneOf(h.instrument)==inst&&!dedicatedNear(h))drawHit(h.sample,endPos(int(i)),int(i)==selected);
            }
            if(drums)for(auto& e:drums->events)if(e.instrument==inst)drawHit(e.sample,e.sample,false);
        }
    }
    int nearest(float x,int row=-1)const{
        if(!hits||!hasAudio()||x<plotX())return -1;int best=-1;float distance=13;
        for(size_t i=0;i<hits->size();++i){
            if(row>=0&&row<int(laneTypes.size())&&laneOf((*hits)[i].instrument)!=laneTypes[size_t(row)])continue;
            if(!visible(xpos(endPos(int(i)))))continue;
            float diff=std::abs(x-xpos(endPos(int(i))));
            if(diff<distance){distance=diff;best=int(i);}
        }return best;
    }
    void showMarkerMenu(int i){
        if(!hits||i<0||i>=int(hits->size()))return;
        const auto& h=(*hits)[size_t(i)];
        juce::PopupMenu menu;menu.addSectionHeader("Transient instrument");
        if(!isolated)for(int j=int(I::Unknown);j<int(I::Count);++j){auto inst=I(j);menu.addItem(100+j,groove::instrumentName(inst),true,h.instrument==inst);}
        menu.addSeparator();menu.addItem(1,h.locked?"Unlock transient":"Lock transient");menu.addItem(2,"Delete marker (not audio)");
        auto safe=juce::Component::SafePointer<Wave>(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),[safe,i](int result){
            if(!safe||!safe->hits||i<0||i>=int(safe->hits->size())||result==0)return;
            if(result==1&&safe->lockHit)safe->lockHit(i);
            else if(result==2&&safe->remove){safe->selected=-1;safe->remove(i);}
            else if(result>=100&&safe->changeInstrument)safe->changeInstrument(i,I(result-100));
            if(safe->onSelection)safe->onSelection();
        });
    }
    void mouseDown(const juce::MouseEvent& e)override{
        if(!hasAudio())return;
        int row=e.y>=laneTop()?(e.y-laneTop())/laneHeight():-1;
        if(e.x<plotX()){
            if(row>=0&&row<int(laneTypes.size())&&e.x>=plotX()-76&&toggleGroup)toggleGroup(laneTypes[size_t(row)]);
            return;
        }
        selected=nearest(e.position.x,row);
        if(e.mods.isShiftDown()&&add){add(juce::jlimit(0,len()-1,int(sampleAt(e.position.x))),row>=0&&row<int(laneTypes.size())?laneTypes[size_t(row)]:filter);return;}
        if(onSelection)onSelection();
        if(e.mods.isPopupMenu()&&selected>=0){showMarkerMenu(selected);return;}
        repaint();
    }
    void mouseDrag(const juce::MouseEvent& e)override{
        if(!freeMode||selected<0||!hits||selected>=int(hits->size())||!hasAudio()||!move||e.mods.isPopupMenu())return;
        if(!groove::instrumentMatches(filter,(*hits)[size_t(selected)].instrument))return;
        double desired=sampleAt(e.position.x);
        move(selected,1000*(desired-(*hits)[size_t(selected)].sample)/sr);repaint();
    }
    void mouseUp(const juce::MouseEvent& e)override{if(changed&&!e.mods.isPopupMenu()&&e.getDistanceFromDragStart()>2&&freeMode)changed();}
    void mouseDoubleClick(const juce::MouseEvent& e)override{int row=e.y>=laneTop()?(e.y-laneTop())/laneHeight():-1;int i=nearest(e.position.x,row);if(i>=0&&lockHit)lockHit(i);}
};
class PatternView09 final:public juce::Component {
public:
    groove::RhythmPattern* pattern=nullptr;
    std::function<void()> before,changed;
    int selected=-1;double zoom=1,pan=0;
    double visibleBeats()const{return pattern?pattern->beats/std::max(1.,zoom):4.;}
    double firstBeat()const{return pattern?std::max(0.,pattern->beats-visibleBeats())*pan:0.;}
    double x(double b)const{return 15+(b-firstBeat())/std::max(.01,visibleBeats())*std::max(1,getWidth()-30);}
    double beatAt(float x0)const{return std::clamp(firstBeat()+(x0-15)/std::max(1,getWidth()-30)*visibleBeats(),0.,std::max(0.,pattern->beats-.001));}
    int nearest(float px)const{if(!pattern)return -1;int best=-1;double distance=14;for(size_t i=0;i<pattern->hits.size();++i){double d=std::abs(px-x(pattern->hits[i].beat));if(d<distance){distance=d;best=int(i);}}return best;}
    void paint(juce::Graphics& g)override{
        g.fillAll(panel);g.setColour(muted);g.setFont(13.f);
        g.drawText("RE-GROOVE  |  shift-click add  /  right-click remove  /  double-click lock  /  alt-drag velocity",14,8,getWidth()-28,22,juce::Justification::centredLeft);
        if(!pattern){g.drawText("Select a mode and build a pattern",getLocalBounds(),juce::Justification::centred);return;}
        int top=53,bottom=getHeight()-42;
        for(int j=0;j<=int(pattern->beats*4);++j){float px=float(x(j/4.));if(px<15||px>getWidth()-15)continue;g.setColour(j%16==0?muted.withAlpha(.7f):j%4==0?muted.withAlpha(.4f):muted.withAlpha(.16f));g.drawVerticalLine(int(px),38,bottom);if(j%4==0){g.setColour(muted);g.drawText(juce::String(j/16+1)+"."+juce::String(j%16/4+1),int(px)+4,31,40,17,juce::Justification::centredLeft);}}
        for(size_t i=0;i<pattern->hits.size();++i){auto& h=pattern->hits[i];float px=float(x(h.beat));if(px<15||px>getWidth()-15)continue;float y=bottom-(bottom-top)*h.gain;g.setColour(h.locked?juce::Colour(0xffffb574):int(i)==selected?juce::Colours::white:lime);g.drawLine(px,float(bottom),px,y,2);g.fillEllipse(px-5,y-5,10,10);g.setColour(muted);if(h.locked)g.drawText("L",int(px)-8,int(y)-23,16,16,juce::Justification::centred);}
        g.setColour(muted);g.drawText(juce::String(int(pattern->hits.size()))+" events | "+juce::String(pattern->beats,1)+" beats",14,bottom+13,getWidth()-28,22,juce::Justification::centredLeft);
    }
    void mouseDown(const juce::MouseEvent& e)override{if(!pattern)return;selected=nearest(e.position.x);if(e.mods.isShiftDown()){if(before)before();pattern->hits.push_back({beatAt(e.position.x),.75f,false,-1});selected=-1;if(changed)changed();}else if(e.mods.isPopupMenu()&&selected>=0&&!pattern->hits[size_t(selected)].locked){if(before)before();pattern->hits.erase(pattern->hits.begin()+selected);selected=-1;if(changed)changed();}else if(selected>=0&&before)before();repaint();}
    void mouseDrag(const juce::MouseEvent& e)override{if(!pattern||selected<0||selected>=int(pattern->hits.size()))return;auto& h=pattern->hits[size_t(selected)];if(h.locked)return;if(e.mods.isAltDown())h.gain=std::clamp(float(getHeight()-42-e.position.y)/std::max(1,getHeight()-95),.05f,1.f);else h.beat=beatAt(e.position.x);repaint();}
    void mouseUp(const juce::MouseEvent&)override{if(pattern&&selected>=0){std::stable_sort(pattern->hits.begin(),pattern->hits.end(),[](auto&a,auto&b){return a.beat<b.beat;});selected=-1;if(changed)changed();}}
    void mouseDoubleClick(const juce::MouseEvent& e)override{if(!pattern)return;int n=nearest(e.position.x);if(n>=0){if(before)before();pattern->hits[size_t(n)].locked=!pattern->hits[size_t(n)].locked;if(changed)changed();repaint();}}
};
class DragButton final:public juce::TextButton {
public:
    std::function<juce::File()> produce;
    bool triggered=false;
    DragButton():TextButton("DRAG TO DAW"){}
    void mouseDown(const juce::MouseEvent& e)override{triggered=false;TextButton::mouseDown(e);}
    void mouseDrag(const juce::MouseEvent& e)override{
        if(!triggered&&e.getDistanceFromDragStart()>5&&produce){
            triggered=true;auto file=produce();
            if(file.existsAsFile())juce::DragAndDropContainer::performExternalDragDropOfFiles(juce::StringArray{file.getFullPathName()},false,this);
        }
    }
};
class Editor final:public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget, private juce::Timer {
    Processor& proc;
    juce::AudioFormatManager formats;
    juce::LookAndFeel_V4 style;
    juce::TextButton load{"LOAD LOOP"},play{"PREVIEW"},stop{"STOP"},reset{"RESET"},save{"EXPORT WAV"},original{"ORIGINAL"},loadRef{"LOAD REFERENCE"},clear{"CLEAR LOOP"},restoreAll{"RESTORE ALL"};
    DragButton drag;
    juce::ComboBox mode,profile,preset,grid,applyTo;
    juce::Slider bpm,swing,intensity,human,sense,refBpm,zoomControl,panControl;
    juce::TextButton fit{"FIT"};
    juce::TextButton grooveTab{"GROOVE"},reTab{"RE-GROOVE"},buildPattern{"BUILD PATTERN"},loadShots{"ADD ONE-SHOTS"},undoPattern{"UNDO"},redoPattern{"REDO"},extractBtn{"SOLO / EXTRACT"},muteBtn{"MUTE"};
    juce::ComboBox patternMode,patternClass,patternBars;
    juce::Slider density,complexity,grooveAmount,removeAmount,mixerGain,glue;
    juce::ToggleButton protect{"PROTECT OTHERS"},delta{"DELTA LISTEN"};
    juce::Label creativeInfo,glueInfo,glueLabel,levelLabel,removeLabel; PatternView09 patternView;
    groove::RhythmPattern rhythm,manualBase;std::vector<groove::RhythmPattern> undoHistory,redoHistory;
    std::vector<groove::Audio> shots,extraShots;bool creativeTab=false,patternActive=false,manualPattern=false;
    I manualInstrument=I::All;uint32_t patternSeed=42;float grDb=0,peakDb=0;
    juce::ToggleButton smart{"ISOLATED EDIT (BETA)"};
    juce::ToggleButton kick{"LOCK KICK"},removeKick{"REMOVE KICK"},removeClap{"REMOVE CLAP"},loopPreview{"LOOP PREVIEW"};
    juce::Label fileName,info,refInfo,markerInfo,outputInfo;
    Wave wave;
    juce::Rectangle<int> mapArea,outputArea;
    std::unique_ptr<juce::FileChooser> chooser;
    groove::Audio source,rendered,referenceAudio;
    groove::DrumAnalysis drumAnalysis;
    groove::NeuralSeparation neural;
    struct AnalysisJob {
        std::atomic<int> stage{0},progress{0};
        std::atomic<bool> done{false},cancel{false},failed{false};
        std::vector<groove::Hit> hits;
        groove::DrumAnalysis drums;
        groove::NeuralSeparation separated;
    };
    std::shared_ptr<AnalysisJob> job;
    std::thread worker;
    bool busy()const{return bool(job);}
    void timerCallback()override{
        if(!job)return;
        if(!job->done.load()){
            int stage=job->stage.load();
            juce::String status=stage==0?"Detecting transients...":stage==1?"Recognising instruments...":stage==2?"Checking kick / clap recurrence...":"Building experimental separation...";
            if(stage==3)status+=" "+juce::String(job->progress.load())+"%";
            info.setText(status,juce::dontSendNotification);
            return;
        }
        stopTimer();if(worker.joinable())worker.join();
        bool failed=job->failed.load();
        if(!failed){
            auto old=std::move(hits);bool wasIsolated=isolationActive;
            hits=std::move(job->hits);drumAnalysis=std::move(job->drums);neural=std::move(job->separated);
            alternateHits=groove::isolatedHits(neural);
            if(!alternateHits.empty()){
                for(auto h:hits){
                    if(std::none_of(alternateHits.begin(),alternateHits.end(),[&](const auto& v){return std::abs(v.sample-h.sample)<sr*.022;})){
                        h.instrument=I::Unknown;h.instrumentConfidence=0;alternateHits.push_back(h);
                    }
                }
                std::stable_sort(alternateHits.begin(),alternateHits.end(),[](auto& a,auto& b){return a.sample<b.sample;});
            }
            auto& target=wasIsolated&&neural.valid?alternateHits:hits;
            for(auto& h:target){
                auto match=std::find_if(old.begin(),old.end(),[&](const auto& v){return v.instrument==h.instrument&&std::abs(v.sample-h.sample)<sr*.008;});
                if(match!=old.end()){h.manualMs=match->manualMs;h.locked=match->locked;}
            }
            isolationActive=false;wave.selected=-1;
            smart.setToggleState(neural.valid&&!alternateHits.empty(),juce::dontSendNotification);
        }
        job.reset();
        for(auto* c:{static_cast<juce::Component*>(&mode),static_cast<juce::Component*>(&profile),static_cast<juce::Component*>(&applyTo),static_cast<juce::Component*>(&bpm),static_cast<juce::Component*>(&sense),static_cast<juce::Component*>(&reset),static_cast<juce::Component*>(&restoreAll),static_cast<juce::Component*>(&loadRef)})c->setEnabled(true);
        updateSettings();refresh();
        if(failed)info.setText("Analysis incomplete — reload or try a shorter loop",juce::dontSendNotification);
    }
    void startAnalysis(){
        if(source.empty()||busy())return;
        job=std::make_shared<AnalysisJob>();auto work=job;
        auto audio=source;double rate=sr,tempo=bpm.getValue(),sensitivity=sense.getValue();
        bool allow=sourceMayHaveKick;auto detection=groove::Profile(std::max(0,profile.getSelectedId()-1));
        worker=std::thread([work,audio=std::move(audio),rate,tempo,sensitivity,allow,detection]() mutable {
            try{
                work->hits=groove::detect(audio,rate,detection,sensitivity);
                work->stage=1;
                if(!work->cancel)groove::classifyInstruments(audio,rate,work->hits,allow);
                work->stage=2;
                if(!work->cancel){work->drums=groove::analyseGridDrums(audio,rate,tempo,allow);groove::applyGridLabels(work->hits,work->drums,rate);}
                work->stage=3;
                // Keep memory bounded for very high-rate audio; dedicated DSP is still available.
                if(!work->cancel)work->separated=groove::separateExperimental(audio,rate,[&](float f){work->progress=int(f*100);return !work->cancel.load();},allow,sensitivity);
                // The coherent dedicated engine is a fallback when a model
                // did not support a kick/clap stem, not a second subtraction.
                if(work->separated.valid){
                    for(int k:{9,4}){
                        auto& sep=work->separated;
                        auto inst=groove::modelClasses[k];
                        int count=k==9?work->drums.removableKicks:work->drums.removableClaps;
                        if(sep.supported[k]||count<2)continue;
                        sep.stems[k]=k==9?work->drums.kick:work->drums.clap;
                        for(auto& e:work->drums.events)if(e.instrument==inst){
                            groove::Hit h;h.sample=e.sample;h.instrument=inst;h.confidence=e.confidence;h.instrumentConfidence=e.confidence;sep.hits[k].push_back(h);
                        }
                        sep.supported[k]=!sep.hits[k].empty();
                    }
                }
            }catch(...){work->failed=true;}
            work->done=true;
        });
        info.setText("Detecting transients...",juce::dontSendNotification);
        updateSettings();startTimer(60);
    }
    groove::GrooveMap referenceMap;
    double referenceSr=48000;
    juce::String referenceName;
    std::vector<groove::Hit> hits,alternateHits;
    bool isolationActive=false;
    std::vector<int> dest;
    groove::Settings settings;
    double sr=48000;
    juce::String stem="Loop";
    bool sourcePreview=false;
    bool sourceMayHaveKick=true;
    juce::String bpmStatus="Set source BPM";
    std::vector<std::unique_ptr<juce::Label>> labels;std::vector<juce::Component*> labelTargets;
    void setupLabel(juce::Component& target,const juce::String& text){
        auto lbl=std::make_unique<juce::Label>();lbl->setText(text,juce::dontSendNotification);lbl->setColour(juce::Label::textColourId,muted);lbl->setFont(12);lbl->setJustificationType(juce::Justification::centred);lbl->attachToComponent(&target,false);addAndMakeVisible(*lbl);labels.push_back(std::move(lbl));labelTargets.push_back(&target);
    }
    void combo(juce::ComboBox& c,const juce::StringArray& options,int initial,const juce::String& name){
        addAndMakeVisible(c);for(int i=0;i<options.size();++i)c.addItem(options[i],i+1);c.setSelectedId(initial,juce::dontSendNotification);setupLabel(c,name);
    }
    void setupSlider(juce::Slider& c,double min,double max,double step,double initial,const juce::String& name,const juce::String& suffix={}){
        addAndMakeVisible(c);c.setRange(min,max,step);c.setValue(initial,juce::dontSendNotification);c.setSliderStyle(juce::Slider::LinearHorizontal);c.setTextBoxStyle(juce::Slider::TextBoxRight,false,58,22);c.setTextValueSuffix(suffix);setupLabel(c,name);
    }
    I timingSelection=I::All;
    groove::StemTiming loadedTiming;
    groove::StemTiming captureTiming()const{
        groove::StemTiming t;
        t.enabled=true;t.swing=swing.getValue();t.strength=intensity.getValue();t.humanize=human.getValue();
        t.divisions=grid.getSelectedId()==1?4:2;t.freeMode=mode.getSelectedId()==2;t.referenceMode=mode.getSelectedId()==3;
        t.preset=groove::Preset(std::max(0,preset.getSelectedId()-1));
        if(t.referenceMode||t.preset==groove::Preset::House2026||t.preset==groove::Preset::TechHouseGroove)t.divisions=4;
        return t;
    }
    bool timingDiffers(const groove::StemTiming& a,const groove::StemTiming& b)const{
        return a.swing!=b.swing||a.strength!=b.strength||a.humanize!=b.humanize||a.divisions!=b.divisions||a.freeMode!=b.freeMode||a.referenceMode!=b.referenceMode||a.preset!=b.preset;
    }
    void rememberTiming(){
        auto t=captureTiming();if(!timingDiffers(t,loadedTiming))return;
        if(timingSelection==I::All)settings.globalTiming=t;
        else for(auto inst:groove::modelClasses)if(groove::instrumentMatches(timingSelection,inst))settings.stemTiming[size_t(inst)]=t;
        loadedTiming=t;
    }
    void displayTiming(I selected){
        auto t=settings.globalTiming;
        for(auto inst:groove::modelClasses)if(groove::instrumentMatches(selected,inst)&&selected!=I::All){
            auto& v=settings.stemTiming[size_t(inst)];if(v.enabled){t=v;break;}
        }
        swing.setValue(t.swing,juce::dontSendNotification);intensity.setValue(t.strength,juce::dontSendNotification);human.setValue(t.humanize,juce::dontSendNotification);
        grid.setSelectedId(t.divisions==4?1:2,juce::dontSendNotification);
        mode.setSelectedId(t.freeMode?2:t.referenceMode?3:1,juce::dontSendNotification);
        preset.setSelectedId(int(t.preset)+1,juce::dontSendNotification);
        loadedTiming=captureTiming();timingSelection=selected;
    }
    void resetTimingState(){
        settings.stemTiming.fill(groove::StemTiming{});
        settings.globalTiming=captureTiming();loadedTiming=settings.globalTiming;
        timingSelection=I(std::max(0,applyTo.getSelectedId()-1));
    }
    void setTab(bool creative){
        creativeTab=creative;grooveTab.setToggleState(!creative,juce::dontSendNotification);reTab.setToggleState(creative,juce::dontSendNotification);
        wave.setVisible(!creative);patternView.setVisible(creative);
        for(auto* c:std::array<juce::Component*,10>{&patternMode,&patternClass,&patternBars,&density,&complexity,&grooveAmount,&buildPattern,&loadShots,&undoPattern,&redoPattern})c->setVisible(creative);
        creativeInfo.setVisible(creative);
        for(auto* x:std::array<juce::Component*,8>{&protect,&delta,&extractBtn,&muteBtn,&mixerGain,&removeAmount,&levelLabel,&removeLabel})x->setVisible(!creative);
        for(auto* c:std::array<juce::Component*,8>{&profile,&mode,&preset,&grid,&swing,&intensity,&human,&sense})c->setVisible(!creative);
        for(size_t i=0;i<labels.size();++i)labels[i]->setVisible(labelTargets[i]->isVisible());resized();refresh();
    }
    void pushPattern(){if(!patternActive)return;undoHistory.push_back(rhythm);if(undoHistory.size()>60)undoHistory.erase(undoHistory.begin());redoHistory.clear();}
    void applyPatternUndo(bool redo){auto& a=redo?redoHistory:undoHistory;auto& b=redo?undoHistory:redoHistory;if(a.empty())return;b.push_back(rhythm);rhythm=a.back();a.pop_back();refresh();}
    I selectedPatternClass()const{return I(std::max(0,patternClass.getSelectedId()-1));}
    groove::Audio processCreative(){
        if(!patternActive||shots.empty())return {};
        auto newAudio=groove::renderPatternBank(shots,sr,bpm.getValue(),rhythm,manualPattern?int(source.front().size()):0);
        if(!manualPattern||newAudio.empty())return newAudio;
        auto local=settings;local.independentTiming=true;local.soloInstrument=I::All;
        // Exact untouched other stems + residual; no global warp.
        local.globalTiming.strength=0;local.globalTiming.freeMode=false;for(auto& t:local.stemTiming){t.strength=0;t.freeMode=false;}
        bool same=rhythm.hits.size()==manualBase.hits.size()&&std::abs(rhythm.beats-manualBase.beats)<1.e-9;
        if(same)for(size_t k=0;k<rhythm.hits.size();++k)if(rhythm.hits[k].beat!=manualBase.hits[k].beat||rhythm.hits[k].gain!=manualBase.hits[k].gain||rhythm.hits[k].voice!=manualBase.hits[k].voice){same=false;break;}
        if(same)return groove::renderIsolated(source,neural,hits,sr,local);
        local.stemGain[size_t(manualInstrument)]=0.f;
        auto originalOthers=groove::renderIsolated(source,neural,hits,sr,local);
        float gain=settings.stemGain[size_t(manualInstrument)];if(settings.removed[size_t(manualInstrument)]||(manualInstrument==I::Kick&&settings.removeKick)||(manualInstrument==I::Clap&&settings.removeClap))gain*=1.f-settings.removeAmount;for(size_t c=0;c<originalOthers.size();++c)for(size_t j=0;j<originalOthers[c].size()&&j<newAudio[std::min(c,newAudio.size()-1)].size();++j)originalOthers[c][j]+=gain*newAudio[std::min(c,newAudio.size()-1)][j];return originalOthers;
    }
    void makePattern(){
        if(busy()||source.empty()){creativeInfo.setText("Load a sample first",juce::dontSendNotification);return;}
        int m=patternMode.getSelectedId();I target=I(std::max(0,applyTo.getSelectedId()-1));I refClass=selectedPatternClass();if(target==I::All&&refClass!=I::All)target=refClass;
        groove::RhythmPattern next;std::vector<groove::Audio> bank;bool manual=m==1;
        if(manual){
            int k=-1;for(int j=0;j<int(groove::modelClasses.size());++j)if(groove::modelClasses[j]==target)k=j;
            if(k<0||!neural.valid||!neural.supported[k]){creativeInfo.setText("Choose a reliable instrument in APPLY TO for Manual",juce::dontSendNotification);return;}
            auto h=neural.hits[size_t(k)];bank=groove::slicePattern(neural.stems[size_t(k)],sr,h);double unit=60*sr/bpm.getValue();next.beats=double(source.front().size())/unit;
            if(next.beats>32){creativeInfo.setText("Manual supports up to 8 bars",juce::dontSendNotification);return;}
            for(size_t i=0;i<h.size();++i)next.hits.push_back({h[i].sample/unit,1.f,false,int(i)});smart.setToggleState(true,juce::dontSendNotification);
        }else{
            auto shot=groove::extractShot(source,sr,&neural,target);if(!shot.empty())bank.push_back(std::move(shot));for(auto& a:extraShots)bank.push_back(a);
            if(bank.empty()){creativeInfo.setText("Load a one-shot or select a detected source instrument",juce::dontSendNotification);return;}
            if(m==2){
                if(referenceAudio.empty()){creativeInfo.setText("LOAD REFERENCE first",juce::dontSendNotification);return;}
                groove::NeuralSeparation refSep;if(refClass!=I::All)refSep=groove::separateExperimental(referenceAudio,referenceSr,{},true,65);
                next=groove::transferPattern(referenceAudio,referenceSr,refBpm.getValue(),refClass,refSep.valid?&refSep:nullptr);
                if(next.hits.empty()||next.beats>32){creativeInfo.setText("No reliable reference pattern (max 8 bars). Try isolated reference.",juce::dontSendNotification);return;}
            }else next=groove::generatePattern(refClass==I::All?target:refClass,std::max(1,patternBars.getSelectedId()),density.getValue()/100.,complexity.getValue()/100.,grooveAmount.getValue()/100.,++patternSeed,patternActive&&!manualPattern&&manualInstrument==target?rhythm:groove::RhythmPattern{});
        }
        if(next.hits.empty()||bank.empty())return;
        if(patternActive&&!manual&&m==3&&!manualPattern&&manualInstrument==target&&shots==bank)pushPattern();else {undoHistory.clear();redoHistory.clear();}
        patternActive=true;manualPattern=manual;manualInstrument=target;shots=std::move(bank);rhythm=std::move(next);if(manual)manualBase=rhythm;patternView.pattern=&rhythm;
        creativeInfo.setText(juce::String(int(rhythm.hits.size()))+" events | "+(manual?"isolated reconstruction beta":m==2?"transferred timing & velocity":rhythm.learned?"learned rhythm statistics":"rhythm rules / sparse class"),juce::dontSendNotification);refresh();
    }
    void chooseExtraShots(){
        if(source.empty()||busy())return;chooser=std::make_unique<juce::FileChooser>("Add compatible one-shots",juce::File{},"*.wav;*.aif;*.aiff;*.flac");auto safe=juce::Component::SafePointer<Editor>(this);
        chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles|juce::FileBrowserComponent::canSelectMultipleItems,[safe](const juce::FileChooser& f){if(!safe)return;for(auto file:f.getResults()){std::unique_ptr<juce::AudioFormatReader> reader(safe->formats.createReaderFor(file));if(!reader||reader->lengthInSamples<1||reader->lengthInSamples>2*reader->sampleRate)continue;int n=int(reader->lengthInSamples),ch=std::min(2,int(reader->numChannels));juce::AudioBuffer<float> b(ch,n);if(!reader->read(&b,0,n,0,true,true))continue;groove::Audio a(ch,std::vector<float>(n));for(int c=0;c<ch;++c)std::copy_n(b.getReadPointer(c),n,a[size_t(c)].begin());a=groove::resampleShot(a,reader->sampleRate,safe->sr);if(!a.empty()&&safe->extraShots.size()<12)safe->extraShots.push_back(std::move(a));}safe->creativeInfo.setText(juce::String(int(safe->extraShots.size()))+" extra one-shots | Build pattern to use",juce::dontSendNotification);});
    }
    void updateSettings(){
        settings.bpm=bpm.getValue();settings.swing=swing.getValue();settings.strength=intensity.getValue();settings.humanize=human.getValue();
        settings.divisions=grid.getSelectedId()==1?4:2;
        settings.freeMode=mode.getSelectedId()==2;settings.referenceMode=mode.getSelectedId()==3;
        settings.reference=referenceMap;settings.lockKicks=kick.getToggleState();settings.removeKick=removeKick.getToggleState();settings.removeClap=removeClap.getToggleState();settings.allowBassLock=false;settings.removeAmount=float(removeAmount.getValue()/100.);settings.protectOthers=protect.getToggleState();settings.preset=groove::Preset(std::max(0,preset.getSelectedId()-1));
        bool genre=settings.preset==groove::Preset::House2026||settings.preset==groove::Preset::TechHouseGroove;
        if(settings.referenceMode||genre)settings.divisions=4;
        settings.applyTo=groove::Instrument(std::max(0,applyTo.getSelectedId()-1));
        wave.filter=settings.applyTo;wave.freeMode=settings.freeMode;
        swing.setEnabled(!settings.freeMode&&!settings.referenceMode);
        for(auto* c:{&intensity,&human})c->setEnabled(!settings.freeMode);
        preset.setEnabled(!settings.freeMode&&!settings.referenceMode);
        grid.setEnabled(!settings.freeMode&&!settings.referenceMode&&!genre);
        refBpm.setEnabled(!referenceAudio.empty());
        kick.setEnabled(!settings.freeMode);removeKick.setEnabled(!source.empty());removeClap.setEnabled(!source.empty());clear.setEnabled(!source.empty());save.setEnabled(!rendered.empty());drag.setEnabled(!rendered.empty());
        smart.setEnabled(neural.valid&&!busy());buildPattern.setEnabled(!source.empty()&&!busy());loadShots.setEnabled(!source.empty()&&!busy());mixerGain.setEnabled(neural.valid&&!busy()&&settings.applyTo!=I::All);muteBtn.setEnabled(mixerGain.isEnabled());extractBtn.setEnabled(mixerGain.isEnabled());patternView.setEnabled(!busy()&&patternActive);
        load.setEnabled(!busy());play.setEnabled(!busy()&&!rendered.empty());original.setEnabled(!busy()&&!source.empty());wave.setEnabled(!busy());
        if(busy()){
            for(auto* c:{static_cast<juce::Component*>(&mode),static_cast<juce::Component*>(&profile),static_cast<juce::Component*>(&applyTo),static_cast<juce::Component*>(&bpm),static_cast<juce::Component*>(&sense),static_cast<juce::Component*>(&reset),static_cast<juce::Component*>(&restoreAll),static_cast<juce::Component*>(&loadRef),static_cast<juce::Component*>(&refBpm),static_cast<juce::Component*>(&clear),static_cast<juce::Component*>(&removeKick),static_cast<juce::Component*>(&removeClap),static_cast<juce::Component*>(&kick),static_cast<juce::Component*>(&swing),static_cast<juce::Component*>(&intensity),static_cast<juce::Component*>(&human),static_cast<juce::Component*>(&preset),static_cast<juce::Component*>(&grid),static_cast<juce::Component*>(&save),static_cast<juce::Component*>(&drag)})c->setEnabled(false);
        }
    }
    void refresh(bool audioToo=true){
        rememberTiming();updateSettings();repaint(mapArea);repaint(outputArea);
        if(busy())return;
        if(source.empty()){wave.repaint();outputInfo.setText("Load a loop to create a final sample",juce::dontSendNotification);return;}
        bool wantIso=smart.getToggleState()&&neural.valid;
        if(wantIso!=isolationActive){hits.swap(alternateHits);isolationActive=wantIso;wave.selected=-1;}
        wave.isolated=isolationActive;wave.drums=isolationActive?nullptr:&drumAnalysis;
        settings.independentTiming=isolationActive;settings.lockClaps=!isolationActive;
        dest=isolationActive?groove::isolatedTargets(hits,neural,int(source.front().size()),sr,settings):groove::targets(hits,int(source.front().size()),sr,settings);
        if(audioToo){
            if(creativeTab&&patternActive){rendered=processCreative();}
            else if(isolationActive){
                rendered=groove::renderIsolated(source,neural,hits,sr,settings);
            }else{
                // Global mode processes the waveform, never claims independent
                // edits. Only the dedicated grid remover can cut named drums.
                auto cleaned=groove::removeGridDrums(source,drumAnalysis,settings.removeKick,settings.removeClap);
                if(settings.applyTo==I::All)rendered=groove::render(cleaned,hits,sr,settings);
                else {rendered=std::move(cleaned);for(size_t i=0;i<dest.size();++i)dest[i]=hits[i].sample;}
            }
            if(!rendered.empty()){rendered=groove::glueOutput(rendered,sr,glue.getValue(),grDb);if(rendered!=source)groove::preventOvers(rendered,peakDb);else peakDb=0;}
            glueInfo.setText("GR "+juce::String(grDb,1)+" dB"+(peakDb>0?" | peak trim "+juce::String(peakDb,1)+" dB":""),juce::dontSendNotification);
            if(delta.getToggleState()&&isolationActive&&!creativeTab&&!sourcePreview){auto only=settings;only.independentTiming=false;only.strength=0;only.freeMode=false;only.soloInstrument=I::All;only.stemGain.fill(1);only.applyTo=I::Unknown;auto clean=groove::renderIsolated(source,neural,hits,sr,only);auto d=source;for(size_t c=0;c<d.size();++c)for(size_t j=0;j<d[c].size();++j)d[c][j]-=clean[c][j];proc.setAudio(d,sr);}
            else proc.setAudio(sourcePreview?source:rendered,sr);
            patternView.repaint();
            updateSettings();
        }
        wave.repaint();repaint(outputArea);
        if(wave.selected>=0&&wave.selected<int(hits.size())){
            const auto& hit=hits[size_t(wave.selected)];
            markerInfo.setColour(juce::Label::textColourId,instrumentColour(hit.instrument));
            double ms=(dest[size_t(wave.selected)]-hit.sample)*1000./sr;
            markerInfo.setText(juce::String(groove::instrumentName(hit.instrument))+"  "+juce::String(ms,1)+" ms"+(hit.instrumentManual?" | manual":" | estimate")+(hit.locked?" | locked":""),juce::dontSendNotification);
        }else{markerInfo.setColour(juce::Label::textColourId,muted);markerInfo.setText("Grey = source / colour = adjusted",juce::dontSendNotification);}
        juce::String status=juce::String(int(hits.size()))+" hits | "+juce::String(drumAnalysis.removableKicks)+" kicks / "+juce::String(drumAnalysis.removableClaps)+" claps supported";
        if(isolationActive){
            status=juce::String(int(hits.size()))+" markers | "+juce::String(int(std::count(neural.supported.begin(),neural.supported.end(),true)))+" stems | "+juce::String(int(std::count_if(settings.stemTiming.begin(),settings.stemTiming.end(),[](auto& t){return t.enabled;})))+" custom grooves";
            if(settings.applyTo!=I::All&&!groove::supportsInstrument(neural,settings.applyTo))status+=" | no reliable stem";
            if((settings.removeKick&&!groove::supportsInstrument(neural,I::Kick))||(settings.removeClap&&!groove::supportsInstrument(neural,I::Clap)))status+=" | requested stem unavailable";
        }else if(settings.applyTo!=I::All)status+=" | enable isolated edit";
        else if((settings.removeKick&&!drumAnalysis.removableKicks)||(settings.removeClap&&!drumAnalysis.removableClaps))status+=" | no reliable match";
        info.setText(status,juce::dontSendNotification);
        outputInfo.setText("Ready to drag  |  "+stem+"_Groove  |  24-bit / "+juce::String(int(sr))+" Hz",juce::dontSendNotification);
    }
    void restoreGroups(){
        settings.removed.fill(false);settings.stemGain.fill(1.f);settings.soloInstrument=I::All;extractBtn.setButtonText("SOLO / EXTRACT");delta.setToggleState(false,juce::dontSendNotification);glue.setValue(0,juce::dontSendNotification);mixerGain.setValue(100,juce::dontSendNotification);removeAmount.setValue(100,juce::dontSendNotification);removeKick.setToggleState(false,juce::dontSendNotification);removeClap.setToggleState(false,juce::dontSendNotification);
    }
    void toggleGroup(I inst){
        if(inst!=I::Kick&&inst!=I::Clap){
            if(!isolationActive&&neural.valid&&groove::supportsInstrument(neural,inst)){smart.setToggleState(true,juce::dontSendNotification);refresh();}
            if(!isolationActive||!groove::supportsInstrument(neural,inst)){info.setText("No reliable isolated stem — original retained",juce::dontSendNotification);return;}
        }
        if(inst==I::Kick)removeKick.setToggleState(!removeKick.getToggleState(),juce::dontSendNotification);
        else if(inst==I::Clap)removeClap.setToggleState(!removeClap.getToggleState(),juce::dontSendNotification);
        else settings.removed[size_t(inst)]=!settings.removed[size_t(inst)];
        refresh();
    }
    void analyseDedicated(){
        if(source.empty())return;
        drumAnalysis=groove::analyseGridDrums(source,sr,bpm.getValue(),sourceMayHaveKick);
    }
    void clearLoop(){
        proc.stop();patternActive=false;patternView.pattern=nullptr;rhythm={};shots.clear();extraShots.clear();undoHistory.clear();redoHistory.clear();source.clear();rendered.clear();hits.clear();alternateHits.clear();isolationActive=false;dest.clear();drumAnalysis={};neural={};wave.selected=-1;
        restoreGroups();sourcePreview=false;original.setToggleState(false,juce::dontSendNotification);
        proc.setAudio({},sr);fileName.setText("No sample loaded",juce::dontSendNotification);
        markerInfo.setText({},juce::dontSendNotification);info.setText("Load a loop to begin",juce::dontSendNotification);refresh();
    }
    void analyse(){
        if(source.empty()||busy())return;
        if(isolationActive){startAnalysis();return;}
        auto old=std::move(hits);
        hits=groove::detect(source,sr,groove::Profile(std::max(0,profile.getSelectedId()-1)),sense.getValue());
        groove::classifyInstruments(source,sr,hits,sourceMayHaveKick);
        groove::applyGridLabels(hits,drumAnalysis,sr);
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
        if(busy())return;
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(f));
        if(!reader||reader->lengthInSamples<=0||reader->sampleRate<=0){info.setText("Cannot open this audio file",juce::dontSendNotification);return;}
        if(reader->lengthInSamples>reader->sampleRate*30){info.setText("Prototype accepts loops up to 30 seconds",juce::dontSendNotification);return;}
        int n=int(reader->lengthInSamples),ch=std::min(2,int(reader->numChannels));
        juce::AudioBuffer<float> buffer(ch,n);if(!reader->read(&buffer,0,n,0,true,true)){info.setText("Audio read failed",juce::dontSendNotification);return;}
        proc.stop();patternActive=false;patternView.pattern=nullptr;rhythm={};shots.clear();extraShots.clear();undoHistory.clear();redoHistory.clear();proc.setAudio({},sr);hits.clear();alternateHits.clear();isolationActive=false;dest.clear();rendered.clear();drumAnalysis={};neural={};wave.selected=-1;fit.triggerClick();smart.setToggleState(false,juce::dontSendNotification);restoreGroups();sourcePreview=false;original.setToggleState(false,juce::dontSendNotification);source.assign(size_t(ch),std::vector<float>(size_t(n)));resetTimingState();
        for(int c=0;c<ch;++c)std::copy(buffer.getReadPointer(c),buffer.getReadPointer(c)+n,source[size_t(c)].begin());
        sr=reader->sampleRate;stem=f.getFileNameWithoutExtension();wave.sr=sr;
        auto lowerName=stem.toLowerCase();
        sourceMayHaveKick=!(lowerName.contains("no_kick")||lowerName.contains("no-kick")||lowerName.contains("no kick")||lowerName.contains("nokick"));
        if(auto suggestion=groove::tempoHintFromFilename(stem.toStdString(),double(n)/sr)){
            bpm.setValue(*suggestion,juce::dontSendNotification);
            bpmStatus="BPM hinted by filename";
        }else bpmStatus="Check source BPM";
        fileName.setText(f.getFileName(),juce::dontSendNotification);startAnalysis();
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
        if(busy())return;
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
        auto dir=juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("The Groove Exports");
        dir.createDirectory();
        auto f=dir.getNonexistentChildFile(stem+"_TG_"+juce::String(int(bpm.getValue()))+"BPM_S"+juce::String(int(swing.getValue())), ".wav");
        if(writeWave(f))return f;info.setText("Export failed",juce::dontSendNotification);return {};
    }
public:
    explicit Editor(Processor& p):AudioProcessorEditor(p),proc(p){
        formats.registerBasicFormats();
        style.setColour(juce::Slider::rotarySliderFillColourId,lime);
        style.setColour(juce::Slider::rotarySliderOutlineColourId,juce::Colour(0xff3d4644));
        style.setColour(juce::Slider::thumbColourId,lime);
        style.setColour(juce::Slider::trackColourId,lime);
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
        for(auto* button:{&load,&play,&stop,&reset,&save,&original,&loadRef,&clear,&restoreAll,static_cast<juce::TextButton*>(&drag)})addAndMakeVisible(*button);
        for(auto* label:{&fileName,&info,&refInfo,&markerInfo,&outputInfo}){addAndMakeVisible(*label);label->setColour(juce::Label::textColourId,muted);}
        fileName.setText("No sample loaded",juce::dontSendNotification);
        refInfo.setText("Optional: load a loop to extract its groove",juce::dontSendNotification);
        addAndMakeVisible(wave);wave.audio=&source;wave.processed=&rendered;wave.hits=&hits;wave.targets=&dest;wave.drums=&drumAnalysis;wave.separation=&neural;wave.settings=&settings;wave.toggleGroup=[this](I inst){toggleGroup(inst);};
        wave.move=[this](int i,double ms){hits[size_t(i)].manualMs=juce::jlimit(-500.,500.,ms);refresh(false);};
        wave.changed=[this]{refresh();};
        wave.onSelection=[this]{refresh(false);};
        wave.changeInstrument=[this](int i,groove::Instrument inst){
            auto& h=hits[size_t(i)];h.instrument=inst;h.instrumentConfidence=1;h.instrumentManual=true;refresh();
        };
        wave.lockHit=[this](int i){hits[size_t(i)].locked=!hits[size_t(i)].locked;refresh();};
        wave.remove=[this](int i){hits.erase(hits.begin()+i);refresh();};
        wave.add=[this](int pos,I inst){
            if(isolationActive){
                if(!groove::supportsInstrument(neural,inst)||std::find(groove::modelClasses.begin(),groove::modelClasses.end(),inst)==groove::modelClasses.end())return;
                if(std::any_of(hits.begin(),hits.end(),[&](auto& h){return h.instrument==inst&&std::abs(h.sample-pos)<sr*.004;}))return;
                groove::Hit h;h.sample=pos;h.instrument=inst;h.instrumentConfidence=1;h.instrumentManual=true;hits.push_back(h);
            }else{
                if(std::any_of(hits.begin(),hits.end(),[&](auto& h){return std::abs(h.sample-pos)<sr*.004;}))return;
                std::vector<groove::Hit> one{{pos,1,0,false,0}};
                groove::classifyInstruments(source,sr,one,sourceMayHaveKick);hits.push_back(one.front());
            }
            std::stable_sort(hits.begin(),hits.end(),[](auto& a,auto& b){return a.sample<b.sample;});refresh();
        };
        combo(mode,{"House","Free","Groove Extract"},1,"MODE");combo(profile,{"Auto","Hi-hats","Shakers","Percussion"},1,"DETECTION");
        combo(preset,{"Straight swing","Underground","Latin Pocket","UK Shuffle","Funky Pocket","Loose Groove","Tight Club","House 2026","Tech House Groove"},2,"GROOVE");
        combo(grid,{"1/16","1/8"},1,"GRID");
        combo(applyTo,{"All instruments","Unclassified","Kick","Hi-hat","Shaker","Conga","Bongo","Timbale","Hand drum","Top percussion","Clap","Open hi-hat","Closed hi-hat","Snare","Tom","Crash","Rimshot","Clave","Cowbell"},1,"APPLY TO");
        applyTo.onChange=[this]{rememberTiming();displayTiming(I(std::max(0,applyTo.getSelectedId()-1)));mixerGain.setValue(100*settings.stemGain[size_t(std::max(0,applyTo.getSelectedId()-1))],juce::dontSendNotification);if(applyTo.getSelectedId()>1&&neural.valid)smart.setToggleState(true,juce::dontSendNotification);refresh();};
        applyTo.setTooltip("Each instrument retains its own groove settings. All changes the default for uncustomized stems; Reset clears overrides.");
        setupSlider(bpm,60,200,.1,128,"SOURCE BPM");setupSlider(swing,50,75,.1,58,"SWING","%");
        setupSlider(intensity,0,100,1,85,"INTENSITY","%");setupSlider(human,0,100,1,0,"HUMANIZE","%");setupSlider(sense,0,100,1,55,"DETECT","%");
        addAndMakeVisible(grooveTab);addAndMakeVisible(reTab);grooveTab.setToggleState(true,juce::dontSendNotification);grooveTab.onClick=[this]{setTab(false);};reTab.onClick=[this]{setTab(true);};
        addAndMakeVisible(patternView);patternView.before=[this]{pushPattern();};patternView.changed=[this]{refresh();};
        addAndMakeVisible(creativeInfo);creativeInfo.setColour(juce::Label::textColourId,muted);creativeInfo.setText("Select Manual, Transfer or Generate",juce::dontSendNotification);
        combo(patternMode,{"Manual","Pattern Transfer","Generate"},1,"RE-GROOVE MODE");
        combo(patternClass,{"All instruments","Unclassified","Kick","Hi-hat","Shaker","Conga","Bongo","Timbale","Hand drum","Top percussion","Clap","Open hi-hat","Closed hi-hat","Snare","Tom","Crash","Rimshot","Clave","Cowbell"},7,"REFERENCE / STYLE");
        combo(patternBars,{"1 bar","2 bars","3 bars","4 bars"},1,"LENGTH");patternMode.onChange=[this]{creativeInfo.setText("Build pattern to apply new mode",juce::dontSendNotification);};
        for(auto* c:{&density,&complexity,&grooveAmount,&removeAmount,&mixerGain,&glue}){addAndMakeVisible(*c);c->setSliderStyle(juce::Slider::LinearHorizontal);c->setTextBoxStyle(juce::Slider::TextBoxLeft,false,43,20);c->setRange(0,100,1);c->setTextValueSuffix("%");}
        density.setValue(55,juce::dontSendNotification);complexity.setValue(45,juce::dontSendNotification);grooveAmount.setValue(75,juce::dontSendNotification);removeAmount.setValue(100,juce::dontSendNotification);mixerGain.setValue(100,juce::dontSendNotification);glue.setValue(0,juce::dontSendNotification);
        setupLabel(density,"DENSITY");setupLabel(complexity,"COMPLEXITY");setupLabel(grooveAmount,"GROOVE AMOUNT");
        addAndMakeVisible(protect);protect.setToggleState(true,juce::dontSendNotification);addAndMakeVisible(delta);
        for(auto* l:{&glueInfo,&glueLabel,&levelLabel,&removeLabel}){addAndMakeVisible(*l);l->setColour(juce::Label::textColourId,muted);}
        glueLabel.setText("THE GLUE",juce::dontSendNotification);levelLabel.setText("LEVEL",juce::dontSendNotification);removeLabel.setText("REMOVE",juce::dontSendNotification);
        for(auto* b:{&buildPattern,&loadShots,&undoPattern,&redoPattern,&extractBtn,&muteBtn})addAndMakeVisible(*b);
        buildPattern.onClick=[this]{makePattern();};loadShots.onClick=[this]{chooseExtraShots();};undoPattern.onClick=[this]{applyPatternUndo(false);};redoPattern.onClick=[this]{applyPatternUndo(true);};protect.onClick=[this]{refresh();};delta.onClick=[this]{refresh();};removeAmount.onValueChange=[this]{refresh();};glue.onValueChange=[this]{refresh();};
        mixerGain.onValueChange=[this]{auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(inst!=I::All&&neural.valid){smart.setToggleState(true,juce::dontSendNotification);for(auto k:groove::modelClasses)if(groove::instrumentMatches(inst,k))settings.stemGain[size_t(k)]=float(mixerGain.getValue()/100.);}refresh();};
        muteBtn.onClick=[this]{auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(inst!=I::All)mixerGain.setValue(mixerGain.getValue()>0?0:100);};
        extractBtn.onClick=[this]{auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(inst==I::All||!groove::supportsInstrument(neural,inst)){info.setText("Select a reliable isolated instrument",juce::dontSendNotification);return;}smart.setToggleState(true,juce::dontSendNotification);settings.soloInstrument=settings.soloInstrument==inst?I::All:inst;extractBtn.setButtonText(settings.soloInstrument==I::All?"SOLO / EXTRACT":"SOLO ACTIVE");refresh();};
        addAndMakeVisible(refBpm);refBpm.setRange(60,200,.1);refBpm.setValue(128,juce::dontSendNotification);
        refBpm.setSliderStyle(juce::Slider::IncDecButtons);refBpm.setTextBoxStyle(juce::Slider::TextBoxLeft,false,75,24);
        refBpm.setTextValueSuffix(" BPM");refBpm.onValueChange=[this]{analyseReference();};
        addAndMakeVisible(kick);kick.setToggleState(true,juce::dontSendNotification);
        addAndMakeVisible(loopPreview);loopPreview.setToggleState(true,juce::dontSendNotification);
        addAndMakeVisible(removeKick);addAndMakeVisible(removeClap);
        addAndMakeVisible(smart);smart.setTooltip("Estimated stems: edit independently, with unassigned audio retained. Separation is experimental and may leave bleed. Turn off for whole-loop groove and dedicated grid removal.");smart.onClick=[this]{refresh();};
        addAndMakeVisible(zoomControl);addAndMakeVisible(panControl);addAndMakeVisible(fit);
        zoomControl.setRange(1,32,1);zoomControl.setValue(1,juce::dontSendNotification);zoomControl.setSliderStyle(juce::Slider::LinearHorizontal);zoomControl.setTextBoxStyle(juce::Slider::TextBoxLeft,false,52,22);zoomControl.setTextValueSuffix("x");zoomControl.setTooltip("Zoom timeline");
        panControl.setRange(0,1,.001);panControl.setValue(0,juce::dontSendNotification);panControl.setSliderStyle(juce::Slider::LinearHorizontal);panControl.setTextBoxStyle(juce::Slider::NoTextBox,false,0,0);panControl.setTooltip("Scroll across sample");
        zoomControl.onValueChange=[this]{wave.zoom=zoomControl.getValue();patternView.zoom=zoomControl.getValue();wave.repaint();patternView.repaint();};
        panControl.onValueChange=[this]{wave.pan=panControl.getValue();patternView.pan=panControl.getValue();wave.repaint();patternView.repaint();};
        fit.onClick=[this]{zoomControl.setValue(1);panControl.setValue(0);};
        removeKick.onClick=[this]{refresh();};removeClap.onClick=[this]{refresh();};
        clear.onClick=[this]{clearLoop();};restoreAll.onClick=[this]{restoreGroups();refresh();};
        loopPreview.onClick=[this]{proc.setLoopPlayback(loopPreview.getToggleState());};
        mode.onChange=[this]{refresh();};grid.onChange=[this]{refresh();};preset.onChange=[this]{
            const std::array<double,9> amounts={50,58,56,66.7,60,55,53,50,50};
            swing.setValue(amounts[size_t(std::max(0,preset.getSelectedId()-1))],juce::dontSendNotification);refresh();
        };
        profile.onChange=[this]{analyse();};
        bpm.onValueChange=[this]{bpmStatus="Manual BPM";if(!bpm.isMouseButtonDown()){analyseDedicated();if(isolationActive)refresh();else analyse();}else refresh(false);};
        bpm.onDragEnd=[this]{analyseDedicated();if(isolationActive)refresh();else analyse();};
        for(auto* slider:{&swing,&intensity,&human})slider->onValueChange=[this]{refresh();};
        sense.onDragEnd=[this]{analyse();};sense.onValueChange=[this]{if(!sense.isMouseButtonDown())analyse();};
        kick.onClick=[this]{refresh();};play.onClick=[this]{proc.play();};stop.onClick=[this]{proc.stop();};
        reset.onClick=[this]{if(creativeTab){patternActive=false;patternView.pattern=nullptr;rhythm={};shots.clear();undoHistory.clear();redoHistory.clear();}restoreGroups();for(auto* list:{&hits,&alternateHits})for(auto& h:*list){h.manualMs=0;h.locked=false;}swing.setValue(50,juce::dontSendNotification);intensity.setValue(0,juce::dontSendNotification);human.setValue(0,juce::dontSendNotification);resetTimingState();refresh();};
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
        setSize(1230,1010);setResizable(true,true);setResizeLimits(940,900,1600,1200);resetTimingState();setTab(false);updateSettings();
    }
    ~Editor()override{stopTimer();if(job)job->cancel=true;if(worker.joinable())worker.join();proc.stop();setLookAndFeel(nullptr);}
    bool isInterestedInFileDrag(const juce::StringArray& files) override{return !files.isEmpty();}
    void filesDropped(const juce::StringArray& files,int x,int y)override{
        if(files.isEmpty()||busy())return;
        if(loadRef.getBounds().contains(x,y)||refInfo.getBounds().contains(x,y)||refBpm.getBounds().contains(x,y))
            loadReference(juce::File(files[0]));
        else loadFile(juce::File(files[0]));
    }
    void paint(juce::Graphics& g)override{
        g.fillAll(bg);g.setColour(lime);g.setFont(juce::FontOptions(30.f,juce::Font::bold));g.drawText("THE GROOVE",20,10,getWidth()-40,40,juce::Justification::centredLeft);
        g.setFont(12);g.setColour(muted);g.drawText("OFFGRID AUDIO  |  0.9.0 DEVELOPMENT BETA",20,47,250,20,juce::Justification::centredLeft);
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
        if(!outputArea.isEmpty()){
            g.setColour(juce::Colour(0xff202b28));g.fillRoundedRectangle(outputArea.toFloat(),7);
            auto box=outputArea.reduced(9);g.setColour(lime);g.setFont(12.f);
            g.drawText("FINAL SAMPLE",box.getX(),box.getY(),104,17,juce::Justification::centredLeft);
            if(!rendered.empty()){
                int x=box.getX()+112,y=box.getY()+3,w=86,h=box.getHeight()-5;
                g.setColour(juce::Colour(0xff15201d));g.fillRoundedRectangle(float(x),float(y),float(w),float(h),3);
                auto& c=rendered.front();g.setColour(lime);
                for(int j=0;j<w;++j){int a=int(int64_t(j)*c.size()/w),b=std::max(a+1,int(int64_t(j+1)*c.size()/w));float p=0;for(int k=a;k<std::min(int(c.size()),b);++k)p=std::max(p,std::abs(c[size_t(k)]));g.drawVerticalLine(x+j,y+h*.5f-p*h*.42f,y+h*.5f+p*h*.42f);}
            }
        }
    }
    void resized()override{
        auto r=getLocalBounds().reduced(18);auto h=r.removeFromTop(50);reTab.setBounds(h.removeFromRight(135).reduced(3,9));grooveTab.setBounds(h.removeFromRight(135).reduced(3,9));
        auto toolbar=r.removeFromTop(32);
        load.setBounds(toolbar.removeFromLeft(108));toolbar.removeFromLeft(6);
        clear.setBounds(toolbar.removeFromRight(97).reduced(2,0));reset.setBounds(toolbar.removeFromRight(63).reduced(2,0));
        stop.setBounds(toolbar.removeFromRight(60).reduced(2,0));original.setBounds(toolbar.removeFromRight(88).reduced(2,0));play.setBounds(toolbar.removeFromRight(85).reduced(2,0));fileName.setBounds(toolbar);
        r.removeFromTop(8);
        auto nav=r.removeFromTop(27);
        fit.setBounds(nav.removeFromRight(55).reduced(2,1));zoomControl.setBounds(nav.removeFromLeft(155).reduced(2,1));panControl.setBounds(nav.reduced(2,1));
        auto main=r.removeFromTop(std::max(245,getHeight()-528));wave.setBounds(main);patternView.setBounds(main);
        auto statusRow=r.removeFromTop(23);
        restoreAll.setBounds(statusRow.removeFromRight(112).reduced(2,1));
        markerInfo.setBounds(statusRow.removeFromRight(std::min(280,statusRow.getWidth()/3)));info.setBounds(statusRow);
        r.removeFromTop(5);auto refRow=r.removeFromTop(28);
        loadRef.setBounds(refRow.removeFromLeft(142));refRow.removeFromLeft(6);
        refBpm.setBounds(refRow.removeFromRight(130));refInfo.setBounds(refRow);
        mapArea=juce::Rectangle<int>(); // grid position is shown directly in the editor
        r.removeFromTop(23);auto combos=r.removeFromTop(31);
        const int w=combos.getWidth()/5;
        if(!creativeTab){for(auto* c:{&mode,&profile,&preset,&grid,&applyTo})c->setBounds(combos.removeFromLeft(w).reduced(4,0));}else{for(auto* c:{&patternMode,&patternClass,&patternBars,&applyTo})c->setBounds(combos.removeFromLeft(w).reduced(4,0));buildPattern.setBounds(combos.reduced(3,0));}
        r.removeFromTop(23);auto sliders=r.removeFromTop(31);const int kw=sliders.getWidth()/5;
        if(!creativeTab){for(auto* s:{&bpm,&swing,&intensity,&human,&sense})s->setBounds(sliders.removeFromLeft(kw).reduced(4,0));}else{bpm.setBounds(sliders.removeFromLeft(kw).reduced(4,0));density.setBounds(sliders.removeFromLeft(kw).reduced(4,0));complexity.setBounds(sliders.removeFromLeft(kw).reduced(4,0));grooveAmount.setBounds(sliders.removeFromLeft(kw).reduced(4,0));loadShots.setBounds(sliders.reduced(3,0));}
        r.removeFromTop(3);auto bottom=r.removeFromTop(28);
        kick.setBounds(bottom.removeFromLeft(112));removeKick.setBounds(bottom.removeFromLeft(132));removeClap.setBounds(bottom.removeFromLeft(132));loopPreview.setBounds(bottom.removeFromLeft(142));smart.setBounds(bottom.removeFromLeft(190));
        r.removeFromTop(3);auto mx=r.removeFromTop(27);
        if(creativeTab){undoPattern.setBounds(mx.removeFromLeft(66).reduced(2,0));redoPattern.setBounds(mx.removeFromLeft(66).reduced(2,0));creativeInfo.setBounds(mx);}
        else{protect.setBounds(mx.removeFromLeft(148));delta.setBounds(mx.removeFromLeft(108));extractBtn.setBounds(mx.removeFromLeft(120));muteBtn.setBounds(mx.removeFromLeft(65));levelLabel.setBounds(mx.removeFromLeft(46));mixerGain.setBounds(mx.removeFromLeft(105));removeLabel.setBounds(mx.removeFromLeft(57));removeAmount.setBounds(mx.removeFromLeft(105));}
        auto gg=r.removeFromTop(28);glueLabel.setBounds(gg.removeFromLeft(83));glue.setBounds(gg.removeFromLeft(150));glueInfo.setBounds(gg.removeFromLeft(300));r.removeFromTop(2);outputArea=r.removeFromTop(50);
        auto out=outputArea.reduced(7);drag.setBounds(out.removeFromRight(135));out.removeFromRight(5);save.setBounds(out.removeFromRight(105));
        out.removeFromLeft(std::min(205,out.getWidth()));outputInfo.setBounds(out);
    }

};
juce::AudioProcessorEditor* Processor::createEditor(){return new Editor(*this);}
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new Processor();}
