#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_gui_extra/juce_gui_extra.h>
#include "GrooveEngine.h"
#include "DrumEngine.h"
#include "OffgridEngine.h"
#include "KnownHandLoop.h"
#include "EventRegions.h"
#include "ResidualCleanup.h"
#include "RhythmicContext.h"
#include "CreativeEngine.h"
#include "BassSubDetector.h"
#include "StatePersistenceBridge.h"
#include "EditorSessionSync.h"
#include <atomic>
#include <thread>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>

namespace {
const auto lime=juce::Colour(0xffdaf775);
const auto bg=juce::Colour(0xff151719);
const auto panel=juce::Colour(0xff202427);
const auto muted=juce::Colour(0xffa4acaa);
const auto ink=juce::Colour(0xffedf0e9);

class Processor final:public juce::AudioProcessor {
    juce::SpinLock lock;
    groove::Audio audition,previousAudition;
    double previousCursor=0;
    int transitionLeft=0,transitionTotal=0;
    double sourceRate=48000,hostRate=48000,cursor=0;
    bool playing=false,loopPlayback=true;
    std::atomic<double> hostTempo{0.};
    std::atomic<int> viewPreference{0},movePreference{0};
    std::atomic<bool> syncPreference{true};
    tgstate::StatePersistenceBridge persistenceBridge;
    std::mutex persistenceIoMutex;
public:
    Processor():AudioProcessor(BusesProperties().withOutput("Output",juce::AudioChannelSet::stereo(),true)) {}
    const juce::String getName() const override{return "The Groove";}
    void prepareToPlay(double sr,int) override{hostRate=sr;}
    void releaseResources() override{}
    bool isBusesLayoutSupported(const BusesLayout& l)const override{return l.getMainOutputChannelSet()==juce::AudioChannelSet::stereo();}
    void processBlock(juce::AudioBuffer<float>& buffer,juce::MidiBuffer&) override{
        buffer.clear();
        double tempo=0;
        if(auto* ph=getPlayHead())if(auto pos=ph->getPosition())if(auto b=pos->getBpm())if(std::isfinite(*b)&&*b>=60&&*b<=200)tempo=*b;
        hostTempo.store(tempo,std::memory_order_relaxed);
        const juce::SpinLock::ScopedTryLockType guard(lock);
        if(!guard.isLocked()||!playing||audition.empty())return;
        const int length=int(audition[0].size());
        for(int i=0;i<buffer.getNumSamples();++i){
            if(cursor>=length){if(loopPlayback)cursor=std::fmod(cursor,double(length));else{playing=false;cursor=0;break;}}
            int index=int(cursor);float f=float(cursor-index);
            for(int c=0;c<buffer.getNumChannels();++c){
                auto& channel=audition[std::min(size_t(c),audition.size()-1)];
                float value=channel[size_t(index)]*(1-f)+channel[size_t(index+1<length?index+1:(loopPlayback?0:length-1))]*f;
                if(transitionLeft>0&&!previousAudition.empty()&&!previousAudition[0].empty()){
                    auto& old=previousAudition[std::min(size_t(c),previousAudition.size()-1)];
                    size_t j=std::min(old.size()-1,size_t(std::max(0.,previousCursor)));float w=1.f-float(transitionLeft)/std::max(1,transitionTotal);
                    value=old[j]*(1-w)+value*w;
                }
                buffer.setSample(c,i,value);
            }cursor+=sourceRate/std::max(1.,hostRate);
            if(transitionLeft>0){--transitionLeft;previousCursor+=sourceRate/std::max(1.,hostRate);if(!previousAudition.empty()&&previousCursor>=previousAudition[0].size())previousCursor=std::fmod(previousCursor,double(previousAudition[0].size()));}
        }
    }
    double getHostTempo()const{return hostTempo.load(std::memory_order_relaxed);}
    void setAudio(const groove::Audio& a,double sr){
        auto copy=a;
        const juce::SpinLock::ScopedLockType guard(lock);
        bool keep=playing&&!audition.empty()&&!copy.empty()&&sourceRate==sr;
        double frac=keep?cursor/std::max<size_t>(1,audition[0].size()):0.;
        if(keep){previousAudition.swap(audition);previousCursor=cursor;transitionTotal=transitionLeft=std::max(1,int(hostRate*.004));}
        else transitionLeft=0;
        audition.swap(copy);sourceRate=sr;if(!keep){cursor=0;playing=false;}else cursor=std::min(.999999,std::max(0.,frac))*audition[0].size();
    }
    void setLoopPlayback(bool on){const juce::SpinLock::ScopedLockType guard(lock);loopPlayback=on;}
    void play(){const juce::SpinLock::ScopedLockType guard(lock);cursor=0;playing=!audition.empty();}
    void stop(){const juce::SpinLock::ScopedLockType guard(lock);playing=false;cursor=0;transitionLeft=0;}
    struct Position { double fraction=0,seconds=0,duration=0;bool running=false; };
    Position position(){const juce::SpinLock::ScopedLockType guard(lock);return {audition.empty()?0.:cursor/std::max<size_t>(1,audition[0].size()),cursor/sourceRate,audition.empty()?0.:audition[0].size()/sourceRate,playing};}
    void seek(double fraction){const juce::SpinLock::ScopedLockType guard(lock);if(!audition.empty())cursor=std::clamp(fraction,0.,.999999)*audition[0].size();}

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
    void savePreferences(int view,int move,bool sync){viewPreference.store(view);movePreference.store(move);syncPreference.store(sync);}
    int preferredView()const{return viewPreference.load();}
    int preferredMove()const{return movePreference.load();}
    bool preferredSync()const{return syncPreference.load();}
    tgstate::StatePersistenceBridge& sessionPersistence() noexcept{return persistenceBridge;}
    void getStateInformation(juce::MemoryBlock& b)override{
        const std::lock_guard<std::mutex> guard(persistenceIoMutex);
        tgstate::Bytes encoded;
        const auto status=persistenceBridge.save(encoded);
        const auto view=static_cast<std::uint32_t>(std::clamp(preferredView(),0,2));
        const auto move=static_cast<std::uint32_t>(std::clamp(preferredMove(),0,2));
        const auto sync=preferredSync();
        if(status!=tgstate::StatePersistenceBridge::Status::ok||encoded.size()<13){
            b.reset();
            juce::MemoryOutputStream o(b,false);
            o.writeInt(0x54473131);o.writeInt(static_cast<int>(view));
            o.writeInt(static_cast<int>(move));o.writeBool(sync);
            return;
        }
        // Preferences occupy the unchecksummed legacy prefix.
        for(unsigned i=0;i<4;++i){
            encoded[4+i]=static_cast<std::uint8_t>(view>>(8*i));
            encoded[8+i]=static_cast<std::uint8_t>(move>>(8*i));
        }
        encoded[12]=sync?1u:0u;
        b.replaceAll(encoded.data(),encoded.size());
    }
    void setStateInformation(const void* data,int bytes)override{
        if(!data||bytes<13)return;
        const std::lock_guard<std::mutex> guard(persistenceIoMutex);
        if(persistenceBridge.restore(data,static_cast<std::size_t>(bytes))!=tgstate::StatePersistenceBridge::Status::ok)return;
        const auto restored=persistenceBridge.capture();
        if(restored.state){
            const auto& prefs=restored.state->preferences;
            savePreferences(static_cast<int>(prefs.view),static_cast<int>(prefs.move),prefs.sync);
        }
    }
};
using I=groove::Instrument;
static constexpr std::array<I,8> laneTypes={I::Kick,I::Clap,I::ClapGhost,I::HiHat,I::Shaker,I::HandDrum,I::Tom,I::Unknown};
static I laneOf(I i){if(i==I::Conga||i==I::Bongo)return I::HandDrum;if(i==I::OpenHat||i==I::ClosedHat)return I::HiHat;if(i==I::Snare)return I::Clap;if(i==I::Timbale||i==I::Crash||i==I::Rimshot||i==I::Clave||i==I::Cowbell||i==I::TopPerc)return I::Unknown;return i;}
static juce::String laneName(I i){i=laneOf(i);return i==I::Unknown?"Others":i==I::HandDrum?"Conga / Bongo":i==I::HiHat?"Hats":i==I::Shaker?"Shaker / Tambourine":i==I::Tom?"Toms":groove::instrumentName(i);}
juce::Colour instrumentColour(I inst){
    switch(laneOf(inst)){
        case I::Kick:return juce::Colour(0xfffa8c73);
        case I::HiHat:return juce::Colour(0xfff5a1d2);
        case I::Shaker:return juce::Colour(0xff75c4fa);
        case I::Clap:return juce::Colour(0xffb8a2f5);
        case I::Snare:case I::ClapGhost:return juce::Colour(0xffed9b55);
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
    const std::vector<groove::Hit>* bassSubMarkers=nullptr;
    const std::vector<int>* targets=nullptr;
    const groove::DrumAnalysis* drums=nullptr;
    const groove::Settings* settings=nullptr;
    double sr=48000;
    double zoom=1,pan=0;
    bool freeMode=false,isolated=false,manualEditor=false,snap=true,originalView=false,showSelected=false;
    int viewMode=0; // 0 both, 1 waveform, 2 lanes
    bool smartMove=false;
    groove::RhythmicContext context;
    groove::MoveAdvice advice;
    int dragOrigin=0,hovered=-1;
    std::function<void(double,double)> navigate;
    std::function<int(int)> duplicateDrag;
    bool didDuplicate=false;
    juce::String displayName(const groove::Hit& h)const{return h.customName.empty()?laneName(h.instrument):juce::String(h.customName);}
    int laneScroll=0;double playFraction=0;bool playing=false;
    std::function<void(I)> chooseLane,soloLane,muteLane;
    std::function<void(int)> duplicate,deleteHit,resetHit;
    std::function<bool(int,const juce::MouseEvent&)> externalDrag;
    std::function<void(double)> seek;
    std::function<void()> beginEdit;
    I monitor=I::All;const std::array<bool,size_t(I::Count)>* monitorMute=nullptr;
    int dragged=-1;bool wasExternal=false;double grabOffset=0;
    std::vector<I> activeLanes()const{
        std::vector<I> out;
        for(auto inst:laneTypes){
            bool found=hits&&std::any_of(hits->begin(),hits->end(),[&](const auto& h){return laneOf(h.instrument)==inst;});
            if(!found&&separation&&inst==I::Unknown)found=groove::supportsInstrument(*separation,inst);
            if(!found&&drums)found=std::any_of(drums->events.begin(),drums->events.end(),[&](const auto& e){return laneOf(e.instrument)==inst;});
            if(found&&(!showSelected||filter==I::All||groove::instrumentMatches(filter,inst)))out.push_back(inst);
        }
        if(viewMode==1)return {};
        int maxRows=viewMode==2?std::max(1,(getHeight()-26)/45):5;
        auto first=std::min(std::max(0,laneScroll),std::max(0,int(out.size())-maxRows));if(first>0)out.erase(out.begin(),out.begin()+first);
        if(int(out.size())>maxRows)out.resize(size_t(maxRows));return out;
    }
    const groove::NeuralSeparation* separation=nullptr;
    I filter=I::All;
    int selected=-1;
    std::function<void(int,double)> move;
    std::function<void(int)> lockHit,remove;
    std::function<void(int,I)> changeInstrument;
    std::function<void(I)> toggleGroup;
    std::function<void(int,I)> add;
    std::function<void()> changed,onSelection;
    int plotX()const{return juce::jlimit(195,228,getWidth()/5);}
    int plotW()const{return std::max(1,getWidth()-plotX()-4);}
    int laneHeight()const{return viewMode==2?std::max(40,(getHeight()-26)/std::max(1,int(activeLanes().size()))):manualEditor?40:27;}
    int waveHeight()const{return viewMode==2?0:viewMode==1?std::max(50,getHeight()-26):std::max(50,getHeight()-26-laneHeight()*int(activeLanes().size()));}
    int laneTop()const{return 22+waveHeight();}
    bool hasAudio()const{return audio&&!audio->empty()&&!audio->front().empty();}
    int len()const{return hasAudio()?int(audio->front().size()):1;}
    double span()const{return std::max(1.,len()/zoom);}
    double start()const{return std::max(0.,len()-span())*pan;}
    float xpos(int p)const{return plotX()+float((p-start())*plotW()/span());}
    double sampleAt(float x)const{return start()+(x-plotX())*span()/plotW();}
    bool visible(float x)const{return x>=plotX()&&x<=plotX()+plotW();}
    int endPos(int i)const{return targets&&i<int(targets->size())?(*targets)[size_t(i)]:(*hits)[size_t(i)].sample;}
    bool removed(I inst)const{
        if(!settings)return false;
        if(inst==I::Kick)return settings->removeKick;
        if(inst==I::Clap)return settings->removeClap||settings->removed[size_t(inst)];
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
        const auto lanes=activeLanes();const int graphBottom=std::min(getHeight()-2,lt+lh*int(lanes.size()));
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
            if(visible(xx)&&(i%div==0||unit*w/span()>=5))g.drawVerticalLine(int(xx),20.f,float(graphBottom));
        }
        g.setFont(13.f);g.setColour(lime);g.drawText(monitor!=I::All?"SOLO - "+laneName(monitor):originalView?"ORIGINAL":manualEditor?"RE-GROOVED":"PROCESSED",12,22,plotX()-16,wh,juce::Justification::centredLeft);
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
                double s0=start()+j*span()/w,s1=start()+(j+1)*span()/w;
                if(s0>=n)continue;
                int lo=juce::jlimit(0,vn-1,int(s0*vn/n)),hi=std::min(vn,std::max(lo+1,int(s1*vn/n)));
                while(mark<marks.size()&&marks[mark].first<=s1){last=marks[mark].first;current=marks[mark++].second;}
                float mn=0,mx=0;for(auto& c:a)for(int k=lo;k<hi;++k){mn=std::min(mn,c[size_t(k)]);mx=std::max(mx,c[size_t(k)]);}
                auto colour=isolated?muted.withAlpha(.42f):s0-last>sr*.18?muted:instrumentColour(current);if(monitor!=I::All&&!groove::instrumentMatches(monitor,current))colour=juce::Colour(0xff485652);
                g.setColour(colour.withAlpha(after?.95f:.82f));
                g.drawVerticalLine(x+j,half-juce::jlimit(-1.f,1.f,mx)*amp,half-juce::jlimit(-1.f,1.f,mn)*amp);
            }
            // One colour per marker, no repeated text clutter.
            for(auto& m:marks){if(isolated)break;if(showSelected&&filter!=I::All&&!groove::instrumentMatches(filter,m.second))continue;float xx=xpos(m.first);if(!visible(xx))continue;g.setColour(instrumentColour(m.second).withAlpha(.62f));g.drawVerticalLine(int(xx),float(top+4),float(top+wh-4));g.fillEllipse(xx-2.5f,float(top+2),5,5);}
        };
        if(viewMode!=2){
            if(!originalView&&processed&&!processed->empty())drawWave(*processed,true,22);else drawWave(*audio,false,22);
            if(bassSubMarkers)for(const auto& region:*bassSubMarkers){
                if(region.regionBegin<0||region.regionEnd<=region.regionBegin||region.regionEnd>n)continue;
                float left=xpos(region.regionBegin),right=xpos(region.regionEnd);
                if(right<float(x)||left>float(x+w))continue;
                left=std::max(left,float(x));right=std::min(right,float(x+w));
                const auto colour=region.customName=="TG-BASS-SUB-004-EXP"
                    ?juce::Colour(0xffdb9cff):juce::Colour(0xff78d8c0);
                g.setColour(colour.withAlpha(.12f));g.fillRoundedRectangle(left,24.f,std::max(1.f,right-left),float(std::max(8,wh-8)),3.f);
                g.setColour(colour.withAlpha(.8f));g.drawRoundedRectangle(left,24.f,std::max(1.f,right-left),float(std::max(8,wh-8)),3.f,1.f);
            }
            if(isolated&&hits&&separation&&separation->valid){
                float half=22+wh*.5f,amp=wh*.45f;
                for(size_t i=0;i<hits->size();++i){
                    auto& h=(*hits)[i];if((h.deleted||removed(h.instrument))&&!originalView)continue;
                    if(showSelected&&filter!=I::All&&!groove::instrumentMatches(filter,h.instrument))continue;
                    int slot=groove::sourceSlotFor(*separation,h);auto reg=groove::eventRegion(h);
                    if(slot<0||!reg.valid(n)||separation->stems[size_t(slot)].empty())continue;
                    const auto& stem=separation->stems[size_t(slot)];int dest=originalView?h.sample:endPos(int(i)),delta=dest-h.sample;
                    auto col=instrumentColour(h.instrument);bool focused=int(i)==selected||int(i)==hovered||(filter!=I::All&&groove::instrumentMatches(filter,h.instrument));
                    if(h.muted||(monitor!=I::All&&monitor!=h.instrument))col=col.withAlpha(.25f);
                    for(int wrap:{-n,0,n}){
                        float l=xpos(reg.begin+delta+wrap),rr=xpos(reg.end+delta+wrap);
                        if(rr<x||l>x+w)continue;l=std::max(l,float(x));rr=std::min(rr,float(x+w));
                        if(focused){g.setColour(col.withAlpha(.12f));g.fillRect(l,22.f,std::max(1.f,rr-l),float(wh));g.setColour(col);g.drawRoundedRectangle(l,23.f,std::max(1.f,rr-l),float(wh-2),3.f,1.f);}
                        g.setColour(col.withAlpha(.88f));
                        for(int px=int(std::ceil(l));px<int(rr);++px){
                            int lo=std::max(reg.begin,int(sampleAt(float(px)))-delta-wrap),hi=std::min(reg.end,int(sampleAt(float(px+1)))-delta-wrap+1);
                            float mn=0,mx=0;for(auto& c:stem)for(int j=lo;j<hi;++j){float v=c[j]*groove::eventRegionWeight(reg,j)*h.gain;mn=std::min(mn,v);mx=std::max(mx,v);}
                            g.drawVerticalLine(px,half-std::min(1.f,mx)*amp,half-std::max(-1.f,mn)*amp);
                        }
                        if(focused&&rr-l>3){g.setColour(col);g.setFont(11.f);int labelWidth=std::min(w,std::max(70,int(displayName(h).length())*7+12));int lx=std::clamp(int(l)+2,x,x+w-labelWidth);g.drawFittedText(displayName(h),lx,24,labelWidth,16,juce::Justification::centredLeft,1);if(int(i)==hovered&&rr-l>80){g.setColour(muted);g.drawText(juce::String((reg.end-reg.begin)*1000./sr,1)+" ms",lx,41,std::max(72,labelWidth),14,juce::Justification::centredLeft);}}
                    }
                    if(focused&&dest!=h.sample&&visible(xpos(h.sample))){g.setColour(muted.withAlpha(.55f));g.drawVerticalLine(int(xpos(h.sample)),22.f,float(22+wh));}
                }
            }
        }
        g.setColour(juce::Colour(0xff52605c));g.drawHorizontalLine(22+wh,float(x),float(x+w));
        g.drawHorizontalLine(lt,0.f,float(getWidth()));
        for(size_t row=0;row<lanes.size();++row){
            I inst=lanes[row];int y=lt+int(row)*lh,cy=y+lh/2;
            auto col=instrumentColour(inst);bool off=removed(inst);bool supported=!isolated||(hits&&std::any_of(hits->begin(),hits->end(),[&](const auto& h){return h.instrument==inst&&groove::eventRegion(h).valid(n);}))||(separation&&groove::supportsInstrument(*separation,inst));
            g.setColour(off?juce::Colour(0xff30292e):juce::Colour(0xff232c2b));g.fillRoundedRectangle(3.f,float(y+1),float(x-9),float(lh-2),3.f);
            if(off){g.setColour(juce::Colour(0xff30292e).withAlpha(.50f));g.fillRect(x,y,w,lh);}
            g.setColour(col);g.fillEllipse(9.f,float(cy-3.5f),7,7);
            g.setFont(juce::FontOptions(float(std::min(13,lh-2))));
            g.setColour(off||!supported?muted:ink);
            g.drawFittedText(laneName(inst),22,y,x-102,lh,juce::Justification::centredLeft,1);
            if(filter==inst){g.setColour(lime.withAlpha(.22f));g.fillRect(3,y+1,x-9,lh-2);}
            auto control=[&](int pos,const juce::String& text,bool on){
                auto b=juce::Rectangle<int>(x-pos,y+3,23,std::max(12,lh-6));g.setColour(on?lime:juce::Colour(0xff303a38));g.fillRoundedRectangle(b.toFloat(),3);
                g.setColour(on?bg:muted);g.setFont(11.f);g.drawText(text,b,juce::Justification::centred);
            };
            control(79,"S",monitor==inst);control(52,"M",monitorMute&&(*monitorMute)[size_t(inst)]);control(25,off?"R":"X",off);
            g.setColour(juce::Colour(0xff3a4542));g.drawHorizontalLine(y,float(x),float(x+w));
            auto drawHit=[&](int p,int dest,bool sel,const groove::Hit* hit=nullptr){
                const auto reg=hit?groove::eventRegion(*hit):groove::EventRegion{};
                float a=xpos(p),b=xpos(dest);
                if(reg.valid(n)&&!off){
                    g.setColour(col.withAlpha(monitor!=I::All&&monitor!=inst?.25f:1.f));
                    int delta=dest-p;
                    // The wrap continuation remains the same selectable hit.
                    for(int wrap:{-n,0,n}){
                        float l=xpos(reg.begin+delta+wrap),r=xpos(reg.end+delta+wrap);
                        if(r<float(x)||l>float(x+w))continue;
                        l=std::max(l,float(x));r=std::min(r,float(x+w));
                        float ht=manualEditor?24.f:12.f;
                        auto box=juce::Rectangle<float>(l,cy-ht*.5f,std::max(1.f,r-l),ht);
                        g.setColour(col.withAlpha(monitor!=I::All&&monitor!=inst?.25f:1.f));
                        g.fillRoundedRectangle(box,2);
                        if(sel){g.setColour(ink);g.drawRoundedRectangle(box,2,1.3f);g.setColour(col);}
                        if(separation&&separation->valid){
                            for(size_t k=0;k<groove::modelClasses.size();++k)if(int(k)==groove::sourceSlotFor(*separation,*hit)&&separation->supported[k]){
                                const auto& stem=separation->stems[k];if(stem.empty())break;g.setColour(bg.withAlpha(.65f));
                                for(int px=int(std::ceil(l));px<int(r);px+=2){
                                    int lo=std::max(reg.begin,int(sampleAt(float(px)))-delta-wrap),hi=std::min(reg.end,int(sampleAt(float(px+2)))-delta-wrap+1);
                                    float v=0;for(int j=lo;j<hi;++j)v=std::max(v,std::abs(stem[0][j])*groove::eventRegionWeight(reg,j));
                                    float amp=std::min(ht*.42f,1.f+v*ht*.8f);g.drawVerticalLine(px,cy-amp,cy+amp);
                                }break;
                            }
                        }
                    }
                    if(visible(b)){g.setColour(bg);g.drawVerticalLine(int(b),cy-7.f,cy+7.f);}
                    if(visible(a)&&p!=dest){g.setColour(muted);g.drawVerticalLine(int(a),cy-5.f,cy+5.f);}
                    return;
                }
                if(!visible(a)&&!visible(b))return;
                a=juce::jlimit(float(x),float(x+w),a);b=juce::jlimit(float(x),float(x+w),b);
                g.setColour(muted.withAlpha(.65f));g.drawVerticalLine(int(a),cy-5.f,cy+5.f);
                g.setColour(col.withAlpha(off||(monitor!=I::All&&monitor!=inst)?.25f:1.f));
                if(off){g.drawEllipse(a-3,cy-5.f,6,10,1.f);g.drawLine(a-4,cy+5.f,a+4,cy-5.f,1.f);}
                else{g.drawLine(a,float(cy),b,float(cy),1.5f);g.fillRoundedRectangle(b-2.7f,cy-5.f,7.f,10.f,2);}
                if(sel){g.setColour(ink);g.drawEllipse(b-6,cy-7.f,12,14,1.2f);}
            };
            if(hits)for(size_t i=0;i<hits->size();++i){
                auto& h=(*hits)[i];
                if(laneOf(h.instrument)==inst&&!dedicatedNear(h)&&!h.deleted){drawHit(h.sample,endPos(int(i)),int(i)==selected,&h);if(h.gridProtected){float xx=xpos(endPos(int(i)));if(visible(xx)){g.setColour(muted);g.drawRect(int(xx)+2,cy-9,5,5);}}}
            }
            if(drums)for(auto& e:drums->events)if(laneOf(e.instrument)==inst)drawHit(e.sample,e.sample,false);
        }
        if(dragged>=0&&dragged<int(hits->size())){
            auto c=advice.interaction==groove::Interaction::Conflicting?juce::Colour(0xffed8275):advice.interaction==groove::Interaction::Nearby||advice.limited?juce::Colour(0xffe6b16e):lime;
            float xx=xpos(endPos(dragged));if(visible(xx)){g.setColour(c);g.drawVerticalLine(int(xx),20.f,float(graphBottom));
            g.setFont(11.f);auto msg=advice.phaseRisk?"Check phase":advice.limited?"Coherence limit":advice.layered?"Layering":advice.interaction==groove::Interaction::Nearby?"Check overlap":"Destination";g.drawText(msg,std::clamp(int(xx)+5,x,x+w-110),3,110,16,juce::Justification::centredLeft);}
        }
        if(playing){float px=xpos(int(playFraction*len()));if(visible(px)){g.setColour(lime);g.drawVerticalLine(int(px),0.f,float(graphBottom));}}
    if(hits&&lanes.size()==5){g.setColour(muted.withAlpha(.5f));g.fillRoundedRectangle(float(getWidth()-5),float(lt+std::min(laneScroll,12)*4),4.f,28.f,2);}
    }
    double regionGrabOffset(const groove::Hit& h,int dest,double point)const{
        auto reg=groove::eventRegion(h);double d=point-dest;
        if(reg.valid(len())){
            for(int wrap:{0,-len(),len()})if(point>=reg.begin+dest-h.sample+wrap&&point<reg.end+dest-h.sample+wrap)return d;
        }
        return 0.; // selecting a marker outside its region retains old anchor behaviour
    }
    int nearest(float x,int row=-1)const{
        if(!hits||!hasAudio()||x<plotX())return -1;int best=-1;float distance=13;
        const auto lanes=activeLanes();double point=sampleAt(x);
        // Prefer actual region body in a lane; in an overlap, choose the
        // nearest attack. Waveform clicks remain onset-marker selection.
        if(row<0||(row>=0&&row<int(lanes.size()))){
            double bestAttack=1e30;
            for(size_t i=0;i<hits->size();++i){
                auto& h=(*hits)[i];if(h.deleted||(!originalView&&removed(h.instrument))||(row>=0&&laneOf(h.instrument)!=lanes[size_t(row)]))continue;
                auto reg=groove::eventRegion(h);if(!reg.valid(len()))continue;
                int dest=endPos(int(i)),delta=dest-h.sample;
                for(int wrap:{0,-len(),len()})if(point>=reg.begin+delta+wrap&&point<reg.end+delta+wrap){
                    double dist=std::abs(point-dest-wrap)/(1.+4.*h.attackRms*10.);if(row<0&&filter!=I::All&&h.instrument==filter)dist-=len();if(dist<bestAttack){bestAttack=dist;best=int(i);}
                }
            }
            if(best>=0)return best;
        }
        for(size_t i=0;i<hits->size();++i){
            if(row>=0&&(row>=int(lanes.size())||laneOf((*hits)[i].instrument)!=lanes[size_t(row)]))continue;
            if((*hits)[i].deleted||!visible(xpos(endPos(int(i)))))continue;
            float diff=std::abs(x-xpos(endPos(int(i))));if(diff<distance){distance=diff;best=int(i);}
        }
        return best;
    }
    void showMarkerMenu(int i){
        if(!hits||i<0||i>=int(hits->size()))return;
        const auto& h=(*hits)[size_t(i)];
        juce::PopupMenu menu;menu.addSectionHeader("Transient instrument");
        for(auto inst:laneTypes){menu.addItem(100+int(inst),laneName(inst),true,laneOf(h.instrument)==inst);}
        menu.addSeparator();menu.addItem(1,h.locked||h.gridProtected?"Unlock transient":"Lock transient");if(groove::eventRegion(h).valid(len()))menu.addItem(2,"Delete hit");else if(!groove::eventRegion(h).valid(len()))menu.addItem(2,"Delete marker (not audio)");
        if(groove::eventRegion(h).valid(len())){menu.addItem(3,"Duplicate hit");menu.addItem(4,"Reset hit");}
        auto safe=juce::Component::SafePointer<Wave>(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),[safe,i](int result){
            if(!safe||!safe->hits||i<0||i>=int(safe->hits->size())||result==0)return;
            if(result==1&&safe->lockHit)safe->lockHit(i);
            else if(result==2&&groove::eventRegion(safe->hits->at(size_t(i))).valid(safe->len())&&safe->deleteHit)safe->deleteHit(i);
            else if(result==2&&safe->remove){safe->selected=-1;safe->remove(i);}
            else if(result==3&&safe->duplicate)safe->duplicate(i);
            else if(result==4&&safe->resetHit)safe->resetHit(i);
            else if(result>=100&&safe->changeInstrument)safe->changeInstrument(i,I(result-100));
            if(safe->onSelection)safe->onSelection();
        });
    }
    void mouseDown(const juce::MouseEvent& e)override{
        if(!hasAudio())return;auto lanes=activeLanes();
        int row=e.y>=laneTop()?(e.y-laneTop())/laneHeight():-1;
        dragged=-1;wasExternal=false;
        if(e.x<plotX()){
            if(row>=0&&row<int(lanes.size())){
                auto inst=lanes[size_t(row)];
                if(chooseLane)chooseLane(inst);
                if(e.x>=plotX()-25&&toggleGroup)toggleGroup(inst);
                else if(e.x>=plotX()-52&&muteLane)muteLane(inst);
                else if(e.x>=plotX()-79&&soloLane)soloLane(inst);
            }return;
        }
        selected=nearest(e.position.x,row);dragged=selected;didDuplicate=false;advice={};dragOrigin=selected>=0?endPos(selected):0;grabOffset=selected>=0?regionGrabOffset((*hits)[size_t(selected)],endPos(selected),sampleAt(e.position.x)):0.;
        if(e.mods.isShiftDown()&&add&&!manualEditor&&!isolated){add(juce::jlimit(0,len()-1,int(sampleAt(e.position.x))),row>=0&&row<int(lanes.size())?lanes[size_t(row)]:filter);return;}
        if(selected>=0&&chooseLane)chooseLane((*hits)[size_t(selected)].instrument);
        if(selected>=0&&beginEdit&&!e.mods.isPopupMenu())beginEdit();
        if(onSelection)onSelection();
        if(e.mods.isPopupMenu()&&selected>=0){showMarkerMenu(selected);return;}
        if(selected<0&&row<0&&seek)seek(std::clamp(sampleAt(e.position.x)/len(),0.,1.));
        repaint();
    }
    void mouseDrag(const juce::MouseEvent& e)override{
        if((!freeMode&&!manualEditor&&!isolated)||dragged<0||!hits||dragged>=int(hits->size())||!hasAudio()||!move||e.mods.isPopupMenu()||wasExternal)return;
        if(isolated&&externalDrag&&externalDrag(dragged,e)){wasExternal=true;return;}
        if(e.mods.isAltDown()&&!didDuplicate&&duplicateDrag){int d=duplicateDrag(dragged);if(d>=0){dragged=selected=d;didDuplicate=true;}}
        double desired=sampleAt(e.position.x)-grabOffset;
        if(settings&&snap&&!smartMove&&!e.mods.isShiftDown()){double unit=sr*60/settings->bpm/std::max(1,settings->divisions);desired=std::round(desired/unit)*unit;}
        desired=std::clamp(desired,0.,double(len()-1));
        if(settings){context.rebuild(*hits,targets?*targets:std::vector<int>{},len(),sr,settings->bpm,settings->divisions);
            advice=context.suggest(size_t(dragged),int(std::lround(desired)),dragOrigin,*hits,separation,smartMove&&!e.mods.isShiftDown(),settings->gridLock);desired=advice.sample;}
        move(dragged,1000*(desired-(*hits)[size_t(dragged)].sample)/sr);repaint();
    }
    void mouseUp(const juce::MouseEvent& e)override{if(changed&&!wasExternal&&!e.mods.isPopupMenu()&&e.getDistanceFromDragStart()>2&&(freeMode||manualEditor||isolated))changed();dragged=-1;repaint();}
    void mouseDoubleClick(const juce::MouseEvent& e)override{int row=e.y>=laneTop()?(e.y-laneTop())/laneHeight():-1;int i=nearest(e.position.x,row);if(i>=0&&lockHit)lockHit(i);}
    void mouseMove(const juce::MouseEvent& e)override{int row=e.y>=laneTop()?(e.y-laneTop())/laneHeight():-1;int h=nearest(e.position.x,row);if(h!=hovered){hovered=h;repaint();}}
    void mouseExit(const juce::MouseEvent&)override{hovered=-1;repaint();}
    void mouseWheelMove(const juce::MouseEvent& e,const juce::MouseWheelDetails& w)override{
        if(navigate&&(e.mods.isCommandDown()||e.mods.isCtrlDown())){
            double z=std::clamp(zoom*std::pow(2.,2.*w.deltaY),.5,32.);double p=sampleAt(e.position.x),v=len()/z;
            navigate(z,std::clamp((p-(e.x-plotX())*v/plotW())/std::max(1.,len()-v),0.,1.));return;
        }
        if(navigate&&(e.mods.isShiftDown()||std::abs(w.deltaX)>std::abs(w.deltaY))){navigate(zoom,std::clamp(pan-(w.deltaX!=0?w.deltaX:w.deltaY)*.18,0.,1.));return;}
        laneScroll=std::clamp(laneScroll+(w.deltaY<0?1:-1),0,std::max(0,int(laneTypes.size())-1));repaint();
    }

};
class PatternView09 final:public juce::Component {
public:
    groove::RhythmPattern* pattern=nullptr;
    std::function<void()> before,changed;
    int selected=-1;double zoom=1,pan=0;bool snap=true,playing=false;double playFraction=0;const groove::Audio* generated=nullptr;const groove::Audio* oneShot=nullptr;
    double visibleBeats()const{return pattern?pattern->beats/std::max(1.,zoom):4.;}
    double firstBeat()const{return pattern?std::max(0.,pattern->beats-visibleBeats())*pan:0.;}
    double x(double b)const{return 15+(b-firstBeat())/std::max(.01,visibleBeats())*std::max(1,getWidth()-30);}
    double beatAt(float x0)const{return std::clamp(firstBeat()+(x0-15)/std::max(1,getWidth()-30)*visibleBeats(),0.,std::max(0.,pattern->beats-.001));}
    int nearest(float px)const{if(!pattern)return -1;int best=-1;double distance=14;for(size_t i=0;i<pattern->hits.size();++i){double d=std::abs(px-x(pattern->hits[i].beat));if(d<distance){distance=d;best=int(i);}}return best;}
    void paint(juce::Graphics& g)override{
        g.fillAll(panel);g.setColour(muted);g.setFont(13.f);
        g.drawText("SOURCE ONE-SHOT",14,8,getWidth()-28,22,juce::Justification::centredLeft);
        auto draw=[&](const groove::Audio* a,int left,int top,int width,int ht,juce::Colour clr){
            if(!a||a->empty()||a->front().empty()||width<=0)return;g.setColour(clr);
            const auto& c=a->front();for(int j=0;j<width;++j){int lo=int(int64_t(j)*c.size()/width),hi=std::min(int(c.size()),std::max(lo+1,int(int64_t(j+1)*c.size()/width)));float v=0;for(int z=lo;z<hi;++z)v=std::max(v,std::abs(c[z]));g.drawVerticalLine(left+j,top+ht*.5f-v*ht*.43f,top+ht*.5f+v*ht*.43f);}
        };
        draw(oneShot,15,32,getWidth()-30,75,juce::Colour(0xffe6b67a));
        if(!pattern){g.drawText("Select a mode and build a pattern",getLocalBounds(),juce::Justification::centred);return;}
        int top=std::max(160,getHeight()*2/3),bottom=getHeight()-42;
        draw(generated,15,150,getWidth()-30,std::max(30,top-160),juce::Colour(0xffe6b67a));
        for(int j=0;j<=int(pattern->beats*4);++j){float px=float(x(j/4.));if(px<15||px>getWidth()-15)continue;g.setColour(j%16==0?muted.withAlpha(.7f):j%4==0?muted.withAlpha(.4f):muted.withAlpha(.16f));g.drawVerticalLine(int(px),140,bottom);if(j%4==0){g.setColour(muted);g.drawText(juce::String(j/16+1)+"."+juce::String(j%16/4+1),int(px)+4,118,40,17,juce::Justification::centredLeft);}}
        for(size_t i=0;i<pattern->hits.size();++i){auto& h=pattern->hits[i];float px=float(x(h.beat));if(px<15||px>getWidth()-15)continue;float y=bottom-(bottom-top)*h.gain;g.setColour(h.locked?juce::Colour(0xffffb574):int(i)==selected?juce::Colours::white:lime);g.drawLine(px,float(bottom),px,y,2);g.fillEllipse(px-5,y-5,10,10);g.setColour(muted);if(h.locked)g.drawText("L",int(px)-8,int(y)-23,16,16,juce::Justification::centred);}
        if(playing){float px=float(x(playFraction*pattern->beats));g.setColour(lime);g.drawVerticalLine(int(px),140,float(bottom));}
        g.setColour(muted);g.drawText(juce::String(int(pattern->hits.size()))+" events | "+juce::String(pattern->beats,1)+" beats",14,bottom+13,getWidth()-28,22,juce::Justification::centredLeft);
    }
    void mouseDown(const juce::MouseEvent& e)override{if(!pattern)return;selected=nearest(e.position.x);if(e.mods.isShiftDown()){if(before)before();pattern->hits.push_back({beatAt(e.position.x),.75f,false,-1});selected=-1;if(changed)changed();}else if(e.mods.isPopupMenu()&&selected>=0&&!pattern->hits[size_t(selected)].locked){if(before)before();pattern->hits.erase(pattern->hits.begin()+selected);selected=-1;if(changed)changed();}else if(selected>=0&&before)before();repaint();}
    void mouseDrag(const juce::MouseEvent& e)override{if(!pattern||selected<0||selected>=int(pattern->hits.size()))return;auto& h=pattern->hits[size_t(selected)];if(h.locked)return;if(e.mods.isAltDown()||e.y>=getHeight()*2/3)h.gain=std::clamp(float(getHeight()-42-e.position.y)/std::max(1,getHeight()-42-std::max(160,getHeight()*2/3)),.05f,1.f);else h.beat=snap?std::min(pattern->beats-.001,std::round(beatAt(e.position.x)*4)/4):beatAt(e.position.x);repaint();}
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
    tgstate::EditorSessionSync sessionSync;
    tgstate::EditorSessionSync::Token hydratedRevision;
    tgstate::EditorSessionSync::Token workerToken;
    std::uint64_t editCounter=0;
    tgstate::Bytes persistedWave;
    bool suppressPersistence=false;
    juce::AudioFormatManager formats;
    juce::LookAndFeel_V4 style;
    juce::TextButton load{"LOAD LOOP"},play{"PREVIEW"},stop{"STOP"},reset{"RESET"},save{"EXPORT WAV"},original{"ORIGINAL"},loadRef{"DROP REFERENCE"},clear{"CLEAR LOOP"},restoreAll{"RESTORE ALL"};
    DragButton drag;
    juce::ComboBox mode,profile,preset,grid,applyTo;
    juce::Slider bpm,swing,intensity,human,sense,refBpm,zoomControl,panControl;
    juce::TextButton fit{"FIT"};
    juce::TextButton grooveTab{"GROOVE"},reTab{"RE-GROOVE"},generateTab{"GENERATE"},buildPattern{"GENERATE PATTERN"},undoPattern{"UNDO"},redoPattern{"REDO"},muteBtn{"MUTE"};
    juce::ToggleButton bassSubMute{"MUTE BASS/SUB"};
    DragButton extractBtn;juce::TextButton deepBtn{"DEEP REMOVE"},precisionBtn{"PRECISION"},cleanOthersBtn{"CLEAN OTHERS"},fullMix{"FULL MIX"},showSelectedBtn{"SHOW SELECTED"},snapBtn{"SNAP"},freeBtn{"FREE"},duplicateBtn{"DUPLICATE HIT"},deleteBtn{"DELETE HIT"},resetHitBtn{"RESET HIT"},transferBtn{"TRANSFER PATTERN"};
    juce::Slider hitGain;juce::Label selectedInfo,monitorInfo,hostInfo,hitName;
    juce::ComboBox viewChoice,reclassChoice;
    juce::TextButton smartMoveBtn{"SMART MOVE"},hitSoloBtn{"SOLO HIT"},hitMuteBtn{"MUTE HIT"};
    juce::ToggleButton hostSync{"HOST SYNC"};
    uint64_t soloHitId=0,nextEventId=0x8000000000000000ULL;
    double lastOutputTempo=128.;
    mutable double lastHostTempo=0.;
    void rememberEditorPreferences(){proc.savePreferences(wave.viewMode,wave.smartMove?1:wave.snap?0:2,hostSync.getToggleState());}
    double hostTempo()const{
        const double current=proc.getHostTempo();
        if(std::isfinite(current)&&current>=60.&&current<=200.)lastHostTempo=current;
        return lastHostTempo;
    }
    double outputTempo()const{const double host=hostTempo();return hostSync.getToggleState()&&host>0?host:bpm.getValue();}
    bool hasEditable(I inst)const{return groove::supportsInstrument(neural,inst)||std::any_of(hits.begin(),hits.end(),[&](const auto& h){return h.instrument==inst&&groove::eventRegion(h).valid(source.empty()?0:int(source[0].size()));});}
    void applyBassSubMute(groove::Audio& audio)const{
        if(!bassSubMute.getToggleState()||source.empty()||audio.empty())return;
        std::vector<groove::BassSubRegion> regions;
        regions.reserve(bassSubMarkers.size());
        for(const auto& marker:bassSubMarkers){
            if(marker.regionBegin>=0&&marker.regionEnd>marker.regionBegin)
                regions.push_back({marker.regionBegin,marker.regionEnd,
                    marker.customName=="TG-BASS-SUB-004-EXP"});
        }
        groove::muteBassSubRegions(audio,regions,source.front().size(),sr);
    }
    void pushManual(){manualUndo.push_back(hits);if(manualUndo.size()>48)manualUndo.erase(manualUndo.begin());manualRedo.clear();}
    bool validSelection()const{return wave.selected>=0&&wave.selected<int(hits.size())&&!source.empty()&&groove::eventRegion(hits[size_t(wave.selected)]).valid(int(source[0].size()));}
    int activeTab=0;bool snapEdit=true;I monitorSolo=I::All;
    std::array<bool,size_t(I::Count)> monitorMuted{};
    std::vector<std::vector<groove::Hit>> manualUndo,manualRedo;
    std::vector<groove::Hit> bassSubMarkers;
    double dragBeforeMs=0;juce::Rectangle<int> previewWaveArea;
    Processor::Position playback;
    struct TabState{
        groove::Audio source,rendered;tgstate::Bytes sourceWave;groove::DrumAnalysis drums;groove::NeuralSeparation neural;
        std::vector<groove::Hit> hits,alternate,bassSub;std::vector<int> dest;groove::Settings settings;
        groove::RhythmPattern rhythm,base;std::vector<groove::Audio> shots;
        std::vector<groove::RhythmPattern> undo,redo;std::vector<std::vector<groove::Hit>> manualUndo,manualRedo;
        bool initialized=false,isolated=false,pattern=false,manual=false,allow=true;
        bool sourcePreview=false,delta=false,showSelected=false,snap=true,smartMove=false;
        double sr=48000,bpm=128,swing=58,intensity=85,glue=0,remove=100,zoom=1,pan=0;
        int selected=1,waveSelected=-1,laneScroll=0,viewMode=-1,profileId=1;
        int preset=2;
        bool protect=true;I monitorSolo=I::All;std::uint64_t soloHitId=0;
        juce::String stem="Loop",filename="No sample loaded";I manualInstrument=I::All;
        std::optional<tgstate::SavedTab> persisted;
    };
    std::array<TabState,3> tabs;

    juce::ComboBox patternMode,patternClass,patternBars,patternStyle;juce::TextButton sourceAudition{"PLAY SOURCE"};juce::Rectangle<int> removalPreviewArea;
    juce::Slider density,complexity,grooveAmount,removeAmount,mixerGain,glue;
    juce::ToggleButton protect{"PROTECT OTHERS"},delta{"DELTA LISTEN"},quarterSidechain{"1/4 SIDECHAIN"};
    juce::Label creativeInfo,glueInfo,glueLabel,levelLabel,removeLabel; PatternView09 patternView;
    groove::RhythmPattern rhythm,manualBase;std::vector<groove::RhythmPattern> undoHistory,redoHistory;
    std::vector<groove::Audio> shots;bool creativeTab=false,patternActive=false,manualPattern=false;
    I manualInstrument=I::All;uint32_t patternSeed=42;float grDb=0,peakDb=0;
    juce::ToggleButton smart{"ISOLATED EDIT (BETA)"};
    juce::ToggleButton kick{"GRID LOCK"},removeKick{"REMOVE KICK"},removeClap{"REMOVE CLAP"},loopPreview{"LOOP PREVIEW"};
    juce::Label fileName,info,refInfo,markerInfo,outputInfo;
    Wave wave;
    juce::Rectangle<int> mapArea,outputArea;
    std::unique_ptr<juce::FileChooser> chooser;
    groove::Audio source,rendered,referenceAudio;
    groove::NeuralSeparation referenceNeural;
    groove::DrumAnalysis drumAnalysis;
    groove::NeuralSeparation neural;
    struct AnalysisJob {
        std::atomic<int> stage{0},progress{0};
        std::atomic<bool> done{false},cancel{false},failed{false};
        bool reference=false,allowKick=false;
        std::vector<groove::Hit> hits;
        std::vector<groove::Hit> bassSubMarkers;
        groove::DrumAnalysis drums;
        groove::NeuralSeparation separated;
    };
    std::shared_ptr<AnalysisJob> job;
    std::thread worker;
    bool busy()const{return bool(job);}
    static std::uint32_t markerFlags(const groove::Hit& hit,bool isolated){
        using namespace tgstate::MarkerFlags;
        return (hit.locked?Locked:0u)|(hit.instrumentManual?InstrumentManual:0u)|
               (hit.gridProtected?GridProtected:0u)|(hit.manualUnlock?ManualUnlock:0u)|
               (hit.deleted?Deleted:0u)|(hit.duplicate?Duplicate:0u)|
               (hit.intrinsicGridLock?IntrinsicGridLock:0u)|(hit.muted?Muted:0u)|
               (hit.manualPosition?ManualPosition:0u)|(isolated?IsolatedOrigin:0u);
    }
    bool encodeAudioWave(const groove::Audio& audio,tgstate::Bytes& encoded)const{
        if(audio.empty()||audio.size()>8||audio.front().empty())return false;
        const auto frames=audio.front().size();
        for(const auto& channel:audio)if(channel.size()!=frames)return false;
        if(frames>(tgstate::MaxWave-44)/(audio.size()*3))return false;
        juce::AudioBuffer<float> buffer(int(audio.size()),int(frames));
        for(int c=0;c<buffer.getNumChannels();++c){
            for(float sample:audio[size_t(c)])if(!std::isfinite(sample))return false;
            buffer.copyFrom(c,0,audio[size_t(c)].data(),buffer.getNumSamples());
        }
        juce::MemoryBlock memory;
        auto stream=std::make_unique<juce::MemoryOutputStream>(memory,false);
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatWriter> writer(
            wav.createWriterFor(stream.get(),sr,unsigned(audio.size()),24,{},0));
        if(!writer)return false;
        stream.release();
        if(!writer->writeFromAudioSampleBuffer(buffer,0,buffer.getNumSamples()))return false;
        writer.reset();
        if(memory.getSize()>tgstate::MaxWave)return false;
        tgstate::Bytes result(memory.getSize());
        if(!result.empty())std::memcpy(result.data(),memory.getData(),result.size());
        tgstate::WaveInfo decodedInfo;
        if(!tgstate::waveInfo(result.data(),result.size(),decodedInfo)||decodedInfo.frames!=frames||
           decodedInfo.channels!=audio.size())return false;
        encoded.swap(result);
        return true;
    }
    static std::string jsonString(const std::string& value){
        const auto text=juce::String::fromUTF8(value.data(),int(value.size()));
        return juce::JSON::toString(juce::var(text),true).toStdString();
    }
    static std::string jsonNumber(double value){
        std::ostringstream stream;
        stream.imbue(std::locale::classic());
        stream<<std::setprecision(17)<<value;
        return stream.str();
    }
    bool ensureEventIds(){
        std::set<std::uint64_t> ids;
        auto assign=[&](std::vector<groove::Hit>& list){
            for(auto& hit:list){
                if(hit.eventId&&ids.insert(hit.eventId).second)continue;
                while(!nextEventId||ids.count(nextEventId)){
                    if(nextEventId==std::numeric_limits<std::uint64_t>::max())return false;
                    ++nextEventId;
                }
                hit.eventId=nextEventId;
                ids.insert(nextEventId);
                if(nextEventId==std::numeric_limits<std::uint64_t>::max())return false;
                ++nextEventId;
            }
            return true;
        };
        if(!assign(hits)||!assign(alternateHits)||!assign(bassSubMarkers))return false;
        for(auto& tab:tabs){
            ids.clear();
            if(!assign(tab.hits)||!assign(tab.alternate)||!assign(tab.bassSub))return false;
        }
        return true;
    }
    static void appendHitJson(std::ostringstream& json,const groove::Hit& hit,bool isolated){
        json<<"{\"id\":"<<hit.eventId
            <<",\"isolatedOrigin\":"<<(isolated?"true":"false")
            <<",\"manualMs\":"<<jsonNumber(hit.manualMs)
            <<",\"gain\":"<<jsonNumber(hit.gain)
            <<",\"locked\":"<<(hit.locked?"true":"false")
            <<",\"deleted\":"<<(hit.deleted?"true":"false")
            <<",\"muted\":"<<(hit.muted?"true":"false")
            <<",\"customName\":"<<jsonString(hit.customName)
            <<",\"regionBegin\":"<<hit.regionBegin
            <<",\"regionEnd\":"<<hit.regionEnd
            <<",\"regionFadeIn\":"<<hit.regionFadeIn
            <<",\"regionFadeOut\":"<<hit.regionFadeOut
            <<",\"sourceSlot\":"<<hit.sourceSlot<<'}';
    }
    bool buildSessionJson(std::string& sessionJson,const std::vector<tgstate::Marker>& markers,
                          const tgstate::Bytes& audioWave,std::uint64_t counter)const{
        const bool empty=source.empty();
        tgstate::WaveInfo waveInfo;
        if(empty){
            if(!audioWave.empty()||!hits.empty()||!alternateHits.empty()||!bassSubMarkers.empty())return false;
        }else if(!tgstate::waveInfo(audioWave.data(),audioWave.size(),waveInfo)||
                 waveInfo.channels!=source.size()||waveInfo.frames!=source.front().size())return false;

        std::ostringstream json;
        json.imbue(std::locale::classic());
        json<<"{\"emptySession\":"<<(empty?"true":"false")
            <<",\"editCounter\":"<<counter
            <<",\"activeTab\":"<<activeTab
            <<",\"isolationActive\":"<<(isolationActive?"true":"false")
            <<",\"quarterNoteSidechain\":"<<(settings.quarterNoteSidechain?"true":"false")
            <<",\"bassSubMuted\":"<<(bassSubMute.getToggleState()?"true":"false");
        json<<",\"editorTabs\":[";
        for(int tab=0;tab<2;++tab){
            if(tab)json<<',';
            const auto& saved=tabs[size_t(tab)];
            const bool active=activeTab==tab;
            const bool seedFromActive=!active&&!saved.initialized;
            const double tabBpm=active?bpm.getValue():seedFromActive?bpm.getValue():saved.bpm;
            const double tabSwing=active?swing.getValue():seedFromActive?swing.getValue():saved.swing;
            const double tabIntensity=active?intensity.getValue():seedFromActive?intensity.getValue():saved.intensity;
            const int tabPreset=active?std::max(0,preset.getSelectedId()-1):seedFromActive?std::max(0,preset.getSelectedId()-1):saved.preset;
            const int tabView=active?wave.viewMode:seedFromActive?wave.viewMode:saved.viewMode;
            const double tabZoom=active?zoomControl.getValue():seedFromActive?zoomControl.getValue():saved.zoom;
            const double tabPan=active?panControl.getValue():seedFromActive?panControl.getValue():saved.pan;
            const int tabProfile=active?profile.getSelectedId():seedFromActive?profile.getSelectedId():saved.profileId;
            const int tabSelected=active?applyTo.getSelectedId():seedFromActive?applyTo.getSelectedId():saved.selected;
            const int tabWaveSelected=active?wave.selected:seedFromActive?wave.selected:saved.waveSelected;
            const int tabLaneScroll=active?wave.laneScroll:seedFromActive?wave.laneScroll:saved.laneScroll;
            const bool tabIsolated=active?isolationActive:seedFromActive?isolationActive:saved.isolated;
            const bool tabShowSelected=active?wave.showSelected:seedFromActive?wave.showSelected:saved.showSelected;
            const bool tabSnap=active?snapEdit:seedFromActive?snapEdit:saved.snap;
            const bool tabSmartMove=active?wave.smartMove:seedFromActive?wave.smartMove:saved.smartMove;
            const bool tabSourcePreview=active?sourcePreview:seedFromActive?sourcePreview:saved.sourcePreview;
            const bool tabDelta=active?delta.getToggleState():seedFromActive?delta.getToggleState():saved.delta;
            json<<"{\"bpm\":"<<jsonNumber(tabBpm)
                <<",\"swing\":"<<jsonNumber(tabSwing)
                <<",\"intensity\":"<<jsonNumber(tabIntensity)
                <<",\"preset\":"<<tabPreset
                <<",\"viewMode\":"<<tabView
                <<",\"zoom\":"<<jsonNumber(tabZoom)
                <<",\"pan\":"<<jsonNumber(tabPan)
                <<",\"profile\":"<<tabProfile
                <<",\"selected\":"<<tabSelected
                <<",\"waveSelected\":"<<tabWaveSelected
                <<",\"laneScroll\":"<<tabLaneScroll
                <<",\"isolated\":"<<(tabIsolated?"true":"false")
                <<",\"showSelected\":"<<(tabShowSelected?"true":"false")
                <<",\"snap\":"<<(tabSnap?"true":"false")
                <<",\"smartMove\":"<<(tabSmartMove?"true":"false")
                <<",\"sourcePreview\":"<<(tabSourcePreview?"true":"false")
                <<",\"delta\":"<<(tabDelta?"true":"false")<<'}';
        }
        json<<']';
        if(!empty){
            json<<",\"sourceDisplayName\":"<<jsonString(stem.toStdString())
                <<",\"sourceSampleRate\":"<<waveInfo.rate
                <<",\"sourceFrameCount\":"<<waveInfo.frames;
        }
        json<<",\"hits\":[";
        bool first=true;
        auto appendHits=[&](const std::vector<groove::Hit>& list,bool isolated){
            for(const auto& hit:list){
                if(!first)json<<',';
                first=false;
                appendHitJson(json,hit,isolated);
            }
        };
        if(!empty){
            appendHits(hits,isolationActive);
            appendHits(alternateHits,!isolationActive);
            appendHits(bassSubMarkers,false);
        }
        json<<"]}";
        sessionJson=json.str();
        if(sessionJson.empty()||sessionJson.size()>tgstate::MaxSession)return false;
        tgstate::SessionJsonFields fields;
        return tgstate::validateSessionJson(sessionJson,!empty,
                   empty?0:waveInfo.rate,empty?0:waveInfo.frames,fields)&&
               tgstate::validateHitMarkerOrigins(fields,markers);
    }
    bool buildSavedTab(const TabState& tab,tgstate::State& state,std::uint64_t counter)const{
        if(tab.source.empty()||tab.sourceWave.empty())return false;
        tgstate::WaveInfo waveInfo;
        if(!tgstate::waveInfo(tab.sourceWave.data(),tab.sourceWave.size(),waveInfo)||
           waveInfo.channels!=tab.source.size()||waveInfo.frames!=tab.source.front().size())return false;
        std::uint64_t decoded=0;
        if(!tgstate::audioSize(waveInfo.channels,waveInfo.frames,decoded))return false;
        for(const auto& audio:tab.neural.stems){
            if(audio.empty())continue;
            std::uint64_t bytes=0;
            if(audio.size()!=waveInfo.channels||audio.front().size()!=waveInfo.frames||
               !tgstate::audioSize(std::uint32_t(audio.size()),waveInfo.frames,bytes)||
               bytes>tgstate::MaxState-decoded)return false;
            decoded+=bytes;
        }
        state.wave=tab.sourceWave;
        std::ostringstream json;
        json.imbue(std::locale::classic());
        json<<"{\"emptySession\":false,\"editCounter\":"<<counter
            <<",\"isolationActive\":"<<(tab.isolated?"true":"false")
            <<",\"quarterNoteSidechain\":"<<(tab.settings.quarterNoteSidechain?"true":"false")
            <<",\"sourceDisplayName\":"<<jsonString(tab.stem.toStdString())
            <<",\"sourceSampleRate\":"<<waveInfo.rate
            <<",\"sourceFrameCount\":"<<waveInfo.frames<<",\"hits\":[";
        bool first=true;
        auto append=[&](const std::vector<groove::Hit>& list,bool isolated){
            for(const auto& hit:list){
                if(hit.sample<0||std::uint64_t(hit.sample)>=waveInfo.frames||
                   !std::isfinite(hit.confidence)||!std::isfinite(hit.gain)||hit.gain<0||
                   !std::isfinite(hit.manualMs)||std::abs(hit.manualMs)>30000)return false;
                tgstate::Marker marker;
                marker.id=hit.eventId;marker.frame=std::uint64_t(hit.sample);
                marker.instrument=std::uint32_t(hit.instrument);
                marker.velocity=hit.gain;marker.confidence=hit.confidence;
                marker.flags=markerFlags(hit,isolated);state.markers.push_back(marker);
                if(!first)json<<',';
                first=false;
                appendHitJson(json,hit,isolated);
            }
            return true;
        };
        if(!append(tab.hits,tab.isolated)||!append(tab.alternate,!tab.isolated)||!append(tab.bassSub,false))return false;
        json<<"]}";state.sessionJson=json.str();
        for(size_t slot=0;slot<tab.neural.stems.size();++slot){
            const auto& audio=tab.neural.stems[slot];
            if(audio.empty())continue;
            if(audio.size()!=waveInfo.channels||audio.front().size()!=waveInfo.frames)return false;
            tgstate::Stem saved;
            saved.id=slot;saved.instrument=tgstate::modelSlotMapping(slot,tab.neural.grouped).instrument;
            saved.flags=(tab.neural.supported[slot]?tgstate::StemFlags::Supported:0u)|
                (tab.neural.grouped?tgstate::StemFlags::Grouped:0u)|
                (tab.neural.adaptive?tgstate::StemFlags::Adaptive:0u);
            saved.channels=std::uint32_t(audio.size());saved.frames=waveInfo.frames;
            for(const auto& channel:audio){
                if(channel.size()!=waveInfo.frames)return false;
                saved.planar.insert(saved.planar.end(),channel.begin(),channel.end());
            }
            state.stems.push_back(std::move(saved));
        }
        tgstate::SessionJsonFields fields;
        return tgstate::validateSessionJson(state.sessionJson,true,waveInfo.rate,waveInfo.frames,fields)&&
               tgstate::validateHitMarkerOrigins(fields,state.markers);
    }
    bool buildSessionState(tgstate::State& state){
        if(editCounter==std::numeric_limits<std::uint64_t>::max())return false;
        if(!ensureEventIds())return false;
        state.preferences.view=static_cast<std::uint32_t>(std::clamp(proc.preferredView(),0,2));
        state.preferences.move=static_cast<std::uint32_t>(std::clamp(proc.preferredMove(),0,2));
        state.preferences.sync=proc.preferredSync();
        state.legacyOnly=false;
        state.wave=source.empty()?tgstate::Bytes{}:persistedWave;
        state.markers.clear();
        state.stems.clear();
        if(!source.empty()){
            if(state.wave.empty()||state.wave.size()>tgstate::MaxWave)return false;
            tgstate::WaveInfo waveInfo;
            std::uint64_t decoded=0;
            if(!tgstate::waveInfo(state.wave.data(),state.wave.size(),waveInfo)||
               !tgstate::audioSize(waveInfo.channels,waveInfo.frames,decoded))return false;
            size_t stemCount=0;
            for(const auto& audio:neural.stems){
                if(audio.empty())continue;
                if(++stemCount>tgstate::MaxStems||audio.size()>8||
                   audio.front().size()!=waveInfo.frames)return false;
                std::uint64_t bytes=0;
                if(!tgstate::audioSize(static_cast<std::uint32_t>(audio.size()),waveInfo.frames,bytes)||
                   bytes>tgstate::MaxState-decoded)return false;
                decoded+=bytes;
            }
            auto appendMarkers=[&](const std::vector<groove::Hit>& list,bool isolated){
                for(const auto& hit:list){
                    if(hit.sample<0||size_t(hit.sample)>=source.front().size()||
                       !std::isfinite(hit.confidence)||!std::isfinite(hit.gain)||
                       hit.gain<0||!std::isfinite(hit.manualMs)||std::abs(hit.manualMs)>30000)return false;
                    tgstate::Marker marker;
                    marker.id=hit.eventId;marker.frame=static_cast<std::uint64_t>(hit.sample);
                    marker.instrument=static_cast<std::uint32_t>(hit.instrument);
                    marker.velocity=hit.gain;marker.confidence=hit.confidence;
                    marker.flags=markerFlags(hit,isolated);
                    state.markers.push_back(marker);
                }
                return true;
            };
            if(!appendMarkers(hits,isolationActive)||
               !appendMarkers(alternateHits,!isolationActive)||
               !appendMarkers(bassSubMarkers,false))return false;
            for(size_t slot=0;slot<neural.stems.size();++slot){
                const auto& audio=neural.stems[slot];
                if(audio.empty())continue;
                if(audio.size()>8||audio.front().size()!=source.front().size())return false;
                tgstate::Stem stemState;
                stemState.id=slot;
                stemState.instrument=tgstate::modelSlotMapping(slot,neural.grouped).instrument;
                stemState.flags=(neural.supported[slot]?tgstate::StemFlags::Supported:0u)|
                    (neural.grouped?tgstate::StemFlags::Grouped:0u)|
                    (neural.adaptive?tgstate::StemFlags::Adaptive:0u);
                stemState.channels=static_cast<std::uint32_t>(audio.size());
                stemState.frames=audio.front().size();
                for(const auto& channel:audio){
                    if(channel.size()!=stemState.frames)return false;
                    stemState.planar.insert(stemState.planar.end(),channel.begin(),channel.end());
                }
                state.stems.push_back(std::move(stemState));
            }
        }
        if(!buildSessionJson(state.sessionJson,state.markers,state.wave,editCounter+1))return false;
        const tgstate::Bytes* previousWave=nullptr;
        for(int index=0;index<2;++index){
            auto& tab=tabs[size_t(index)];
            if(index==activeTab||tab.source.empty())continue;
            const std::uint32_t reference=!state.wave.empty()&&tab.sourceWave==state.wave?1:
                previousWave&&tab.sourceWave==*previousWave?2:0;
            // Inactive tab content is immutable until it becomes active again.
            if(!tab.persisted||tab.persisted->waveRef!=reference){
                tgstate::State child;
                if(!buildSavedTab(tab,child,editCounter+1))return false;
                tgstate::SavedTab saved;saved.index=std::uint32_t(index);saved.waveRef=reference;
                if(!tgstate::serialize(child,saved.data,reference!=0))return false;
                tab.persisted=std::move(saved);
            }
            state.tabs.push_back(*tab.persisted);
            previousWave=&tab.sourceWave;
        }
        return true;
    }
    bool matchesPublishedSession(const tgstate::State& state)const{
        if(state.legacyOnly||
           state.preferences.view!=static_cast<std::uint32_t>(std::clamp(proc.preferredView(),0,2))||
           state.preferences.move!=static_cast<std::uint32_t>(std::clamp(proc.preferredMove(),0,2))||
           state.preferences.sync!=proc.preferredSync())return false;
        size_t markerIndex=0;
        auto matches=[&](const std::vector<groove::Hit>& list,bool isolated){
            for(const auto& hit:list){
                if(markerIndex>=state.markers.size()||hit.sample<0)return false;
                const auto& marker=state.markers[markerIndex++];
                if(marker.id!=hit.eventId||marker.frame!=std::uint64_t(hit.sample)||
                   marker.instrument!=std::uint32_t(hit.instrument)||marker.velocity!=hit.gain||
                   marker.confidence!=hit.confidence||marker.flags!=markerFlags(hit,isolated))return false;
            }
            return true;
        };
        if(!source.empty()&&(!matches(hits,isolationActive)||!matches(alternateHits,!isolationActive)||
                            !matches(bassSubMarkers,false)))return false;
        if(markerIndex!=state.markers.size())return false;
        std::string sessionJson;
        if(!buildSessionJson(sessionJson,state.markers,state.wave,editCounter)||sessionJson!=state.sessionJson||
           state.wave!=persistedWave)return false;
        size_t stemIndex=0;
        for(size_t slot=0;slot<neural.stems.size();++slot){
            const auto& audio=neural.stems[slot];
            if(audio.empty())continue;
            if(stemIndex>=state.stems.size())return false;
            const auto& saved=state.stems[stemIndex++];
            if(saved.id!=slot||saved.instrument!=tgstate::modelSlotMapping(slot,neural.grouped).instrument||
               saved.channels!=audio.size()||saved.frames!=audio.front().size()||
               saved.planar.size()!=saved.frames*saved.channels||
               saved.flags!=((neural.supported[slot]?tgstate::StemFlags::Supported:0u)|
                   (neural.grouped?tgstate::StemFlags::Grouped:0u)|
                   (neural.adaptive?tgstate::StemFlags::Adaptive:0u)))return false;
            size_t offset=0;
            for(const auto& channel:audio){
                if(channel.size()!=saved.frames||
                   std::memcmp(channel.data(),saved.planar.data()+offset,channel.size()*sizeof(float))!=0)return false;
                offset+=channel.size();
            }
        }
        if(stemIndex!=state.stems.size())return false;
        size_t tabIndex=0;
        const tgstate::Bytes* previousWave=nullptr;
        for(int index=0;index<2;++index){
            const auto& tab=tabs[size_t(index)];
            if(index==activeTab||tab.source.empty())continue;
            if(tabIndex>=state.tabs.size()||!tab.persisted)return false;
            const auto& saved=state.tabs[tabIndex++];
            const std::uint32_t reference=!state.wave.empty()&&tab.sourceWave==state.wave?1:
                previousWave&&tab.sourceWave==*previousWave?2:0;
            if(saved.index!=std::uint32_t(index)||saved.waveRef!=reference||
               tab.persisted->waveRef!=reference||saved.data!=tab.persisted->data)return false;
            previousWave=&tab.sourceWave;
        }
        if(tabIndex!=state.tabs.size())return false;
        return true;
    }
    void publishSessionEdit(const tgstate::EditorSessionSync::Token* expectedOverride=nullptr){
        if(suppressPersistence)return;
        const auto expected=expectedOverride?*expectedOverride:hydratedRevision;
        if(!sessionSync.isCurrent(expected)){
            hydratedRevision={};
            if(!hydrateSession())info.setText("Session changed externally; reload the loop to continue",juce::dontSendNotification);
            return;
        }
        const auto captured=sessionSync.captureForHydration();
        if(!captured.state||captured.revision!=expected){
            hydratedRevision={};
            if(!hydrateSession())info.setText("Session changed externally; reload the loop to continue",juce::dontSendNotification);
            return;
        }
        // Monitor-only refreshes must not rebuild and validate all persisted audio.
        // Worker results still publish even when their snapshot happens to match.
        if(!expectedOverride&&ensureEventIds()&&matchesPublishedSession(*captured.state)){
            if(!sessionSync.isCurrent(expected)&&!hydrateSession())
                info.setText("Session changed externally; reload the loop to continue",juce::dontSendNotification);
            return;
        }
        tgstate::State candidate;
        if(!buildSessionState(candidate)){
            info.setText("Session could not be saved: invalid or oversized audio/edit data",juce::dontSendNotification);
            return;
        }
        tgstate::EditorSessionSync::Token published;
        const auto status=expectedOverride?
            sessionSync.acceptWorkerResult(std::move(candidate),expected,&published):
            sessionSync.commitEdit(std::move(candidate),expected,&published);
        if(status==tgstate::EditorSessionSync::Status::ok){
            ++editCounter;
            hydratedRevision=std::move(published);
            return;
        }
        if(status==tgstate::EditorSessionSync::Status::staleRevision){
            hydratedRevision={};
            if(!hydrateSession())info.setText("Session changed externally; reload the loop to continue",juce::dontSendNotification);
            return;
        }
        info.setText("Session persistence failed ("+juce::String(int(status))+")",juce::dontSendNotification);
    }
    void refreshAndPublish(bool audioToo=true){
        const bool wasSuppressed=suppressPersistence;
        suppressPersistence=true;
        refresh(audioToo);
        suppressPersistence=wasSuppressed;
        publishSessionEdit();
    }
    bool restoreSavedTab(const tgstate::State& state,TabState& tab,std::uint64_t& nextId){
        tgstate::WaveInfo waveInfo;
        tgstate::SessionJsonFields fields;
        if(!tgstate::waveInfo(state.wave.data(),state.wave.size(),waveInfo)||
           !tgstate::validateSessionJson(state.sessionJson,true,waveInfo.rate,waveInfo.frames,fields)||
           !tgstate::validateHitMarkerOrigins(fields,state.markers))return false;
        auto stream=std::make_unique<juce::MemoryInputStream>(state.wave.data(),state.wave.size(),false);
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(std::move(stream)));
        if(!reader||reader->lengthInSamples!=static_cast<juce::int64>(waveInfo.frames)||
           reader->sampleRate!=waveInfo.rate||reader->numChannels!=waveInfo.channels)return false;
        const int frames=int(waveInfo.frames),channels=int(waveInfo.channels);
        juce::AudioBuffer<float> buffer(channels,frames);
        if(!reader->read(&buffer,0,frames,0,true,true))return false;
        tab.source.resize(size_t(channels));
        for(int channel=0;channel<channels;++channel){
            const auto* samples=buffer.getReadPointer(channel);
            tab.source[size_t(channel)].assign(samples,samples+frames);
            for(float sample:tab.source[size_t(channel)])if(!std::isfinite(sample))return false;
        }
        for(const auto& saved:state.stems){
            if(!tgstate::validStemSlot(saved.id)||saved.frames!=waveInfo.frames||
               saved.channels!=waveInfo.channels||saved.planar.size()!=saved.frames*saved.channels)return false;
            const size_t slot=size_t(saved.id);
            const bool grouped=(saved.flags&tgstate::StemFlags::Grouped)!=0;
            if(saved.instrument!=tgstate::modelSlotMapping(slot,grouped).instrument)return false;
            tab.neural.grouped|=grouped;
            tab.neural.adaptive|=(saved.flags&tgstate::StemFlags::Adaptive)!=0;
            tab.neural.supported[slot]=(saved.flags&tgstate::StemFlags::Supported)!=0;
            auto& audio=tab.neural.stems[slot];audio.resize(saved.channels);
            for(size_t channel=0;channel<audio.size();++channel)
                audio[channel].assign(saved.planar.begin()+channel*saved.frames,saved.planar.begin()+(channel+1)*saved.frames);
        }
        tab.neural.valid=!state.stems.empty();
        std::map<std::uint64_t,const tgstate::HitJsonFields*> metadata;
        for(const auto& hit:fields.hits)if(hit.id)metadata.emplace(*hit.id,&hit);
        std::vector<groove::Hit> original,isolated;
        for(const auto& marker:state.markers){
            if(marker.frame>=waveInfo.frames)return false;
            groove::Hit hit;
            hit.eventId=marker.id;hit.sample=int(marker.frame);hit.instrument=I(tgstate::instrumentId(marker.instrument));
            hit.confidence=marker.confidence;hit.instrumentConfidence=marker.confidence;
            using namespace tgstate::MarkerFlags;
            hit.locked=(marker.flags&Locked)!=0;hit.instrumentManual=(marker.flags&InstrumentManual)!=0;
            hit.gridProtected=(marker.flags&GridProtected)!=0;hit.manualUnlock=(marker.flags&ManualUnlock)!=0;
            hit.deleted=(marker.flags&Deleted)!=0;hit.duplicate=(marker.flags&Duplicate)!=0;
            hit.intrinsicGridLock=(marker.flags&IntrinsicGridLock)!=0;hit.muted=(marker.flags&Muted)!=0;
            hit.manualPosition=(marker.flags&ManualPosition)!=0;
            auto found=metadata.find(marker.id);
            if(found!=metadata.end()){
                const auto& value=*found->second;
                hit.manualMs=value.manualMs;hit.locked|=value.locked;hit.deleted|=value.deleted;hit.muted|=value.muted;
                hit.gain=float(value.gain);hit.customName=value.customName;hit.regionBegin=value.regionBegin;
                hit.regionEnd=value.regionEnd;hit.regionFadeIn=value.regionFadeIn;
                hit.regionFadeOut=value.regionFadeOut;hit.sourceSlot=value.sourceSlot;
            }
            if(hit.customName=="TG-BASS-SUB-003-A"||hit.customName=="TG-BASS-SUB-004-EXP"){
                if(hit.regionBegin<0||hit.regionEnd<=hit.regionBegin||std::uint64_t(hit.regionEnd)>waveInfo.frames)return false;
                tab.bassSub.push_back(std::move(hit));continue;
            }
            if(marker.id>=nextId&&marker.id<std::numeric_limits<std::uint64_t>::max())nextId=marker.id+1;
            if(marker.flags&IsolatedOrigin){
                isolated.push_back(hit);
                if(hit.sourceSlot>=0&&hit.sourceSlot<15)tab.neural.hits[size_t(hit.sourceSlot)].push_back(hit);
            }else original.push_back(hit);
        }
        tab.isolated=fields.isolationActive.value_or(false)&&tab.neural.valid;
        tab.hits=tab.isolated?std::move(isolated):std::move(original);
        tab.alternate=tab.isolated?std::move(original):std::move(isolated);
        tab.settings.quarterNoteSidechain=fields.quarterNoteSidechain.value_or(false);
        tab.sourceWave=state.wave;tab.sr=waveInfo.rate;
        tab.stem=juce::String::fromUTF8(fields.sourceDisplayName.c_str());tab.filename=tab.stem;
        tab.allow=groove::supportsInstrument(tab.neural,I::Kick);tab.initialized=true;
        return true;
    }
    bool hydrateSession(){
        const auto capture=sessionSync.captureForHydration();
        if(!capture.state)return false;
        const auto& state=*capture.state;
        tgstate::SessionJsonFields fields;
        groove::Audio restoredSource;
        groove::NeuralSeparation restoredNeural;
        std::vector<groove::Hit> originalHits,isolated,restoredBassSubMarkers;
        double rate=48000;
        std::uint64_t restoredNextId=0x8000000000000000ULL;
        if(!state.legacyOnly){
            if(!tgstate::validateSessionJson(state.sessionJson,fields)||
               !tgstate::validateHitMarkerOrigins(fields,state.markers))return false;
            if(!fields.emptySession){
                auto stream=std::make_unique<juce::MemoryInputStream>(state.wave.data(),state.wave.size(),false);
                std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(std::move(stream)));
                if(!reader||reader->lengthInSamples!=static_cast<juce::int64>(fields.sourceFrameCount)||
                   reader->sampleRate!=fields.sourceSampleRate||reader->numChannels==0||reader->numChannels>8)return false;
                const int n=int(reader->lengthInSamples),ch=int(reader->numChannels);
                juce::AudioBuffer<float> buffer(ch,n);
                if(!reader->read(&buffer,0,n,0,true,true))return false;
                restoredSource.resize(size_t(ch));
                for(int c=0;c<ch;++c){
                    auto* samples=buffer.getReadPointer(c);
                    restoredSource[size_t(c)].assign(samples,samples+n);
                    for(float v:restoredSource[size_t(c)])if(!std::isfinite(v))return false;
                }
                rate=reader->sampleRate;
                for(const auto& st:state.stems){
                    if(!tgstate::validStemSlot(st.id)||st.frames!=fields.sourceFrameCount||
                       st.channels!=reader->numChannels||st.planar.size()!=st.frames*st.channels)return false;
                    const size_t k=size_t(st.id);
                    const bool grouped=(st.flags&tgstate::StemFlags::Grouped)!=0;
                    if(st.instrument!=tgstate::modelSlotMapping(k,grouped).instrument)return false;
                    restoredNeural.grouped|=grouped;
                    restoredNeural.adaptive|=(st.flags&tgstate::StemFlags::Adaptive)!=0;
                    restoredNeural.supported[k]=(st.flags&tgstate::StemFlags::Supported)!=0;
                    auto& audio=restoredNeural.stems[k];
                    audio.resize(st.channels);
                    for(size_t c=0;c<audio.size();++c)
                        audio[c].assign(st.planar.begin()+c*st.frames,st.planar.begin()+(c+1)*st.frames);
                }
                restoredNeural.valid=!state.stems.empty();
                std::map<std::uint64_t,const tgstate::HitJsonFields*> metadata;
                for(const auto& h:fields.hits)if(h.id)metadata.emplace(*h.id,&h);
                for(const auto& m:state.markers){
                    if(m.frame>=fields.sourceFrameCount)return false;
                    groove::Hit h;
                    h.eventId=m.id;h.sample=int(m.frame);h.instrument=I(tgstate::instrumentId(m.instrument));
                    h.confidence=m.confidence;h.instrumentConfidence=m.confidence;
                    using namespace tgstate::MarkerFlags;
                    h.locked=(m.flags&Locked)!=0;h.instrumentManual=(m.flags&InstrumentManual)!=0;
                    h.gridProtected=(m.flags&GridProtected)!=0;h.manualUnlock=(m.flags&ManualUnlock)!=0;
                    h.deleted=(m.flags&Deleted)!=0;h.duplicate=(m.flags&Duplicate)!=0;
                    h.intrinsicGridLock=(m.flags&IntrinsicGridLock)!=0;h.muted=(m.flags&Muted)!=0;
                    h.manualPosition=(m.flags&ManualPosition)!=0;
                    auto it=metadata.find(m.id);
                    if(it!=metadata.end()){
                        const auto& v=*it->second;
                        h.manualMs=v.manualMs;h.locked|=v.locked;h.deleted|=v.deleted;h.muted|=v.muted;
                        h.gain=float(v.gain);h.customName=v.customName;h.regionBegin=v.regionBegin;
                        h.regionEnd=v.regionEnd;h.regionFadeIn=v.regionFadeIn;h.regionFadeOut=v.regionFadeOut;h.sourceSlot=v.sourceSlot;
                    }
                    if(h.customName=="TG-BASS-SUB-003-A"||h.customName=="TG-BASS-SUB-004-EXP"){
                        if(h.regionBegin<0||h.regionEnd<=h.regionBegin||
                           size_t(h.regionEnd)>fields.sourceFrameCount)return false;
                        restoredBassSubMarkers.push_back(std::move(h));
                        continue;
                    }
                    if(m.id>=restoredNextId&&m.id<std::numeric_limits<std::uint64_t>::max())restoredNextId=m.id+1;
                    if(m.flags&IsolatedOrigin){
                        isolated.push_back(h);
                        if(h.sourceSlot>=0&&h.sourceSlot<15)restoredNeural.hits[size_t(h.sourceSlot)].push_back(h);
                    }else originalHits.push_back(h);
                }
                // Rebuild from the persisted per-slot events, never redetect or overwrite manual edits.
                auto rebuilt=groove::isolatedHits(restoredNeural);
                std::set<std::uint64_t> seen;
                for(const auto& h:rebuilt)seen.insert(h.eventId);
                for(const auto& h:isolated)if(seen.insert(h.eventId).second)rebuilt.push_back(h);
                isolated=std::move(rebuilt);
                std::stable_sort(isolated.begin(),isolated.end(),[](const auto& a,const auto& b){return a.sample<b.sample;});
            }
        }
        std::array<TabState,2> restoredTabs{};
        bool haveEditorTabs=false;
        const auto sessionValue=juce::JSON::parse(juce::String::fromUTF8(state.sessionJson.c_str()));
        if(const auto* root=sessionValue.getDynamicObject()){
            const auto tabValues=root->getProperty("editorTabs").getArray();
            if(tabValues&&tabValues->size()==2){
                auto readNumber=[](const juce::var& value,double fallback){
                    const double number=static_cast<double>(value);
                    return std::isfinite(number)?number:fallback;
                };
                for(size_t i=0;i<2;++i){
                    const auto* object=(*tabValues)[i].getDynamicObject();
                    if(!object)break;
                    auto& tab=restoredTabs[i];
                    tab.bpm=std::clamp(readNumber(object->getProperty("bpm"),128),60.0,200.0);
                    tab.swing=std::clamp(readNumber(object->getProperty("swing"),58),50.0,75.0);
                    tab.intensity=std::clamp(readNumber(object->getProperty("intensity"),85),0.0,100.0);
                    tab.preset=std::clamp(static_cast<int>(object->getProperty("preset")),0,8);
                    tab.viewMode=std::clamp(static_cast<int>(object->getProperty("viewMode")),0,2);
                    tab.zoom=std::clamp(readNumber(object->getProperty("zoom"),1),0.5,32.0);
                    tab.pan=std::clamp(readNumber(object->getProperty("pan"),0),0.0,1.0);
                    tab.profileId=std::clamp(static_cast<int>(object->getProperty("profile")),1,9);
                    tab.selected=std::clamp(static_cast<int>(object->getProperty("selected")),1,20);
                    tab.waveSelected=std::max(-1,static_cast<int>(object->getProperty("waveSelected")));
                    tab.laneScroll=std::max(0,static_cast<int>(object->getProperty("laneScroll")));
                    tab.isolated=static_cast<bool>(object->getProperty("isolated"));
                    tab.showSelected=static_cast<bool>(object->getProperty("showSelected"));
                    tab.snap=static_cast<bool>(object->getProperty("snap"));
                    tab.smartMove=static_cast<bool>(object->getProperty("smartMove"));
                    tab.sourcePreview=static_cast<bool>(object->getProperty("sourcePreview"));
                    tab.delta=static_cast<bool>(object->getProperty("delta"));
                    tab.initialized=true;
                }
                haveEditorTabs=restoredTabs[0].initialized&&restoredTabs[1].initialized;
            }
        }
        if(!state.tabs.empty()){
            std::array<tgstate::State,2> saved;
            std::array<bool,2> present{};
            if(!tgstate::decodeSavedTabs(state,saved,present))return false;
            const auto active=std::min(fields.activeTab.value_or(0),2u);
            for(size_t index=0;index<2;++index){
                if(!present[index])continue;
                if(index==active||!restoreSavedTab(saved[index],restoredTabs[index],restoredNextId))return false;
            }
            haveEditorTabs=true;
        }
        if(!sessionSync.isCurrent(capture.revision))return false;
        if(job)job->cancel=true;
        if(worker.joinable())worker.join();
        workerToken.reset();
        job.reset();
        if(!sessionSync.isCurrent(capture.revision))return false;
        proc.stop();
        tabs={};source.clear();rendered.clear();hits.clear();alternateHits.clear();bassSubMarkers.clear();dest.clear();
        neural={};drumAnalysis={};rhythm={};manualBase={};shots.clear();undoHistory.clear();redoHistory.clear();
        manualUndo.clear();manualRedo.clear();patternActive=false;manualPattern=false;isolationActive=false;
        patternView.pattern=nullptr;wave.selected=-1;soloHitId=0;monitorSolo=I::All;monitorMuted.fill(false);
        sourcePreview=false;original.setToggleState(false,juce::dontSendNotification);
        smart.setToggleState(false,juce::dontSendNotification);
        activeTab=int(std::min(fields.activeTab.value_or(0),2u));
        if(haveEditorTabs)for(size_t i=0;i<2;++i)tabs[i]=std::move(restoredTabs[i]);
        source=std::move(restoredSource);neural=std::move(restoredNeural);sr=rate;wave.sr=sr;
        persistedWave=state.wave;
        isolationActive=fields.isolationActive.value_or(false)&&neural.valid&&activeTab!=2;
        quarterSidechain.setToggleState(fields.quarterNoteSidechain.value_or(false),juce::dontSendNotification);
        settings.quarterNoteSidechain=fields.quarterNoteSidechain.value_or(false);
        bassSubMute.setToggleState(fields.bassSubMuted.value_or(false),juce::dontSendNotification);
        hits=isolationActive?std::move(isolated):std::move(originalHits);
        alternateHits=isolationActive?std::move(originalHits):std::move(isolated);
        bassSubMarkers=std::move(restoredBassSubMarkers);
        smart.setToggleState(isolationActive,juce::dontSendNotification);
        editCounter=fields.editCounter;nextEventId=restoredNextId;
        stem=source.empty()?"Loop":juce::String::fromUTF8(fields.sourceDisplayName.c_str());
        fileName.setText(source.empty()?juce::String("No sample loaded"):stem,juce::dontSendNotification);
        sourceMayHaveKick=groove::supportsInstrument(neural,I::Kick);
        for(auto* c:{static_cast<juce::Component*>(&mode),static_cast<juce::Component*>(&profile),static_cast<juce::Component*>(&applyTo),static_cast<juce::Component*>(&bpm),static_cast<juce::Component*>(&sense),static_cast<juce::Component*>(&reset),static_cast<juce::Component*>(&restoreAll),static_cast<juce::Component*>(&loadRef)})c->setEnabled(true);
        hydratedRevision=capture.revision;
        const bool wasSuppressed=suppressPersistence;
        suppressPersistence=true;
        setTab(activeTab);
        if(haveEditorTabs&&activeTab<2){
            const auto& tab=tabs[size_t(activeTab)];
            bpm.setValue(tab.bpm,juce::dontSendNotification);
            swing.setValue(tab.swing,juce::dontSendNotification);
            intensity.setValue(tab.intensity,juce::dontSendNotification);
            preset.setSelectedId(tab.preset+1,juce::dontSendNotification);
            wave.viewMode=tab.viewMode;viewChoice.setSelectedId(tab.viewMode+1,juce::dontSendNotification);
            zoomControl.setValue(tab.zoom,juce::sendNotificationSync);
            panControl.setValue(tab.pan,juce::sendNotificationSync);
            profile.setSelectedId(tab.profileId,juce::dontSendNotification);
            applyTo.setSelectedId(hasChoice(tab.selected)?tab.selected:1,juce::dontSendNotification);
            wave.selected=tab.waveSelected<int(hits.size())?tab.waveSelected:-1;wave.laneScroll=tab.laneScroll;
            isolationActive=tab.isolated&&neural.valid;
            smart.setToggleState(isolationActive,juce::dontSendNotification);
            wave.showSelected=tab.showSelected;showSelectedBtn.setToggleState(tab.showSelected,juce::dontSendNotification);
            snapEdit=tab.snap;wave.snap=tab.snap;wave.smartMove=tab.smartMove;
            snapBtn.setToggleState(tab.snap&&!tab.smartMove,juce::dontSendNotification);
            freeBtn.setToggleState(!tab.snap,juce::dontSendNotification);
            smartMoveBtn.setToggleState(tab.smartMove,juce::dontSendNotification);
            sourcePreview=tab.sourcePreview;original.setToggleState(tab.sourcePreview,juce::dontSendNotification);
            delta.setToggleState(tab.delta,juce::dontSendNotification);
            refresh();
        }
        suppressPersistence=wasSuppressed;
        return true;
    }
    void timerCallback()override{
        if(!sessionSync.isCurrent(hydratedRevision)){
            if(!hydrateSession())return;
        }
        auto wasRunning=playback.running;playback=proc.position();wave.playFraction=playback.fraction;wave.playing=playback.running;
        patternView.playFraction=playback.fraction;patternView.playing=playback.running;
        if(playback.running||wasRunning){wave.repaint();patternView.repaint();repaint(outputArea);}
        double ht=hostTempo();hostInfo.setText(ht>0?"HOST "+juce::String(ht,1)+"  | OUT "+juce::String(outputTempo(),1):"HOST —  | OUT "+juce::String(outputTempo(),1),juce::dontSendNotification);
        if(!job&&!source.empty()&&std::abs(outputTempo()-lastOutputTempo)>.05)refresh();
        if(!job)return;
        if(!job->done.load()){
            int stage=job->stage.load();
            juce::String status=stage==0?"Detecting transients...":stage==1?"Recognising instruments...":stage==2?"Checking kick / clap recurrence...":"Separating instruments...";
            if(stage==3)status+=" "+juce::String(job->progress.load())+"%";
            if(activeTab!=2&&!sourceMayHaveKick)status+=" | Kick excluded";
        info.setText(status,juce::dontSendNotification);
            return;
        }
        const auto completedToken=workerToken;
        if(worker.joinable())worker.join();
        workerToken.reset();
        if(!sessionSync.isCurrent(completedToken)){
            job.reset();
            if(!hydrateSession())info.setText("Session changed externally; analysis discarded",juce::dontSendNotification);
            return;
        }
        bool failed=job->failed.load();
        if(job->reference){
            referenceNeural=failed?groove::NeuralSeparation{}:std::move(job->separated);
            job.reset();
            const bool wasSuppressed=suppressPersistence;
            suppressPersistence=true;
            updateSettings(false);refresh();
            suppressPersistence=wasSuppressed;
            refInfo.setText(referenceName+(referenceNeural.valid?" | ready":" | analysis incomplete"),juce::dontSendNotification);
            return;
        }
        if(!failed){
            auto old=std::move(hits);bool wasIsolated=isolationActive;
            sourceMayHaveKick=job->allowKick;hits=std::move(job->hits);bassSubMarkers=std::move(job->bassSubMarkers);drumAnalysis=std::move(job->drums);neural=std::move(job->separated);
            alternateHits=groove::isolatedHits(neural);groove::markStructuralHits(alternateHits,sr,bpm.getValue());groove::markStructuralHits(hits,sr,bpm.getValue());
            auto& target=wasIsolated&&neural.valid?alternateHits:hits;
            for(auto& h:target){
                auto match=std::find_if(old.begin(),old.end(),[&](const auto& v){return v.instrument==h.instrument&&std::abs(v.sample-h.sample)<sr*.008;});
                if(match!=old.end()){h.manualMs=match->manualMs;h.locked=match->locked;h.manualUnlock=match->manualUnlock;}
            }
            isolationActive=false;wave.selected=-1;
            smart.setToggleState(neural.valid&&!alternateHits.empty(),juce::dontSendNotification);
        }
        job.reset();
        for(auto* c:{static_cast<juce::Component*>(&mode),static_cast<juce::Component*>(&profile),static_cast<juce::Component*>(&applyTo),static_cast<juce::Component*>(&bpm),static_cast<juce::Component*>(&sense),static_cast<juce::Component*>(&reset),static_cast<juce::Component*>(&restoreAll),static_cast<juce::Component*>(&loadRef)})c->setEnabled(true);
        const bool wasSuppressed=suppressPersistence;
        suppressPersistence=true;
        updateSettings(false);refresh();
        suppressPersistence=wasSuppressed;
        if(!failed)publishSessionEdit(&completedToken);
        if(failed)info.setText("Analysis incomplete — reload or try a shorter loop",juce::dontSendNotification);
    }
    void startAnalysis(){
        if(source.empty()||busy())return;
        if(persistedWave.empty()){
            info.setText("Analysis cannot be saved because the session WAV could not be encoded",juce::dontSendNotification);
            return;
        }
        job=std::make_shared<AnalysisJob>();auto work=job;
        auto audio=source;double rate=sr,tempo=bpm.getValue(),sensitivity=sense.getValue();
        const int detectionChoice=profile.getSelectedId();
        const auto detection=groove::Profile(detectionChoice>=8||detectionChoice>4?0:std::max(0,detectionChoice-1));
        const auto capture=sessionSync.captureForWorker();
        if(!capture.state||capture.revision!=hydratedRevision||!sessionSync.isCurrent(capture.revision)){
            job.reset();
            info.setText("Session changed before analysis started; reload the loop",juce::dontSendNotification);
            return;
        }
        workerToken=capture.revision;
        worker=std::thread([work,audio=std::move(audio),rate,tempo,sensitivity,detectionChoice,detection]() mutable {
            try{
                // Source ownership is explicit and applies only to the current
                // loop. No spectral separation or automatic purity assertion.
                if(detectionChoice==7){
                    work->allowKick=false;work->stage=1;
                    work->separated=groove::knownHandLoop(audio,rate,tempo,sensitivity);
                    work->hits=groove::isolatedHits(work->separated);
                    work->progress=100;work->failed=!work->separated.valid;work->done=true;
                    return;
                }
                if(detectionChoice==8||detectionChoice==9){
                    const auto regions=groove::detectBassSubRegions(audio,rate,detectionChoice==9);
                    for(const auto& region:regions){
                        groove::Hit marker;
                        marker.sample=region.begin;marker.regionBegin=region.begin;marker.regionEnd=region.end;
                        marker.instrument=I::Unknown;marker.confidence=1.f;marker.instrumentConfidence=1.f;
                        marker.customName=region.experimental?"TG-BASS-SUB-004-EXP":"TG-BASS-SUB-003-A";
                        work->bassSubMarkers.push_back(std::move(marker));
                    }
                }
                auto evidence=groove::analyseKickPresence099(audio,rate);
                const bool allow=detectionChoice==6?true:detectionChoice==5?false:evidence.valid&&evidence.allow;
                work->allowKick=allow;
                work->hits=groove::detect(audio,rate,detection,sensitivity);
                work->stage=1;
                if(!work->cancel)groove::classifyInstruments(audio,rate,work->hits,allow);
                work->stage=2;
                if(!work->cancel){work->drums=groove::analyseGridDrums(audio,rate,tempo,allow);groove::applyGridLabels(work->hits,work->drums,rate);}
                work->stage=3;
                // Keep memory bounded for very high-rate audio; dedicated DSP is still available.
                if(!work->cancel)work->separated=groove::separateAdaptive0102(audio,rate,[&](float f){work->progress=int(f*100);return !work->cancel.load();},allow,sensitivity,12);
#if GROOVE_EXPERIMENTAL_HANDDRUM097
                if(!work->cancel&&!work->separated.adaptive)work->separated=groove::groupHandDrumStems097(audio,rate,std::move(work->separated));
#elif GROOVE_EXPERIMENTAL_HANDDRUM096
                if(!work->cancel&&!work->separated.adaptive)work->separated=groove::groupHandDrumStems096(audio,rate,std::move(work->separated));
#endif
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
                    work->separated=groove::groupVisibleStems(audio,rate,tempo,std::move(work->separated));
                }
            }catch(...){work->failed=true;}
            work->done=true;
        });
        info.setText("Detecting transients...",juce::dontSendNotification);
        updateSettings(false);startTimer(40);
    }
    groove::GrooveMap referenceMap;
    double referenceSr=48000;
    juce::String referenceName;
    std::vector<groove::Hit> hits,alternateHits;
    bool isolationActive=false;
    bool knownHandModeApplied=false;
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
        t.divisions=grid.getSelectedId()==1?4:grid.getSelectedId()==2?2:8;t.freeMode=mode.getSelectedId()==3;t.referenceMode=false;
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
        else for(auto inst:groove::editingClasses)if(groove::instrumentMatches(timingSelection,inst))settings.stemTiming[size_t(inst)]=t;
        loadedTiming=t;
    }
    void displayTiming(I selected){
        auto t=settings.globalTiming;
        for(auto inst:groove::editingClasses)if(groove::instrumentMatches(selected,inst)&&selected!=I::All){
            auto& v=settings.stemTiming[size_t(inst)];if(v.enabled){t=v;break;}
        }
        swing.setValue(t.swing,juce::dontSendNotification);intensity.setValue(t.strength,juce::dontSendNotification);human.setValue(t.humanize,juce::dontSendNotification);
        grid.setSelectedId(t.divisions==4?1:t.divisions==2?2:3,juce::dontSendNotification);
        mode.setSelectedId(t.freeMode?3:t.preset==groove::Preset::TechHouseGroove?2:1,juce::dontSendNotification);
        preset.setSelectedId(int(t.preset)+1,juce::dontSendNotification);
        loadedTiming=captureTiming();timingSelection=selected;
    }
    void resetTimingState(){
        settings.stemTiming.fill(groove::StemTiming{});
        settings.globalTiming=captureTiming();loadedTiming=settings.globalTiming;
        timingSelection=I(std::max(0,applyTo.getSelectedId()-1));
    }
    bool hasChoice(int id)const{for(int j=0;j<applyTo.getNumItems();++j)if(applyTo.getItemId(j)==id)return true;return false;}
    void updateClasses(){
        int previous=applyTo.getSelectedId();applyTo.clear(juce::dontSendNotification);applyTo.addItem("All instruments",1);
        for(auto inst:laneTypes)if((std::any_of(hits.begin(),hits.end(),[&](const auto& h){return laneOf(h.instrument)==inst;})||(inst==I::Unknown&&groove::supportsInstrument(neural,inst)))&&hasEditable(inst))applyTo.addItem(laneName(inst),int(inst)+1);
        if(previous>0&&hasChoice(previous))applyTo.setSelectedId(previous,juce::dontSendNotification);else applyTo.setSelectedId(1,juce::dontSendNotification);
    }
    void selectLane(I inst){
        inst=laneOf(inst);if(hasChoice(int(inst)+1))applyTo.setSelectedId(int(inst)+1,juce::sendNotificationSync);
    }
    void setTab(int tab){
        if(busy()||tab<0||tab>2)return;
        if(tab!=activeTab){
            rememberTiming();proc.stop();const int previousTab=activeTab;auto& old=tabs[size_t(previousTab)];
            old.persisted.reset();
            old.initialized=true;
            old.source=std::move(source);old.sourceWave=std::move(persistedWave);
            old.rendered=std::move(rendered);old.drums=std::move(drumAnalysis);old.neural=std::move(neural);
            old.hits=std::move(hits);old.alternate=std::move(alternateHits);old.bassSub=std::move(bassSubMarkers);old.dest=std::move(dest);old.settings=settings;
            old.rhythm=std::move(rhythm);old.base=std::move(manualBase);old.shots=std::move(shots);old.undo=std::move(undoHistory);old.redo=std::move(redoHistory);
            old.manualUndo=std::move(manualUndo);old.manualRedo=std::move(manualRedo);
            old.isolated=isolationActive;old.pattern=patternActive;old.manual=manualPattern;old.allow=sourceMayHaveKick;old.sr=sr;old.bpm=bpm.getValue();old.swing=swing.getValue();old.intensity=intensity.getValue();old.preset=std::max(0,preset.getSelectedId()-1);old.stem=stem;old.filename=fileName.getText();old.manualInstrument=manualInstrument;old.glue=glue.getValue();old.remove=removeAmount.getValue();old.protect=protect.getToggleState();old.selected=applyTo.getSelectedId();old.zoom=zoomControl.getValue();old.pan=panControl.getValue();
            old.waveSelected=wave.selected;old.laneScroll=wave.laneScroll;old.viewMode=wave.viewMode;
            old.profileId=profile.getSelectedId();old.showSelected=wave.showSelected;
            old.snap=snapEdit;old.smartMove=wave.smartMove;old.sourcePreview=sourcePreview;
            old.delta=delta.getToggleState();old.monitorSolo=monitorSolo;old.soloHitId=soloHitId;
            auto& in=tabs[size_t(tab)];
            if(!in.initialized&&previousTab<2&&tab<2){
                in.rendered=old.rendered;in.drums=old.drums;in.neural=old.neural;
                in.hits=old.hits;in.alternate=old.alternate;in.bassSub=old.bassSub;in.dest=old.dest;in.settings=old.settings;
                in.isolated=old.isolated;in.allow=old.allow;in.sr=old.sr;in.bpm=old.bpm;
                in.swing=old.swing;in.intensity=old.intensity;in.preset=old.preset;
                in.source=old.source;in.sourceWave=old.sourceWave;
                in.stem=old.stem;in.filename=old.filename;in.glue=old.glue;in.remove=old.remove;
                in.protect=old.protect;in.selected=old.selected;in.initialized=true;
                in.zoom=old.zoom;in.pan=old.pan;in.waveSelected=old.waveSelected;
                in.laneScroll=old.laneScroll;in.viewMode=old.viewMode;in.profileId=old.profileId;
                in.showSelected=old.showSelected;in.snap=old.snap;in.smartMove=old.smartMove;
                in.sourcePreview=old.sourcePreview;in.delta=old.delta;
                in.monitorSolo=old.monitorSolo;in.soloHitId=old.soloHitId;
            }
            if(previousTab<2&&tab<2&&in.source.empty()&&!old.source.empty()){
                in.source=old.source;in.sourceWave=old.sourceWave;
                in.rendered=old.rendered;in.drums=old.drums;in.neural=old.neural;
                in.hits=old.hits;in.alternate=old.alternate;in.bassSub=old.bassSub;in.dest=old.dest;
            }
            const bool borrowSiblingSource=previousTab==2&&tab<2&&in.source.empty();
            if(borrowSiblingSource){
                const auto& sibling=tabs[size_t(tab==0?1:0)];
                source=sibling.source;persistedWave=sibling.sourceWave;sr=sibling.sr;stem=sibling.stem;fileName.setText(sibling.filename,juce::dontSendNotification);
                in.bassSub=sibling.bassSub;
            }else{source=std::move(in.source);persistedWave=std::move(in.sourceWave);}
            rendered=std::move(in.rendered);drumAnalysis=std::move(in.drums);neural=std::move(in.neural);
            hits=std::move(in.hits);alternateHits=std::move(in.alternate);bassSubMarkers=std::move(in.bassSub);dest=std::move(in.dest);settings=in.settings;
            rhythm=std::move(in.rhythm);manualBase=std::move(in.base);shots=std::move(in.shots);undoHistory=std::move(in.undo);redoHistory=std::move(in.redo);
            manualUndo=std::move(in.manualUndo);manualRedo=std::move(in.manualRedo);
            isolationActive=in.isolated;patternActive=in.pattern;manualPattern=in.manual;sourceMayHaveKick=in.allow;if(!borrowSiblingSource){sr=in.sr;stem=in.stem;fileName.setText(in.filename,juce::dontSendNotification);}manualInstrument=in.manualInstrument;
            activeTab=tab;bpm.setValue(in.bpm,juce::dontSendNotification);wave.sr=sr;
            wave.selected=in.waveSelected;wave.laneScroll=in.laneScroll;
            if(in.viewMode>=0){wave.viewMode=in.viewMode;viewChoice.setSelectedId(in.viewMode+1,juce::dontSendNotification);}
            profile.setSelectedId(in.profileId>0?in.profileId:1,juce::dontSendNotification);
            wave.showSelected=in.showSelected;showSelectedBtn.setToggleState(in.showSelected,juce::dontSendNotification);
            snapEdit=in.snap;wave.snap=in.snap;wave.smartMove=in.smartMove;
            snapBtn.setToggleState(in.snap&&!in.smartMove,juce::dontSendNotification);
            freeBtn.setToggleState(!in.snap,juce::dontSendNotification);
            smartMoveBtn.setToggleState(in.smartMove,juce::dontSendNotification);
            patternView.pattern=patternActive?&rhythm:nullptr;smart.setToggleState(isolationActive,juce::dontSendNotification);
            updateClasses();applyTo.setSelectedId(hasChoice(in.selected)?in.selected:1,juce::dontSendNotification);displayTiming(I(applyTo.getSelectedId()-1));swing.setValue(in.swing,juce::dontSendNotification);intensity.setValue(in.intensity,juce::dontSendNotification);preset.setSelectedId(in.preset+1,juce::dontSendNotification);glue.setValue(in.glue,juce::dontSendNotification);removeAmount.setValue(in.remove,juce::dontSendNotification);protect.setToggleState(in.protect,juce::dontSendNotification);zoomControl.setValue(in.zoom,juce::sendNotificationSync);panControl.setValue(in.pan,juce::sendNotificationSync);removeKick.setToggleState(settings.removeKick,juce::dontSendNotification);removeClap.setToggleState(settings.removeClap,juce::dontSendNotification);kick.setToggleState(settings.gridLock,juce::dontSendNotification);
            soloHitId=in.soloHitId;monitorSolo=in.monitorSolo;monitorMuted.fill(false);
            delta.setToggleState(in.delta,juce::dontSendNotification);
            sourcePreview=in.sourcePreview;original.setToggleState(sourcePreview,juce::dontSendNotification);
        }
        creativeTab=activeTab==2;bool re=activeTab==1,gr=activeTab==0;
        grooveTab.setToggleState(gr,juce::dontSendNotification);reTab.setToggleState(re,juce::dontSendNotification);generateTab.setToggleState(creativeTab,juce::dontSendNotification);
        wave.setVisible(!creativeTab);wave.manualEditor=re;patternView.setVisible(creativeTab);
        for(auto* c:std::array<juce::Component*,8>{&patternClass,&patternBars,&density,&complexity,&grooveAmount,&buildPattern,&patternStyle,&sourceAudition})c->setVisible(creativeTab);
        patternMode.setVisible(false);undoPattern.setVisible(true);redoPattern.setVisible(true);
        creativeInfo.setVisible(creativeTab);for(auto* c:std::array<juce::Component*,10>{&protect,&delta,&extractBtn,&mixerGain,&removeAmount,&levelLabel,&removeLabel,&deepBtn,&cleanOthersBtn,&quarterSidechain})c->setVisible(gr);
        muteBtn.setVisible(false);precisionBtn.setVisible(!creativeTab);deepBtn.setVisible(!creativeTab);protect.setVisible(!creativeTab);
        cleanOthersBtn.setVisible(gr);
        for(auto* c:std::array<juce::Component*,6>{&mode,&preset,&swing,&intensity,&human,&sense})c->setVisible(gr);
        profile.setVisible(!creativeTab);
        bassSubMute.setVisible(!creativeTab);
        grid.setVisible(!creativeTab);applyTo.setVisible(!creativeTab);loadRef.setVisible(creativeTab);refInfo.setVisible(creativeTab);refBpm.setVisible(creativeTab);transferBtn.setVisible(creativeTab);
        for(auto* b:{&snapBtn,&freeBtn,&smartMoveBtn,&duplicateBtn,&deleteBtn,&resetHitBtn,&hitSoloBtn,&hitMuteBtn})b->setVisible(!creativeTab);
        hitGain.setVisible(!creativeTab);selectedInfo.setVisible(!creativeTab);viewChoice.setVisible(!creativeTab);reclassChoice.setVisible(!creativeTab);hitName.setVisible(!creativeTab);
        kick.setVisible(!creativeTab);removeKick.setVisible(gr);removeClap.setVisible(gr);smart.setVisible(false);restoreAll.setVisible(gr);
        showSelectedBtn.setVisible(!creativeTab);fullMix.setVisible(!creativeTab);monitorInfo.setVisible(!creativeTab);glue.setVisible(gr);glueInfo.setVisible(gr);glueLabel.setVisible(gr);
        load.setButtonText(creativeTab?"LOAD ONE-SHOT":"LOAD LOOP");load.setTooltip(creativeTab?"Shift-click to opt into experimental isolated one-shot analysis":"Load a loop");buildPattern.setButtonText("GENERATE PATTERN");original.setVisible(!creativeTab);
        for(size_t i=0;i<labels.size();++i)labels[i]->setVisible(labelTargets[i]->isVisible()&&labelTargets[i]!=&hitGain);resized();refreshAndPublish();
    }
    void pushPattern(){if(!patternActive)return;undoHistory.push_back(rhythm);if(undoHistory.size()>60)undoHistory.erase(undoHistory.begin());redoHistory.clear();}
    void applyPatternUndo(bool redo){if(activeTab!=2){auto& a=redo?manualRedo:manualUndo;auto& b=redo?manualUndo:manualRedo;if(a.empty())return;b.push_back(hits);hits=a.back();a.pop_back();soloHitId=0;wave.selected=-1;refreshAndPublish();return;}auto& a=redo?redoHistory:undoHistory;auto& b=redo?undoHistory:redoHistory;if(a.empty())return;b.push_back(rhythm);rhythm=a.back();a.pop_back();refreshAndPublish();}
    I selectedPatternClass()const{return I(std::max(0,patternClass.getSelectedId()-1));}
    groove::Audio processCreative(){
        if(!patternActive||shots.empty())return {};
        auto newAudio=groove::renderPatternBank(shots,sr,outputTempo(),rhythm,manualPattern?int(source.front().size()):0);
        if(!manualPattern||newAudio.empty())return newAudio;
        auto local=settings;local.independentTiming=true;local.soloInstrument=I::All;local.manualEdit=false;for(auto& t:local.stemTiming)t.enabled=false;
        // Exact untouched other stems + residual; no global warp.
        local.globalTiming.strength=0;local.globalTiming.freeMode=false;for(auto& t:local.stemTiming){t.strength=0;t.freeMode=false;}
        bool same=rhythm.hits.size()==manualBase.hits.size()&&std::abs(rhythm.beats-manualBase.beats)<1.e-9;
        if(same)for(size_t k=0;k<rhythm.hits.size();++k)if(rhythm.hits[k].beat!=manualBase.hits[k].beat||rhythm.hits[k].gain!=manualBase.hits[k].gain||rhythm.hits[k].voice!=manualBase.hits[k].voice){same=false;break;}
        if(same)return groove::renderIsolated(source,neural,hits,sr,local);
        for(auto inst:groove::editingClasses)if(groove::instrumentMatches(manualInstrument,inst))local.stemGain[size_t(inst)]=0.f;
        auto originalOthers=groove::renderIsolated(source,neural,hits,sr,local);
        float gain=settings.stemGain[size_t(manualInstrument)];if(settings.removed[size_t(manualInstrument)]||(manualInstrument==I::Kick&&settings.removeKick)||(manualInstrument==I::Clap&&settings.removeClap))gain*=1.f-settings.removeAmount;for(size_t c=0;c<originalOthers.size();++c)for(size_t j=0;j<originalOthers[c].size()&&j<newAudio[std::min(c,newAudio.size()-1)].size();++j)originalOthers[c][j]+=gain*newAudio[std::min(c,newAudio.size()-1)][j];return originalOthers;
    }
    void makePattern(){
        if(busy()||source.empty()||activeTab!=2)return;
        if(source.front().size()>sr*2){creativeInfo.setText("Load a one-shot (max 2 seconds)",juce::dontSendNotification);return;}
        auto inst=selectedPatternClass();
        if(inst!=I::Shaker)inst=I::HandDrum;
        if(patternActive)pushPattern();
        rhythm=groove::generatePattern(inst,patternBars.getSelectedId(),density.getValue()/100.,complexity.getValue()/100.,grooveAmount.getValue()/100.,++patternSeed,{},std::max(0,patternStyle.getSelectedId()-1));
        shots={source};patternActive=true;manualPattern=false;manualInstrument=inst;patternView.pattern=&rhythm;zoomControl.setValue(1,juce::sendNotificationSync);panControl.setValue(0,juce::sendNotificationSync);
        creativeInfo.setText(laneName(inst)+" | "+juce::String(int(rhythm.hits.size()))+" hits | learned pattern"+(groove::patternPhaseRisk(source,sr,outputTempo(),rhythm)?" | check overlap phase":""),juce::dontSendNotification);refresh();
    }
    void applyReferencePattern(){
        if(activeTab!=2||source.empty()||referenceAudio.empty()||busy()||!referenceNeural.valid)return;
        auto inst=selectedPatternClass()==I::Shaker?I::Shaker:I::HandDrum;
        auto p=groove::transferPattern(referenceAudio,referenceSr,refBpm.getValue(),inst,&referenceNeural);
        if(p.beats>32){creativeInfo.setText("Reference must be 8 bars or shorter",juce::dontSendNotification);return;}
        if(p.hits.empty()){creativeInfo.setText("No reliable reference hits for this instrument",juce::dontSendNotification);return;}
        if(patternActive)pushPattern();
        rhythm=groove::fitPatternLength(p,patternBars.getSelectedId());shots={source};patternActive=true;manualPattern=false;manualInstrument=inst;patternView.pattern=&rhythm;
        zoomControl.setValue(1,juce::sendNotificationSync);panControl.setValue(0,juce::sendNotificationSync);
        refresh();creativeInfo.setText(laneName(inst)+" | "+juce::String(int(rhythm.hits.size()))+" reference hits"+(groove::patternPhaseRisk(source,sr,outputTempo(),rhythm)?" | check overlap phase":""),juce::dontSendNotification);
    }
    void updateSettings(bool publish=true){
        settings.bpm=bpm.getValue();settings.swing=swing.getValue();settings.strength=intensity.getValue();settings.humanize=human.getValue();
        settings.divisions=grid.getSelectedId()==1?4:grid.getSelectedId()==2?2:8;
        settings.freeMode=mode.getSelectedId()==3;settings.referenceMode=false;settings.manualEdit=activeTab==1;settings.gridLock=kick.getToggleState();
        settings.reference=referenceMap;settings.lockKicks=kick.getToggleState();settings.removeKick=removeKick.getToggleState();settings.removeClap=removeClap.getToggleState();settings.allowBassLock=false;settings.removeAmount=float(removeAmount.getValue()/100.);settings.protectOthers=protect.getToggleState();settings.preset=groove::Preset(std::max(0,preset.getSelectedId()-1));
        settings.quarterNoteSidechain=quarterSidechain.getToggleState();
        bool genre=settings.preset==groove::Preset::House2026||settings.preset==groove::Preset::TechHouseGroove;
        if(settings.referenceMode||genre)settings.divisions=4;
        settings.applyTo=groove::Instrument(std::max(0,applyTo.getSelectedId()-1));
        wave.filter=settings.applyTo;wave.freeMode=settings.freeMode;wave.snap=snapEdit;wave.monitor=monitorSolo;wave.monitorMute=&monitorMuted;wave.originalView=sourcePreview;
        swing.setEnabled(!settings.freeMode&&!settings.referenceMode);
        for(auto* c:{&intensity,&human})c->setEnabled(!settings.freeMode);
        preset.setEnabled(!settings.freeMode&&!settings.referenceMode);
        grid.setEnabled(activeTab==1||(!settings.freeMode&&!settings.referenceMode&&!genre));
        refBpm.setEnabled(!referenceAudio.empty()&&!busy());
        kick.setEnabled(true);removeKick.setEnabled(isolationActive?groove::supportsInstrument(neural,I::Kick):drumAnalysis.removableKicks>0);removeClap.setEnabled(isolationActive?groove::supportsInstrument(neural,I::Clap):drumAnalysis.removableClaps>0);clear.setEnabled(!source.empty());save.setEnabled(!rendered.empty());drag.setEnabled(!rendered.empty());
        smart.setEnabled(neural.valid&&!busy());buildPattern.setEnabled(!source.empty()&&!busy());transferBtn.setEnabled(!source.empty()&&referenceNeural.valid&&!referenceAudio.empty()&&!busy());bassSubMute.setEnabled(!busy()&&!bassSubMarkers.empty());mixerGain.setEnabled(neural.valid&&!busy()&&settings.applyTo!=I::All);muteBtn.setEnabled(mixerGain.isEnabled());extractBtn.setEnabled(mixerGain.isEnabled());cleanOthersBtn.setEnabled(!busy()&&canCleanOthers());patternView.setEnabled(!busy()&&patternActive);
        load.setEnabled(!busy());play.setEnabled(!busy()&&(!rendered.empty()||(activeTab==2&&!source.empty())));original.setEnabled(!busy()&&!source.empty());wave.setEnabled(!busy());
        if(busy()){
            for(auto* c:{static_cast<juce::Component*>(&mode),static_cast<juce::Component*>(&profile),static_cast<juce::Component*>(&bassSubMute),static_cast<juce::Component*>(&applyTo),static_cast<juce::Component*>(&bpm),static_cast<juce::Component*>(&sense),static_cast<juce::Component*>(&reset),static_cast<juce::Component*>(&restoreAll),static_cast<juce::Component*>(&loadRef),static_cast<juce::Component*>(&refBpm),static_cast<juce::Component*>(&clear),static_cast<juce::Component*>(&removeKick),static_cast<juce::Component*>(&removeClap),static_cast<juce::Component*>(&kick),static_cast<juce::Component*>(&swing),static_cast<juce::Component*>(&intensity),static_cast<juce::Component*>(&human),static_cast<juce::Component*>(&preset),static_cast<juce::Component*>(&grid),static_cast<juce::Component*>(&save),static_cast<juce::Component*>(&drag)})c->setEnabled(false);
        }
        if(publish)publishSessionEdit();
    }
    bool deepRemovalTarget(const groove::Hit& hit)const{
        const auto inst=hit.instrument;
        const auto index=size_t(inst);
        if(inst==I::Unknown||index>=settings.deepRemove.size()||hit.duplicate||
           !settings.deepRemove[index]||groove::sourceSlotFor(neural,hit)<0)return false;
        bool selected=false;
        if(inst==I::Kick)selected=settings.removeKick;
        else if(inst==I::Clap)selected=settings.removeClap||settings.removed[index];
        else selected=settings.removed[index]||
            (groove::instrumentMatches(I::HandDrum,inst)&&settings.removed[size_t(I::HandDrum)])||
            (groove::instrumentMatches(I::TopPerc,inst)&&settings.removed[size_t(I::TopPerc)]);
        return selected&&(hit.instrumentManual||hit.instrumentConfidence>=.5f)&&
               groove::eventRegion(hit).valid(int(source.front().size()));
    }
    bool canCleanOthers()const{
        if(activeTab!=0||source.empty()||!isolationActive||!neural.valid||!neural.grouped||
           !neural.supported[groove::residualSlot]||settings.removeAmount<=0)return false;
        return std::any_of(hits.begin(),hits.end(),[this](const auto& hit){
            return deepRemovalTarget(hit);
        });
    }
    void cleanOthersResidues(){
        if(!canCleanOthers())return;
        std::vector<const groove::Hit*> targets;
        for(const auto& hit:hits)if(deepRemovalTarget(hit))targets.push_back(&hit);
        std::vector<size_t> matches;
        const int length=int(source.front().size());
        for(size_t i=0;i<hits.size();++i){
            const auto& residual=hits[i];
            if(residual.instrument!=I::Unknown||
               residual.sourceSlot!=groove::residualSlot||residual.deleted||residual.muted)continue;
            if(std::any_of(targets.begin(),targets.end(),[&](const auto* target){
                return groove::residualEventMatchesTarget(residual,*target,length);
            }))matches.push_back(i);
        }
        if(matches.empty()){
            info.setText("No matching Others events to clean",juce::dontSendNotification);
            return;
        }
        pushManual();
        for(size_t i:matches)hits[i].muted=true;
        info.setText("Muted "+juce::String(int(matches.size()))+
                     " matching Others event(s) — Undo to restore",juce::dontSendNotification);
        refreshAndPublish();
    }
    void refresh(bool audioToo=true){
        if(audioToo)lastOutputTempo=outputTempo();
        rememberTiming();updateSettings(false);repaint(mapArea);repaint(outputArea);
        if(busy())return;
        if(source.empty()){for(auto* b:{&hitSoloBtn,&hitMuteBtn,&deleteBtn,&duplicateBtn,&resetHitBtn}){b->setEnabled(false);b->setVisible(false);}hitGain.setEnabled(false);hitGain.setVisible(false);reclassChoice.setEnabled(false);reclassChoice.setVisible(false);hitName.setText("Select hit",juce::dontSendNotification);proc.setAudio({},sr);wave.repaint();patternView.repaint();outputInfo.setText("Load a loop to create a final sample",juce::dontSendNotification);if(!suppressPersistence)publishSessionEdit();return;}
        bool wantIso=smart.getToggleState()&&neural.valid&&activeTab!=2;
        if(wantIso!=isolationActive){hits.swap(alternateHits);isolationActive=wantIso;wave.selected=-1;}
        wave.isolated=isolationActive;wave.drums=isolationActive?nullptr:&drumAnalysis;
        settings.independentTiming=isolationActive&&activeTab==0;settings.lockClaps=false;settings.lockKicks=settings.gridLock;
        if(activeTab==1){settings.freeMode=true;settings.manualEdit=true;settings.applyTo=I::All;settings.independentTiming=false;}
        groove::markStructuralHits(hits,sr,bpm.getValue());
        updateClasses();
        dest=isolationActive?groove::isolatedTargets(hits,neural,int(source.front().size()),sr,settings):groove::targets(hits,int(source.front().size()),sr,settings);
        auto inst=I(std::max(0,applyTo.getSelectedId()-1));monitorInfo.setText(soloHitId?"SOLO HIT":monitorSolo==I::All?"FULL MIX":"SOLO - "+laneName(monitorSolo),juce::dontSendNotification);
        bool hasDeep=settings.deepRemove[size_t(inst)];precisionBtn.setToggleState(!hasDeep,juce::dontSendNotification);deepBtn.setToggleState(hasDeep,juce::dontSendNotification);
        if(audioToo){
            auto outputSettings=settings;outputSettings.soloInstrument=I::All;
            if((activeTab==2||activeTab==1)&&patternActive){rendered=processCreative();}
            else if(activeTab==2)rendered.clear();
            else if(isolationActive){rendered=groove::renderIsolated(source,neural,hits,sr,outputSettings);}
            else{
                // No unsafe whole-loop warp: unsupported separation retains timing.
                rendered=groove::removeGridDrums(source,drumAnalysis,settings.removeKick,settings.removeClap);
                for(size_t i=0;i<dest.size();++i)dest[i]=hits[i].sample;
            }
            if(activeTab!=2&&!rendered.empty())rendered=groove::adaptTempo(rendered,sr,settings.bpm,outputTempo(),dest);
            if(!rendered.empty()){rendered=groove::glueOutput(rendered,sr,activeTab==0?glue.getValue():0,grDb);if(rendered!=source)groove::preventOvers(rendered,peakDb);else peakDb=0;}
            applyBassSubMute(rendered);
            glueInfo.setText("GR "+juce::String(grDb,1)+" dB"+(peakDb>0?" | peak trim "+juce::String(peakDb,1)+" dB":""),juce::dontSendNotification);
            if(sourcePreview||rendered.empty()){
                auto preview=activeTab==2?source:groove::adaptTempo(source,sr,settings.bpm,outputTempo(),{});
                applyBassSubMute(preview);
                proc.setAudio(preview,sr);
            }
            else if(delta.getToggleState()&&isolationActive&&activeTab==0){
                auto d=groove::adaptTempo(source,sr,settings.bpm,outputTempo(),dest);for(size_t c=0;c<d.size();++c)for(size_t j=0;j<std::min(d[c].size(),rendered[c].size());++j)d[c][j]-=rendered[c][j];applyBassSubMute(d);proc.setAudio(d,sr);monitorInfo.setText("DELTA - edits",juce::dontSendNotification);
            }else if(isolationActive&&activeTab!=2&&(monitorSolo!=I::All||soloHitId!=0)){
                auto monitorSettings=outputSettings;monitorSettings.soloInstrument=monitorSolo;monitorSettings.soloEvent=soloHitId;
                if(monitorSolo!=I::All){monitorSettings.stemGain[size_t(monitorSolo)]=1.f;monitorSettings.removed[size_t(monitorSolo)]=false;if(monitorSolo==I::Kick)monitorSettings.removeKick=false;if(monitorSolo==I::Clap)monitorSettings.removeClap=false;for(auto inst:groove::editingClasses)if(groove::instrumentMatches(monitorSolo,inst)){monitorSettings.stemGain[size_t(inst)]=1.f;monitorSettings.removed[size_t(inst)]=false;}}
                auto audio=groove::renderIsolated(source,neural,hits,sr,monitorSettings);audio=groove::adaptTempo(audio,sr,settings.bpm,outputTempo(),dest);applyBassSubMute(audio);proc.setAudio(audio,sr);
            }else proc.setAudio(rendered,sr);
            patternView.repaint();
            updateSettings(false);
        }
        wave.repaint();repaint(outputArea);
        if(wave.selected>=0&&wave.selected<int(hits.size())){
            const auto& hit=hits[size_t(wave.selected)];
            markerInfo.setColour(juce::Label::textColourId,instrumentColour(hit.instrument));
            double ms=(dest[size_t(wave.selected)]-hit.sample)*1000./sr;
            markerInfo.setText(laneName(hit.instrument)+"  "+juce::String(ms,1)+" ms"+(hit.instrumentManual?" | manual":" | estimate")+(hit.locked?" | locked":""),juce::dontSendNotification);
        }else{markerInfo.setColour(juce::Label::textColourId,muted);markerInfo.setText("Grey = source / colour = adjusted",juce::dontSendNotification);}
        juce::String status=juce::String(int(hits.size()))+" hits | "+juce::String(drumAnalysis.removableKicks)+" kicks / "+juce::String(drumAnalysis.removableClaps)+" claps supported";
        if(isolationActive){
            status=juce::String(int(hits.size()))+" markers | "+juce::String(int(std::count(neural.supported.begin(),neural.supported.end(),true)))+" stems | "+juce::String(int(std::count_if(settings.stemTiming.begin(),settings.stemTiming.end(),[](auto& t){return t.enabled;})))+" custom grooves";
            if(settings.applyTo!=I::All&&!hasEditable(settings.applyTo))status+=" | no reliable stem";
            if((settings.removeKick&&!groove::supportsInstrument(neural,I::Kick))||(settings.removeClap&&!groove::supportsInstrument(neural,I::Clap)))status+=" | requested stem unavailable";
        }else if(settings.applyTo!=I::All)status+=" | enable isolated edit";
        else if((settings.removeKick&&!drumAnalysis.removableKicks)||(settings.removeClap&&!drumAnalysis.removableClaps))status+=" | no reliable match";
        if(activeTab!=2&&!sourceMayHaveKick)status+=" | Kick excluded";
        if(activeTab!=2&&profile.getSelectedId()==7&&isolationActive)status+=" | User-confirmed source";
        if(profile.getSelectedId()==8||profile.getSelectedId()==9)
            status+=" | Bass/Sub "+juce::String(int(bassSubMarkers.size()))+
                (profile.getSelectedId()==8?" stable region(s)":" experimental region(s)");
        info.setText(status,juce::dontSendNotification);
        if(activeTab==2){info.setText(patternActive?"Pattern ready":"Load and generate a one-shot pattern",juce::dontSendNotification);}
        if(wave.selected>=0&&wave.selected<int(hits.size())){auto& h=hits[size_t(wave.selected)];selectedInfo.setText(laneName(h.instrument)+"  |  "+juce::String(h.manualMs,1)+" ms"+(groove::eventRegion(h).valid(int(source.front().size()))?" | region "+juce::String((h.regionEnd-h.regionBegin)*1000./sr,1)+" ms":""),juce::dontSendNotification);hitGain.setValue(h.gain*100,juce::dontSendNotification);}
        bool hitReady=validSelection();
        for(auto* b:{&hitSoloBtn,&hitMuteBtn,&deleteBtn,&duplicateBtn,&resetHitBtn}){b->setEnabled(hitReady);b->setVisible(hitReady&&activeTab!=2);}
        hitGain.setEnabled(hitReady);hitGain.setVisible(hitReady&&activeTab!=2);reclassChoice.setEnabled(hitReady);reclassChoice.setVisible(hitReady&&activeTab!=2);hitName.setEnabled(hitReady);
        if(hitReady){auto& h=hits[size_t(wave.selected)];hitName.setText(wave.displayName(h),juce::dontSendNotification);reclassChoice.setSelectedId(int(h.instrument)+1,juce::dontSendNotification);hitSoloBtn.setToggleState(soloHitId==h.eventId,juce::dontSendNotification);hitMuteBtn.setToggleState(h.muted,juce::dontSendNotification);}
        else{hitName.setText("Select hit",juce::dontSendNotification);selectedInfo.setText({},juce::dontSendNotification);reclassChoice.setSelectedId(0,juce::dontSendNotification);hitSoloBtn.setToggleState(false,juce::dontSendNotification);hitMuteBtn.setToggleState(false,juce::dontSendNotification);}
        for(auto inst:laneTypes)monitorMuted[size_t(inst)]=settings.stemGain[size_t(inst)]<=.0001f;
        outputInfo.setText("Full Mix  |  "+stem+"_Groove  |  "+juce::String(outputTempo(),1)+" BPM  |  24-bit",juce::dontSendNotification);
        if(!suppressPersistence)publishSessionEdit();
    }
    void restoreGroups(){
        settings.removed.fill(false);settings.stemGain.fill(1.f);settings.soloInstrument=I::All;soloHitId=0;extractBtn.setButtonText("EXTRACT WAV");monitorSolo=I::All;monitorMuted.fill(false);settings.deepRemove.fill(false);settings.quarterNoteSidechain=false;quarterSidechain.setToggleState(false,juce::dontSendNotification);delta.setToggleState(false,juce::dontSendNotification);glue.setValue(0,juce::dontSendNotification);mixerGain.setValue(100,juce::dontSendNotification);removeAmount.setValue(100,juce::dontSendNotification);removeKick.setToggleState(false,juce::dontSendNotification);removeClap.setToggleState(false,juce::dontSendNotification);
    }
    void toggleGroup(I inst){
        if(inst==I::All)return;
        if(inst!=I::Kick&&inst!=I::Clap){
            if(!isolationActive&&neural.valid&&groove::supportsInstrument(neural,inst)){smart.setToggleState(true,juce::dontSendNotification);refresh();}
            if(!isolationActive||!hasEditable(inst)){info.setText("No reliable isolated stem — original retained",juce::dontSendNotification);return;}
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
        if(profile.getSelectedId()==7){profile.setSelectedId(1,juce::dontSendNotification);knownHandModeApplied=false;}
        if(activeTab==2){referenceAudio.clear();referenceNeural={};referenceName.clear();refInfo.setText("Drop a reference loop",juce::dontSendNotification);}
        proc.stop();patternActive=false;patternView.pattern=nullptr;rhythm={};shots.clear();undoHistory.clear();redoHistory.clear();source.clear();persistedWave.clear();rendered.clear();hits.clear();alternateHits.clear();bassSubMarkers.clear();isolationActive=false;dest.clear();drumAnalysis={};neural={};wave.selected=-1;
        restoreGroups();sourcePreview=false;original.setToggleState(false,juce::dontSendNotification);
        proc.setAudio({},sr);fileName.setText("No sample loaded",juce::dontSendNotification);
        markerInfo.setText({},juce::dontSendNotification);info.setText("Load a loop to begin",juce::dontSendNotification);refresh();
    }
    void analyse(){
        if(source.empty()||busy()||activeTab==2)return;
        startAnalysis();
    }
    void loadFile(const juce::File& f,groove::DetectionContext context=groove::DetectionContext::Default){
        if(busy())return;
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(f));
        if(!reader||reader->lengthInSamples<=0||reader->sampleRate<=0){info.setText("Cannot open this audio file",juce::dontSendNotification);return;}
        if(reader->lengthInSamples>reader->sampleRate*(activeTab==2?2:30)){
            info.setText(activeTab==2?"One-shots must be 2 seconds or shorter":"Loops must be 30 seconds or shorter",juce::dontSendNotification);
            return;
        }
        int n=int(reader->lengthInSamples),ch=std::min(2,int(reader->numChannels));
        juce::AudioBuffer<float> buffer(ch,n);if(!reader->read(&buffer,0,n,0,true,true)){info.setText("Audio read failed",juce::dontSendNotification);return;}
        tabs[size_t(activeTab)]=TabState{};
        if(profile.getSelectedId()==7){profile.setSelectedId(1,juce::dontSendNotification);knownHandModeApplied=false;}
        proc.stop();patternActive=false;patternView.pattern=nullptr;rhythm={};shots.clear();undoHistory.clear();redoHistory.clear();proc.setAudio({},sr);hits.clear();alternateHits.clear();bassSubMarkers.clear();isolationActive=false;dest.clear();rendered.clear();drumAnalysis={};neural={};wave.selected=-1;fit.triggerClick();smart.setToggleState(false,juce::dontSendNotification);restoreGroups();sourcePreview=false;original.setToggleState(false,juce::dontSendNotification);source.assign(size_t(ch),std::vector<float>(size_t(n)));resetTimingState();
        for(int c=0;c<ch;++c)std::copy(buffer.getReadPointer(c),buffer.getReadPointer(c)+n,source[size_t(c)].begin());
        sr=reader->sampleRate;stem=f.getFileNameWithoutExtension();wave.sr=sr;
        persistedWave.clear();
        if(!encodeAudioWave(source,persistedWave))
            info.setText("Audio loaded, but the session WAV exceeds persistence limits",juce::dontSendNotification);
        sourceMayHaveKick=false; // acoustic analysis, not a filename assumption
        if(auto suggestion=groove::tempoHintFromFilename(stem.toStdString(),double(n)/sr)){
            bpm.setValue(*suggestion,juce::dontSendNotification);
            bpmStatus="BPM hinted by filename";
        }else bpmStatus="Check source BPM";
        fileName.setText(f.getFileName(),juce::dontSendNotification);wave.laneScroll=0;manualUndo.clear();manualRedo.clear();
        if(activeTab==2){patternView.oneShot=&source;auto p=groove::recogniseAt(source,sr,0);
            // Explicit opt-in only; do not publish one-shot candidates as loop hits.
            if(context==groove::DetectionContext::IsolatedOneShot && n<2.*sr){
                const auto candidates=groove::detect(source,sr,groove::Profile::Auto,55,false,nullptr,context);
                if(!candidates.empty())p=groove::recogniseAt(source,sr,candidates.front().sample,-1,nullptr,groove::RecognitionWindow::IsolatedOneShot);
            }
            patternClass.setSelectedId(p[3]>std::max(p[6],p[7])?int(I::Shaker)+1:int(I::Bongo)+1,juce::dontSendNotification);refreshAndPublish();}
        else{double bars=n/(sr*60/bpm.getValue())/4.;zoomControl.setValue(std::max(1.,std::round(bars/2.)),juce::sendNotificationSync);refreshAndPublish();startAnalysis();}
    }
    void analyseReference(){
        if(referenceAudio.empty()||busy())return;
        referenceNeural={};job=std::make_shared<AnalysisJob>();auto work=job;work->reference=true;
        auto a=referenceAudio;double rate=referenceSr,tempo=refBpm.getValue();
        const auto capture=sessionSync.captureForWorker();
        if(!capture.state||capture.revision!=hydratedRevision||!sessionSync.isCurrent(capture.revision)){
            job.reset();info.setText("Session changed before reference analysis started",juce::dontSendNotification);return;
        }
        workerToken=capture.revision;
        worker=std::thread([work,a=std::move(a),rate,tempo]() mutable{
            try{work->stage=3;auto sep=groove::separateAdaptive0102(a,rate,[&](float f){work->progress=int(f*100);return !work->cancel.load();},false,65,12);
                if(!work->cancel)work->separated=groove::groupVisibleStems(a,rate,tempo,std::move(sep));}
            catch(...){work->failed=true;}work->done=true;
        });
        refInfo.setText("Detecting reference...",juce::dontSendNotification);updateSettings(false);startTimer(40);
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
        
        analyseReference();
    }
    bool writeAudio(const juce::File& f,const groove::Audio& data){
        if(data.empty())return false;
        if(f.existsAsFile()&&!f.deleteFile())return false;
        auto stream=std::unique_ptr<juce::FileOutputStream>(f.createOutputStream());
        if(!stream||!stream->openedOk())return false;
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatWriter> writer(wav.createWriterFor(stream.get(),sr,unsigned(data.size()),24,{},0));
        if(!writer)return false;
        stream.release();
        juce::AudioBuffer<float> buffer(int(data.size()),int(data.front().size()));
        for(int c=0;c<buffer.getNumChannels();++c)buffer.copyFrom(c,0,data[size_t(c)].data(),buffer.getNumSamples());
        return writer->writeFromAudioSampleBuffer(buffer,0,buffer.getNumSamples());
    }
    bool writeWave(const juce::File& f){return writeAudio(f,rendered);}
    juce::File exportAudio(const groove::Audio& a,const juce::String& name){
        if(a.empty())return {};auto dir=juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("The Groove Exports");dir.createDirectory();
        auto f=dir.getNonexistentChildFile(name,".wav");return writeAudio(f,a)?f:juce::File{};
    }
    juce::File stemWave(){
        auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(!hasEditable(inst))return {};
        auto st=settings;st.soloInstrument=inst;st.soloEvent=0;st.removeKick=false;st.removeClap=false;st.removed.fill(false);st.stemGain.fill(1.f);auto audio=groove::renderIsolated(source,neural,hits,sr,st);float trim;groove::preventOvers(audio,trim);return exportAudio(audio,stem+"_"+laneName(inst)+"_TG");
    }
    juce::File shotWave(int index){
        if(index<0||index>=int(hits.size()))return {};const auto& h=hits[size_t(index)];int k=groove::sourceSlotFor(neural,h);
        if(k<0||!neural.valid||!neural.supported[k])return {};
        auto shot=groove::extractEventRegion(neural.stems[size_t(k)],h,sr);
        if(shot.empty())return {};
        for(auto& channel:shot)for(auto& value:channel)value*=std::clamp(h.gain,0.f,1.f);
        float trim;groove::preventOvers(shot,trim);return exportAudio(shot,laneName(h.instrument)+"_"+juce::String(index+1)+"_TheGroove");
    }
    juce::File tempWave(){
        if(rendered.empty())return {};
        // Preserve the temporary file for an external DAW's asynchronous import.
        auto dir=juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("The Groove Exports");
        dir.createDirectory();
        auto f=dir.getNonexistentChildFile(stem+"_TG_"+juce::String(outputTempo(),1)+"BPM_S"+juce::String(int(swing.getValue())), ".wav");
        if(writeWave(f))return f;info.setText("Export failed",juce::dontSendNotification);return {};
    }
public:
    explicit Editor(Processor& p):AudioProcessorEditor(p),proc(p),sessionSync(p.sessionPersistence()){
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
        style.setColour(juce::TextButton::buttonColourId,panel);style.setColour(juce::TextButton::buttonOnColourId,lime);style.setColour(juce::TextButton::textColourOnId,bg);
        style.setColour(juce::TextButton::textColourOffId,ink);
        style.setColour(juce::ToggleButton::textColourId,ink);
        style.setColour(juce::ToggleButton::tickColourId,lime);
        setLookAndFeel(&style);
        for(auto* button:{&load,&play,&stop,&reset,&save,&original,&loadRef,&clear,&restoreAll,static_cast<juce::TextButton*>(&drag)})addAndMakeVisible(*button);
        for(auto* label:{&fileName,&info,&refInfo,&markerInfo,&outputInfo}){addAndMakeVisible(*label);label->setColour(juce::Label::textColourId,muted);}
        fileName.setText("No sample loaded",juce::dontSendNotification);
        refInfo.setText("Optional: load a loop to extract its groove",juce::dontSendNotification);
        addAndMakeVisible(wave);wave.audio=&source;wave.processed=&rendered;wave.hits=&hits;wave.bassSubMarkers=&bassSubMarkers;wave.targets=&dest;wave.drums=&drumAnalysis;wave.separation=&neural;wave.settings=&settings;wave.toggleGroup=[this](I inst){toggleGroup(inst);};
        wave.move=[this](int i,double ms){if(i<0||i>=int(hits.size()))return;auto& h=hits[size_t(i)];if(!groove::eventRegion(h).valid(int(source.front().size()))||h.locked||(kick.getToggleState()&&groove::structuralHit(h,sr,bpm.getValue())))return;h.manualMs=juce::jlimit(-30000.,30000.,ms);h.manualPosition=true;refreshAndPublish(false);};
        wave.chooseLane=[this](I inst){selectLane(inst);};
        wave.soloLane=[this](I inst){if(!hasEditable(inst))return;soloHitId=0;monitorSolo=monitorSolo==inst?I::All:inst;delta.setToggleState(false,juce::dontSendNotification);refresh();};
        wave.muteLane=[this](I inst){if(!hasEditable(inst))return;auto& gain=settings.stemGain[size_t(inst)];gain=gain>0?0.f:1.f;monitorMuted[size_t(inst)]=gain==0;refresh();};
        wave.seek=[this](double v){proc.seek(v);};
        wave.beginEdit=[this]{if(activeTab!=2&&validSelection()){dragBeforeMs=hits[size_t(wave.selected)].manualMs;pushManual();}};
        wave.externalDrag=[this](int i,const juce::MouseEvent& e){if(getScreenBounds().contains(e.getScreenPosition()))return false;if(i<0||i>=int(hits.size()))return false;auto f=shotWave(i);if(!manualUndo.empty()){hits=manualUndo.back();manualUndo.pop_back();wave.selected=-1;}refresh();if(!f.existsAsFile()){info.setText("No reliable hit to export",juce::dontSendNotification);return true;}juce::DragAndDropContainer::performExternalDragDropOfFiles(juce::StringArray{f.getFullPathName()},false,&wave);return true;};
        wave.duplicate=[this](int i){if(i<0||i>=int(hits.size()))return;auto h=hits[size_t(i)];if(!groove::eventRegion(h).valid(int(source.front().size()))||(kick.getToggleState()&&groove::structuralHit(h,sr,bpm.getValue())))return;pushManual();h.duplicate=true;h.eventId=nextEventId++;h.manualPosition=true;h.manualMs+=60*1000/bpm.getValue()/4;hits.push_back(h);wave.selected=int(hits.size())-1;refreshAndPublish();};
        wave.deleteHit=[this](int i){if(i<0||i>=int(hits.size()))return;pushManual();if(soloHitId==hits[size_t(i)].eventId)soloHitId=0;if(hits[size_t(i)].duplicate)hits.erase(hits.begin()+i);else hits[size_t(i)].deleted=true;wave.selected=-1;refreshAndPublish();};
        wave.resetHit=[this](int i){if(i<0||i>=int(hits.size()))return;pushManual();auto& h=hits[size_t(i)];h.manualMs=0;h.manualPosition=false;h.gain=1;h.deleted=false;h.muted=false;refreshAndPublish();};

        wave.changed=[this]{if(activeTab==1)patternActive=false;refreshAndPublish();};
        wave.onSelection=[this]{refresh(false);};
        wave.changeInstrument=[this](int i,groove::Instrument inst){
            if(i<0||i>=int(hits.size()))return;
            if(inst==I::Kick&&!sourceMayHaveKick){info.setText("Kick excluded for this loop",juce::dontSendNotification);return;}
            pushManual();auto& h=hits[size_t(i)];h.instrument=inst;h.instrumentConfidence=1;h.instrumentManual=true;h.intrinsicGridLock=false;h.gridProtected=false;h.customName.clear();refreshAndPublish();
        };
        wave.lockHit=[this](int i){if(i<0||i>=int(hits.size()))return;auto& h=hits[size_t(i)];if(h.gridProtected&&!h.manualUnlock){h.manualUnlock=true;h.gridProtected=false;h.locked=false;}else{h.locked=!h.locked;h.manualUnlock=!h.locked;}refreshAndPublish();};
        wave.remove=[this](int i){if(i<0||i>=int(hits.size()))return;hits.erase(hits.begin()+i);refreshAndPublish();};
        wave.add=[this](int pos,I inst){
            if(isolationActive){
                info.setText("Atomic regions cannot be split; use RE-GROOVE to duplicate a complete hit",juce::dontSendNotification);
                return;
            }else{
                if(std::any_of(hits.begin(),hits.end(),[&](auto& h){return std::abs(h.sample-pos)<sr*.004;}))return;
                std::vector<groove::Hit> one{{pos,1,0,false,0}};
                groove::classifyInstruments(source,sr,one,sourceMayHaveKick);hits.push_back(one.front());
            }
            std::stable_sort(hits.begin(),hits.end(),[](auto& a,auto& b){return a.sample<b.sample;});refresh();
        };
        combo(mode,{"House","Tech House","Free"},1,"MODE");combo(profile,{"Auto","Hi-hats","Shakers","Percussion","Top loop (no kick)","Full drums (kick allowed)","Conga / Bongo only","Bass/Sub 003-A Stable","Bass/Sub 004-exp Beta"},1,"DETECTION");
        profile.setTooltip("Auto evaluates the audio. Top loop excludes kick completely; Full drums allows the dedicated kick detector. Conga / Bongo only: select after loading ONLY if every sound belongs to a hand-drum loop. Bass/Sub modes add non-destructive regions only (teal = 003-A Stable, violet = 004-exp Beta); hit labels and audio remain unchanged.");
        combo(preset,{"Straight swing","Underground","Latin Pocket","UK Shuffle","Funky Pocket","Loose Groove","Tight Club","House 2026","Tech House Groove"},2,"GROOVE");
        combo(grid,{"1/16","1/8","1/32"},1,"GRID");
        combo(applyTo,{"All instruments","Unclassified","Kick","Hi-hat","Shaker","Conga","Bongo","Timbale","Hand drum","Top percussion","Clap","Open hi-hat","Closed hi-hat","Snare","Tom","Crash","Rimshot","Clave","Cowbell"},1,"APPLY TO");
        applyTo.onChange=[this]{rememberTiming();displayTiming(I(std::max(0,applyTo.getSelectedId()-1)));mixerGain.setValue(100*settings.stemGain[size_t(std::max(0,applyTo.getSelectedId()-1))],juce::dontSendNotification);if(applyTo.getSelectedId()>1&&neural.valid)smart.setToggleState(true,juce::dontSendNotification);refresh();};
        applyTo.setTooltip("Each instrument retains its own groove settings. All changes the default for uncustomized stems; Reset clears overrides.");
        setupSlider(bpm,60,200,.1,128,"SOURCE BPM");setupSlider(swing,50,75,.1,58,"SWING","%");
        setupSlider(intensity,0,100,1,85,"INTENSITY","%");setupSlider(human,0,100,1,0,"HUMANIZE","%");setupSlider(sense,0,100,1,55,"DETECT","%");
        addAndMakeVisible(grooveTab);addAndMakeVisible(reTab);addAndMakeVisible(generateTab);grooveTab.setToggleState(true,juce::dontSendNotification);grooveTab.onClick=[this]{setTab(0);};reTab.onClick=[this]{setTab(1);};generateTab.onClick=[this]{setTab(2);};
        patternClass.setTooltip("Generate currently supports two classes: Conga / Bongo and Shaker / Tambourine.");
        addAndMakeVisible(patternView);patternView.generated=&rendered;patternView.oneShot=&source;patternView.before=[this]{pushPattern();};patternView.changed=[this]{refresh();};
        addAndMakeVisible(creativeInfo);creativeInfo.setColour(juce::Label::textColourId,muted);creativeInfo.setText("Select Manual, Transfer or Generate",juce::dontSendNotification);
        combo(patternMode,{"Manual","Pattern Transfer","Generate"},1,"RE-GROOVE MODE");
        addAndMakeVisible(patternClass);patternClass.addItem("Conga / Bongo",int(I::Bongo)+1);patternClass.addItem("Shaker / Tambourine",int(I::Shaker)+1);patternClass.setSelectedId(int(I::Bongo)+1,juce::dontSendNotification);patternClass.onChange=[this]{refresh();};setupLabel(patternClass,"INSTRUMENT");
        combo(patternBars,{"1 bar","2 bars","3 bars","4 bars","5 bars","6 bars","7 bars","8 bars"},2,"LENGTH");combo(patternStyle,{"Learned","Latin Pocket","Tight House","Rolling Tech"},1,"STYLE");addAndMakeVisible(sourceAudition);sourceAudition.onClick=[this]{if(!source.empty()){proc.setAudio(source,sr);proc.play();}};patternMode.onChange=[this]{creativeInfo.setText("Build pattern to apply new mode",juce::dontSendNotification);};
        for(auto* c:{&density,&complexity,&grooveAmount,&removeAmount,&mixerGain,&glue}){addAndMakeVisible(*c);c->setSliderStyle(juce::Slider::LinearHorizontal);c->setTextBoxStyle(juce::Slider::TextBoxLeft,false,43,20);c->setRange(0,100,1);c->setTextValueSuffix("%");}
        density.setValue(55,juce::dontSendNotification);complexity.setValue(45,juce::dontSendNotification);grooveAmount.setValue(75,juce::dontSendNotification);removeAmount.setValue(100,juce::dontSendNotification);mixerGain.setValue(100,juce::dontSendNotification);glue.setValue(0,juce::dontSendNotification);
        setupLabel(density,"DENSITY");setupLabel(complexity,"COMPLEXITY");setupLabel(grooveAmount,"GROOVE AMOUNT");
        addAndMakeVisible(protect);protect.setToggleState(true,juce::dontSendNotification);addAndMakeVisible(delta);
        addAndMakeVisible(quarterSidechain);quarterSidechain.setTooltip("Use an optional, tempo-synced quarter-note Deep Remove release. Off by default for older sessions.");
        addAndMakeVisible(bassSubMute);bassSubMute.setClickingTogglesState(true);
        bassSubMute.setTooltip("Mute detected Bass/Sub regions in the preview and rendered audio with 10 ms cosine fades. Source audio, event markers and separated stems remain unchanged.");
        bassSubMute.onClick=[this]{refresh();};
        for(auto* l:{&glueInfo,&glueLabel,&levelLabel,&removeLabel}){addAndMakeVisible(*l);l->setColour(juce::Label::textColourId,muted);}
        glueLabel.setText("THE GLUE",juce::dontSendNotification);levelLabel.setText("LEVEL",juce::dontSendNotification);removeLabel.setText("REMOVE",juce::dontSendNotification);
        for(auto* b:{&buildPattern,&undoPattern,&redoPattern,static_cast<juce::TextButton*>(&extractBtn),&muteBtn,&deepBtn,&precisionBtn,&cleanOthersBtn,&showSelectedBtn,&fullMix,&snapBtn,&freeBtn,&duplicateBtn,&deleteBtn,&resetHitBtn,&transferBtn})addAndMakeVisible(*b);
        buildPattern.onClick=[this]{makePattern();};undoPattern.onClick=[this]{applyPatternUndo(false);};redoPattern.onClick=[this]{applyPatternUndo(true);};protect.setTooltip("Precision preserves other stems. Deep Remove with Protect Others off uses linked wideband ducking and may reduce coincident sounds.");protect.onClick=[this]{refresh();};delta.onClick=[this]{refresh();};quarterSidechain.onClick=[this]{refresh();};removeAmount.onValueChange=[this]{refresh();};glue.onValueChange=[this]{refresh();};
        mixerGain.onValueChange=[this]{auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(inst!=I::All&&neural.valid){smart.setToggleState(true,juce::dontSendNotification);settings.stemGain[size_t(inst)]=float(mixerGain.getValue()/100.);for(auto k:groove::editingClasses)if(groove::instrumentMatches(inst,k))settings.stemGain[size_t(k)]=float(mixerGain.getValue()/100.);}refresh();};
        muteBtn.onClick=[this]{auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(inst!=I::All)mixerGain.setValue(mixerGain.getValue()>0?0:100);};
        extractBtn.setButtonText("EXTRACT WAV");extractBtn.produce=[this]{return stemWave();};extractBtn.onClick=[this]{auto f=stemWave();info.setText(f.existsAsFile()?"Instrument WAV saved in The Groove Exports":"No reliable stem",juce::dontSendNotification);};
        cleanOthersBtn.setTooltip("Mute Others events whose regions substantially overlap active Deep Remove hits. Undo restores them; edits are saved with the session.");
        cleanOthersBtn.onClick=[this]{cleanOthersResidues();};
        auto setDeep=[this](bool deep){auto inst=I(std::max(0,applyTo.getSelectedId()-1));if(inst!=I::All){protect.setToggleState(!deep,juce::dontSendNotification);settings.deepRemove[size_t(inst)]=deep;for(auto k:groove::editingClasses)if(groove::instrumentMatches(inst,k))settings.deepRemove[size_t(k)]=deep;refresh();}};
        deepBtn.onClick=[setDeep]{setDeep(true);};precisionBtn.onClick=[setDeep]{setDeep(false);};
        fullMix.onClick=[this]{soloHitId=0;monitorSolo=I::All;delta.setToggleState(false,juce::dontSendNotification);refresh();};
        showSelectedBtn.setClickingTogglesState(true);showSelectedBtn.onClick=[this]{wave.showSelected=showSelectedBtn.getToggleState();wave.laneScroll=0;wave.repaint();};
        snapBtn.onClick=[this]{snapEdit=true;wave.snap=true;wave.smartMove=false;snapBtn.setToggleState(true,juce::dontSendNotification);freeBtn.setToggleState(false,juce::dontSendNotification);smartMoveBtn.setToggleState(false,juce::dontSendNotification);rememberEditorPreferences();};
        freeBtn.onClick=[this]{snapEdit=false;wave.snap=false;wave.smartMove=false;snapBtn.setToggleState(false,juce::dontSendNotification);freeBtn.setToggleState(true,juce::dontSendNotification);smartMoveBtn.setToggleState(false,juce::dontSendNotification);rememberEditorPreferences();};snapBtn.setToggleState(true,juce::dontSendNotification);
        transferBtn.onClick=[this]{applyReferencePattern();};
        addAndMakeVisible(selectedInfo);addAndMakeVisible(monitorInfo);selectedInfo.setColour(juce::Label::textColourId,lime);monitorInfo.setColour(juce::Label::textColourId,lime);
        setupSlider(hitGain,0,100,1,100,"VELOCITY","%");hitGain.setTooltip("Velocity of selected hit");deleteBtn.setButtonText("REMOVE");duplicateBtn.setButtonText("DUPLICATE");resetHitBtn.setButtonText("RESET HIT");hitGain.onDragStart=[this]{if(validSelection())pushManual();};hitGain.onValueChange=[this]{if(wave.selected>=0&&wave.selected<int(hits.size())){hits[size_t(wave.selected)].gain=float(hitGain.getValue()/100);refreshAndPublish();}};
        duplicateBtn.onClick=[this]{if(wave.duplicate&&wave.selected>=0)wave.duplicate(wave.selected);};
        deleteBtn.onClick=[this]{if(wave.deleteHit&&wave.selected>=0)wave.deleteHit(wave.selected);};
        resetHitBtn.onClick=[this]{if(wave.resetHit&&wave.selected>=0)wave.resetHit(wave.selected);};
        addAndMakeVisible(refBpm);refBpm.setRange(60,200,.1);refBpm.setValue(128,juce::dontSendNotification);
        refBpm.setSliderStyle(juce::Slider::IncDecButtons);refBpm.setTextBoxStyle(juce::Slider::TextBoxLeft,false,75,24);
        refBpm.setTextValueSuffix(" BPM");refBpm.onValueChange=[this]{analyseReference();};
        addAndMakeVisible(kick);kick.setButtonText("SMART GRID LOCK");kick.setToggleState(true,juce::dontSendNotification);
        addAndMakeVisible(loopPreview);loopPreview.setToggleState(true,juce::dontSendNotification);
        addAndMakeVisible(removeKick);addAndMakeVisible(removeClap);
        addAndMakeVisible(smart);smart.setTooltip("Estimated stems: edit independently, with unassigned audio retained. Separation is experimental and may leave bleed. Turn off for whole-loop groove and dedicated grid removal.");smart.onClick=[this]{refresh();};
        addAndMakeVisible(zoomControl);addAndMakeVisible(panControl);addAndMakeVisible(fit);
        zoomControl.setRange(.5,32,.1);zoomControl.setSkewFactorFromMidPoint(2);zoomControl.setValue(1,juce::dontSendNotification);zoomControl.setSliderStyle(juce::Slider::LinearHorizontal);zoomControl.setTextBoxStyle(juce::Slider::TextBoxLeft,false,52,22);zoomControl.setTextValueSuffix("x");zoomControl.setTooltip("Zoom timeline");
        panControl.setRange(0,1,.001);panControl.setValue(0,juce::dontSendNotification);panControl.setSliderStyle(juce::Slider::LinearHorizontal);panControl.setTextBoxStyle(juce::Slider::NoTextBox,false,0,0);panControl.setTooltip("Scroll across sample");
        zoomControl.onValueChange=[this]{wave.zoom=zoomControl.getValue();patternView.zoom=zoomControl.getValue();wave.repaint();patternView.repaint();};
        panControl.onValueChange=[this]{wave.pan=panControl.getValue();patternView.pan=panControl.getValue();wave.repaint();patternView.repaint();};
        fit.onClick=[this]{zoomControl.setValue(1);panControl.setValue(0);};
        wave.navigate=[this](double z,double p){zoomControl.setValue(z);panControl.setValue(p);};
        addAndMakeVisible(hostSync);hostSync.setToggleState(proc.preferredSync(),juce::dontSendNotification);hostSync.onClick=[this]{rememberEditorPreferences();refresh();};hostSync.setTooltip("Follow project tempo for preview and export. Source BPM remains the original grid.");
        addAndMakeVisible(hostInfo);hostInfo.setColour(juce::Label::textColourId,lime);
        addAndMakeVisible(viewChoice);viewChoice.addItem("BOTH",1);viewChoice.addItem("WAVEFORM",2);viewChoice.addItem("LANES",3);viewChoice.setSelectedId(proc.preferredView()+1,juce::dontSendNotification);wave.viewMode=proc.preferredView();viewChoice.onChange=[this]{wave.viewMode=viewChoice.getSelectedId()-1;tabs[size_t(activeTab)].viewMode=wave.viewMode;wave.laneScroll=0;rememberEditorPreferences();wave.repaint();};
        addAndMakeVisible(smartMoveBtn);smartMoveBtn.onClick=[this]{wave.smartMove=true;snapEdit=true;wave.snap=true;smartMoveBtn.setToggleState(true,juce::dontSendNotification);snapBtn.setToggleState(false,juce::dontSendNotification);freeBtn.setToggleState(false,juce::dontSendNotification);rememberEditorPreferences();};
        if(proc.preferredMove()==1)smartMoveBtn.onClick();else if(proc.preferredMove()==2)freeBtn.onClick();
        addAndMakeVisible(hitSoloBtn);hitSoloBtn.onClick=[this]{if(!validSelection())return;auto id=hits[size_t(wave.selected)].eventId;soloHitId=soloHitId==id?0:id;monitorSolo=I::All;delta.setToggleState(false,juce::dontSendNotification);refresh();};
        addAndMakeVisible(hitMuteBtn);hitMuteBtn.onClick=[this]{if(!validSelection())return;pushManual();auto& h=hits[size_t(wave.selected)];h.muted=!h.muted;refreshAndPublish();};
        addAndMakeVisible(reclassChoice);reclassChoice.setTextWhenNothingSelected("RECLASSIFY");
        for(auto inst:laneTypes)reclassChoice.addItem(laneName(inst),int(inst)+1);
        reclassChoice.onChange=[this]{if(validSelection()&&reclassChoice.getSelectedId()>0)wave.changeInstrument(wave.selected,I(reclassChoice.getSelectedId()-1));};
        addAndMakeVisible(hitName);hitName.setColour(juce::Label::textColourId,lime);hitName.setEditable(false,true,false);hitName.setTooltip("Double-click to rename selected hit");hitName.onTextChange=[this]{if(validSelection()){pushManual();hits[size_t(wave.selected)].customName=hitName.getText().substring(0,40).toStdString();refresh();}};
        wave.duplicateDrag=[this](int i){if(i<0||i>=int(hits.size())||!validSelection())return -1;auto h=hits[size_t(i)];if(kick.getToggleState()&&groove::structuralHit(h,sr,bpm.getValue()))return -1;h.duplicate=true;h.eventId=nextEventId++;h.manualPosition=true;hits.push_back(h);return int(hits.size())-1;};
        removeKick.onClick=[this]{refresh();};removeClap.onClick=[this]{refresh();};
        clear.onClick=[this]{clearLoop();};restoreAll.onClick=[this]{restoreGroups();refresh();};
        loopPreview.onClick=[this]{proc.setLoopPlayback(loopPreview.getToggleState());};
        mode.onChange=[this]{if(mode.getSelectedId()==2)preset.setSelectedId(int(groove::Preset::TechHouseGroove)+1,juce::dontSendNotification);else if(mode.getSelectedId()==1)preset.setSelectedId(int(groove::Preset::House2026)+1,juce::dontSendNotification);refresh();};grid.onChange=[this]{refresh();};preset.onChange=[this]{
            const std::array<double,9> amounts={50,58,56,66.7,60,55,53,50,50};
            swing.setValue(amounts[size_t(std::max(0,preset.getSelectedId()-1))],juce::dontSendNotification);refresh();
        };
        profile.onChange=[this]{
            // Re-analysis changes stem ownership; avoid carrying a previous
            // lane's mute/solo or edited event IDs across that change.
            if(profile.getSelectedId()==7||knownHandModeApplied){
                proc.stop();restoreGroups();manualUndo.clear();manualRedo.clear();resetTimingState();
                hits.clear();alternateHits.clear();isolationActive=false;wave.selected=-1;
                smart.setToggleState(false,juce::dontSendNotification);
            }
            knownHandModeApplied=profile.getSelectedId()==7;
            analyse();
        };
        bpm.onValueChange=[this]{if(activeTab==2){refresh();return;}bpmStatus="Manual BPM";refresh(!bpm.isMouseButtonDown());};
        bpm.onDragEnd=[this]{refresh();};
        for(auto* slider:{&swing,&intensity,&human})slider->onValueChange=[this]{refresh();};
        sense.onDragEnd=[this]{analyse();};sense.onValueChange=[this]{if(!sense.isMouseButtonDown())analyse();};
        kick.onClick=[this]{refresh();};play.onClick=[this]{proc.play();};stop.onClick=[this]{proc.stop();};
        reset.onClick=[this]{if(activeTab!=0){patternActive=false;patternView.pattern=nullptr;rhythm={};shots.clear();undoHistory.clear();redoHistory.clear();}restoreGroups();for(auto* list:{&hits,&alternateHits}){list->erase(std::remove_if(list->begin(),list->end(),[](const auto& h){return h.duplicate;}),list->end());}for(auto* list:{&hits,&alternateHits})for(auto& h:*list){h.manualMs=0;h.manualPosition=false;h.locked=false;h.manualUnlock=false;h.deleted=false;h.muted=false;h.gain=1;h.customName.clear();if(h.sourceSlot>=0&&neural.valid){h.instrument=groove::stemInstrument(neural,size_t(h.sourceSlot));h.instrumentManual=false;}}wave.selected=-1;swing.setValue(50,juce::dontSendNotification);intensity.setValue(0,juce::dontSendNotification);human.setValue(0,juce::dontSendNotification);resetTimingState();refresh();};
        original.setClickingTogglesState(true);original.onClick=[this]{sourcePreview=original.getToggleState();refresh();};
        load.onClick=[this]{
            const bool isolated=activeTab==2&&juce::ModifierKeys::getCurrentModifiers().isShiftDown();
            chooser=std::make_unique<juce::FileChooser>(isolated?"Choose an isolated one-shot (experimental)":activeTab==2?"Choose a one-shot":"Choose a loop",juce::File{},"*.wav;*.aif;*.aiff;*.flac;*.mp3");
            auto safe=juce::Component::SafePointer<Editor>(this);
            chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles,[safe,isolated](const juce::FileChooser& f){if(safe&&f.getResult().existsAsFile())safe->loadFile(f.getResult(),isolated&&safe->activeTab==2?groove::DetectionContext::IsolatedOneShot:groove::DetectionContext::Default);});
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
        info.setText("Load a loop to begin",juce::dontSendNotification);refInfo.setText("Drop a reference loop",juce::dontSendNotification);
        setSize(1330,930);setResizable(true,true);setResizeLimits(1050,800,1600,1200);resetTimingState();setTab(0);hydrateSession();updateSettings();startTimer(40);
    }
    ~Editor()override{stopTimer();try{sessionSync.beginClose();}catch(...){/* cancellation and join remain mandatory */}if(job)job->cancel=true;if(worker.joinable())worker.join();workerToken.reset();proc.stop();setLookAndFeel(nullptr);}
    bool isInterestedInFileDrag(const juce::StringArray& files) override{return !files.isEmpty();}
    void filesDropped(const juce::StringArray& files,int x,int y)override{
        if(files.isEmpty()||busy())return;
        if(activeTab==2&&(loadRef.getBounds().contains(x,y)||refInfo.getBounds().contains(x,y)||refBpm.getBounds().contains(x,y)))
            loadReference(juce::File(files[0]));
        else loadFile(juce::File(files[0]));
    }
    void paint(juce::Graphics& g)override{
        g.fillAll(bg);g.setColour(lime);g.setFont(juce::FontOptions(30.f,juce::Font::bold));g.drawText("THE GROOVE",20,10,getWidth()-40,40,juce::Justification::centredLeft);
        g.setFont(12);g.setColour(muted);g.drawText("OFFGRID AUDIO  |  0.9.14",20,47,250,20,juce::Justification::centredLeft);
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
        if(activeTab==0&&!removalPreviewArea.isEmpty()){
            auto box=removalPreviewArea.toFloat();g.setColour(juce::Colour(0xff17201e));g.fillRoundedRectangle(box,4);
            auto inst=I(std::max(0,applyTo.getSelectedId()-1));bool deep=settings.deepRemove[size_t(inst)];
            g.setColour(muted);g.setFont(10.f);g.drawText("Removal envelope",removalPreviewArea.withWidth(104),juce::Justification::centredLeft);
            float l=box.getX()+112,rr=box.getRight()-5,top=box.getY()+5,bot=box.getBottom()-5;
            if(rr>l){juce::Path path;path.startNewSubPath(l,top);float zero=top+(bot-top)*float(removeAmount.getValue()/100.)*(deep?1.f:.50f);float width=(rr-l)/3.f;for(int i=0;i<3;++i){float x=l+i*width;path.lineTo(x+width*.2f,top);path.quadraticTo(x+width*.24f,top,x+width*.29f,zero);path.lineTo(x+width*.48f,zero);path.quadraticTo(x+width*.58f,zero,x+width*.78f,top);path.lineTo(x+width,top);}g.setColour(lime);g.strokePath(path,juce::PathStrokeType(1.6f));}
        }
        if(!outputArea.isEmpty()){
            g.setColour(juce::Colour(0xff202b28));g.fillRoundedRectangle(outputArea.toFloat(),7);
            auto box=outputArea.reduced(9);g.setColour(lime);g.setFont(12.f);
            g.drawText("FINAL SAMPLE",box.getX(),box.getY(),104,17,juce::Justification::centredLeft);
            if(!rendered.empty()){
                int x=previewWaveArea.getX(),y=previewWaveArea.getY(),w=previewWaveArea.getWidth(),h=previewWaveArea.getHeight();
                g.setColour(muted);g.drawText(juce::String(playback.seconds,2)+" / "+juce::String(playback.duration,2)+" s",box.getX(),box.getY()+20,112,20,juce::Justification::centredLeft);
                g.setColour(juce::Colour(0xff15201d));g.fillRoundedRectangle(float(x),float(y),float(w),float(h),3);
                auto& c=rendered.front();g.setColour(lime);
                for(int j=0;j<w;++j){int a=int(int64_t(j)*c.size()/w),b=std::max(a+1,int(int64_t(j+1)*c.size()/w));float p=0;for(int k=a;k<std::min(int(c.size()),b);++k)p=std::max(p,std::abs(c[size_t(k)]));g.setColour(double(j)/std::max(1,w)<playback.fraction?lime:muted.withAlpha(.55f));g.drawVerticalLine(x+j,y+h*.5f-p*h*.42f,y+h*.5f+p*h*.42f);}
            }
        }
    }
    void mouseDown(const juce::MouseEvent& e)override{if(previewWaveArea.contains(e.getPosition())&&!rendered.empty()){proc.seek(double(e.x-previewWaveArea.getX())/std::max(1,previewWaveArea.getWidth()));}}
    void resized()override{
        auto r=getLocalBounds().reduced(18);auto h=r.removeFromTop(50);generateTab.setBounds(h.removeFromRight(135).reduced(3,9));reTab.setBounds(h.removeFromRight(135).reduced(3,9));grooveTab.setBounds(h.removeFromRight(135).reduced(3,9));viewChoice.setBounds(h.removeFromRight(125).reduced(2,9));
        auto toolbar=r.removeFromTop(32);
        load.setBounds(toolbar.removeFromLeft(145));toolbar.removeFromLeft(6);
        clear.setBounds(toolbar.removeFromRight(112).reduced(2,0));reset.setBounds(toolbar.removeFromRight(63).reduced(2,0));
        stop.setBounds(toolbar.removeFromRight(60).reduced(2,0));original.setBounds(toolbar.removeFromRight(activeTab==2?0:88).reduced(2,0));play.setBounds(toolbar.removeFromRight(85).reduced(2,0));fileName.setBounds(toolbar);
        r.removeFromTop(8);auto nav=r.removeFromTop(30);
        fit.setBounds(nav.removeFromRight(55).reduced(2,1));zoomControl.setBounds(nav.removeFromRight(130).reduced(2,1));panControl.setBounds(nav.removeFromRight(145).reduced(2,1));
        if(activeTab!=2){showSelectedBtn.setBounds(nav.removeFromLeft(105).reduced(2,1));fullMix.setBounds(nav.removeFromLeft(78).reduced(2,1));snapBtn.setBounds(nav.removeFromLeft(57).reduced(2,1));smartMoveBtn.setBounds(nav.removeFromLeft(106).reduced(2,1));freeBtn.setBounds(nav.removeFromLeft(52).reduced(2,1));}
        hostSync.setBounds(nav.removeFromLeft(106).reduced(2,1));hostInfo.setBounds(nav);
        r.removeFromTop(3);int controls=activeTab==0?254:activeTab==1?164:200;
        auto main=r.removeFromTop(std::max(180,r.getHeight()-controls-95));wave.setBounds(main);patternView.setBounds(main);
        auto status=r.removeFromTop(23);restoreAll.setBounds(status.removeFromRight(110).reduced(2,1));markerInfo.setBounds(status.removeFromRight(std::min(300,status.getWidth()/3)));info.setBounds(status.removeFromLeft(status.getWidth()*2/3));if(activeTab==0)monitorInfo.setBounds(status);
        r.removeFromTop(5);
        removalPreviewArea={};
        if(activeTab!=2){
            auto hitRow=r.removeFromTop(32);
            hitName.setBounds(hitRow.removeFromLeft(std::max(90,hitRow.getWidth()/7)).reduced(2,1));
            hitSoloBtn.setBounds(hitRow.removeFromLeft(80).reduced(2,1));hitMuteBtn.setBounds(hitRow.removeFromLeft(80).reduced(2,1));deleteBtn.setBounds(hitRow.removeFromLeft(78).reduced(2,1));duplicateBtn.setBounds(hitRow.removeFromLeft(90).reduced(2,1));resetHitBtn.setBounds(hitRow.removeFromLeft(78).reduced(2,1));reclassChoice.setBounds(hitRow.removeFromLeft(130).reduced(2,1));hitGain.setBounds(hitRow.removeFromLeft(std::min(145,hitRow.getWidth()/2)).reduced(2,1));selectedInfo.setBounds(hitRow);
        }
        if(activeTab==0){
            auto top=r.removeFromTop(150);auto left=top.removeFromLeft(top.getWidth()*52/100).reduced(2,0);auto right=top.reduced(6,0);
            auto co=left.removeFromTop(19);juce::ignoreUnused(co);auto combos=left.removeFromTop(30);
            mode.setBounds(combos.removeFromLeft(90).reduced(3,0));
            profile.setBounds(combos.removeFromLeft(145).reduced(3,0));
            bassSubMute.setBounds(combos.removeFromLeft(135).reduced(3,0));
            preset.setBounds(combos.removeFromLeft(120).reduced(3,0));
            grid.setBounds(combos.removeFromLeft(75).reduced(3,0));
            applyTo.setBounds(combos.reduced(3,0));
            left.removeFromTop(25);auto sliders=left.removeFromTop(30);int kw=sliders.getWidth()/5;
            for(auto* c:{&bpm,&swing,&intensity,&human,&sense})c->setBounds(sliders.removeFromLeft(kw).reduced(3,0));
            left.removeFromTop(8);auto flags=left.removeFromTop(27);kick.setBounds(flags.removeFromLeft(140));removeKick.setBounds(flags.removeFromLeft(112));removeClap.setBounds(flags.removeFromLeft(112));
            auto buttons=right.removeFromTop(28);extractBtn.setBounds(buttons.removeFromRight(117).reduced(2,0));cleanOthersBtn.setBounds(buttons.removeFromRight(130).reduced(2,0));precisionBtn.setBounds(buttons.removeFromLeft(105).reduced(2,0));deepBtn.setBounds(buttons.removeFromLeft(115).reduced(2,0));
            right.removeFromTop(16);auto sliders2=right.removeFromTop(30);levelLabel.setBounds(sliders2.removeFromLeft(45));mixerGain.setBounds(sliders2.removeFromLeft(sliders2.getWidth()/2));removeLabel.setBounds(sliders2.removeFromLeft(60));removeAmount.setBounds(sliders2);
            right.removeFromTop(10);auto toggles=right.removeFromTop(30);protect.setBounds(toggles.removeFromLeft(155));delta.setBounds(toggles.removeFromLeft(110));quarterSidechain.setBounds(toggles.removeFromLeft(135));removalPreviewArea=right.removeFromTop(34).reduced(3);
            auto gg=r.removeFromTop(30);undoPattern.setBounds(gg.removeFromLeft(66));redoPattern.setBounds(gg.removeFromLeft(66));glueLabel.setBounds(gg.removeFromLeft(85));glue.setBounds(gg.removeFromLeft(170));glueInfo.setBounds(gg.removeFromLeft(210));loopPreview.setBounds(gg.removeFromLeft(145));
        }else if(activeTab==1){
            r.removeFromTop(23);auto opts=r.removeFromTop(31);profile.setBounds(opts.removeFromLeft(170).reduced(4,0));bassSubMute.setBounds(opts.removeFromLeft(140).reduced(4,0));applyTo.setBounds(opts.removeFromLeft(160).reduced(4,0));bpm.setBounds(opts.removeFromLeft(130).reduced(4,0));grid.setBounds(opts.removeFromLeft(100).reduced(4,0));monitorInfo.setBounds(opts);
            r.removeFromTop(8);auto edits=r.removeFromTop(28);kick.setBounds(edits.removeFromLeft(150));undoPattern.setBounds(edits.removeFromLeft(65));redoPattern.setBounds(edits.removeFromLeft(65));loopPreview.setBounds(edits.removeFromLeft(145));precisionBtn.setBounds(edits.removeFromLeft(90));deepBtn.setBounds(edits.removeFromLeft(110));protect.setBounds(edits.removeFromLeft(150));
        }else{
            auto referenceRow=r.removeFromTop(31);loadRef.setBounds(referenceRow.removeFromLeft(160));refBpm.setBounds(referenceRow.removeFromRight(120));transferBtn.setBounds(referenceRow.removeFromRight(160));refInfo.setBounds(referenceRow);
            r.removeFromTop(19);auto row=r.removeFromTop(31);int w=row.getWidth()/8;
            for(auto* c:{&patternClass,&patternStyle,&patternBars})c->setBounds(row.removeFromLeft(w).reduced(4,0));
            for(auto* c:{&bpm,&density,&complexity,&grooveAmount})c->setBounds(row.removeFromLeft(w).reduced(4,0));buildPattern.setBounds(row.reduced(3,0));
            r.removeFromTop(8);auto edits=r.removeFromTop(30);undoPattern.setBounds(edits.removeFromLeft(70));redoPattern.setBounds(edits.removeFromLeft(70));loopPreview.setBounds(edits.removeFromLeft(145));sourceAudition.setBounds(edits.removeFromLeft(120));creativeInfo.setBounds(edits);
        }
        outputArea=getLocalBounds().reduced(18).removeFromBottom(58);auto out=outputArea.reduced(7);drag.setBounds(out.removeFromRight(135));out.removeFromRight(5);save.setBounds(out.removeFromRight(105));
        out.removeFromLeft(115);previewWaveArea=out.removeFromLeft(std::max(100,out.getWidth()*55/100)).reduced(3,2);outputInfo.setBounds(out);
    }


};
juce::AudioProcessorEditor* Processor::createEditor(){return new Editor(*this);}
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new Processor();}
