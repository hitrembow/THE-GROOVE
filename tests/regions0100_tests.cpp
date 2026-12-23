#ifdef NDEBUG
#undef NDEBUG
#endif
#include "OffgridEngine.h"
#include "EventRegions.h"
#include "StateJsonValidator.h"
#include "StatePersistenceBridge.h"
#include <cassert>
#include <cmath>
#include <algorithm>
#include <iostream>
using namespace groove;
void testStatePersistenceBridge();
namespace {
double err(const Audio& a,const Audio& b){double e=0;assert(a.size()==b.size());for(size_t c=0;c<a.size();++c){assert(a[c].size()==b[c].size());for(size_t i=0;i<a[c].size();++i)e=std::max(e,std::abs(double(a[c][i])-b[c][i]));}return e;}
Hit hit(int at,Instrument inst){Hit h;h.sample=at;h.instrument=inst;h.instrumentConfidence=.96f;return h;}
tgstate::Bytes pcm24Wave(std::uint32_t frames,std::uint32_t rate){
    tgstate::Bytes bytes;
    auto u16=[&](std::uint16_t v){bytes.push_back(std::uint8_t(v));bytes.push_back(std::uint8_t(v>>8));};
    auto u32=[&](std::uint32_t v){for(int i=0;i<4;++i)bytes.push_back(std::uint8_t(v>>(8*i)));};
    const auto dataBytes=frames*3;
    for(char c:std::string("RIFF"))bytes.push_back(std::uint8_t(c));
    u32(36+dataBytes);
    for(char c:std::string("WAVEfmt "))bytes.push_back(std::uint8_t(c));
    u32(16);u16(1);u16(1);u32(rate);u32(rate*3);u16(3);u16(24);
    for(char c:std::string("data"))bytes.push_back(std::uint8_t(c));
    u32(dataBytes);bytes.resize(44+dataBytes,0);
    return bytes;
}
}
int main(){
    testStatePersistenceBridge();
    // Structural fixtures on silence and arbitrary numeric buffers, not
    // generated instruments or training data. Real recording tests external.
    for(double sr:{44100.,48000.}){
        int n=int(sr),at=int(sr*.12),second=int(sr*.36);
        Audio zero(2,std::vector<float>(n));
        for(auto inst:editingClasses){
            std::vector<Hit> h{hit(at,inst),hit(at+1,inst),hit(second,inst)};
            buildEventRegions(zero,sr,h);
            assert(h.size()==2);
            for(auto& q:h){auto reg=eventRegion(q);assert(reg.valid(n)&&reg.begin<=q.sample&&reg.end>q.sample);}
            // Overlap partition is complementary and never double claims a sample.
            auto a=eventRegion(h[0]),b=eventRegion(h[1]);
            for(int j=b.begin;j<a.end;++j)assert(std::abs(eventRegionWeight(a,j)+eventRegionWeight(b,j)-1.f)<2.e-6f);
            // Use an arbitrary numeric buffer to assert exact move/copy arithmetic.
            Audio stem=zero;
            for(int j=a.begin;j<a.end;++j){stem[0][j]=float((j%13)-6)*.001f;stem[1][j]=-stem[0][j]*.3f;}
            NeuralSeparation r;r.valid=r.grouped=true;
            size_t k=0;while(k<15&&stemInstrument(r,k)!=inst)++k;assert(k<15);
            r.stems[k]=stem;r.hits[k]=h;r.supported[k]=true;
            Settings s;s.bpm=120;s.strength=0;s.freeMode=true;s.manualEdit=true;s.gridLock=false;
            assert(renderIsolated(stem,r,h,sr,s)==stem);
            auto shot=extractEventRegion(stem,h[0],sr);assert(int(shot[0].size())==a.end-a.begin);
            // Move, duplicate, delete, export all use the same immutable slice.
            auto moved=h;int delta=int(sr*.4);moved[0].manualMs=delta*1000./sr;
            auto actual=renderIsolated(stem,r,moved,sr,s),expect=stem;
            for(size_t c=0;c<stem.size();++c)for(int j=a.begin;j<a.end;++j){float v=shot[c][j-a.begin];expect[c][j]-=v;expect[c][(j+delta)%n]+=v;}
            assert(err(actual,expect)<1e-7);
            auto copy=h;auto dupe=moved[0];dupe.duplicate=true;copy.push_back(dupe);
            expect=stem;for(size_t c=0;c<stem.size();++c)for(int j=a.begin;j<a.end;++j)expect[c][(j+delta)%n]+=shot[c][j-a.begin];
            assert(err(renderIsolated(stem,r,copy,sr,s),expect)<1e-7);
            copy=h;copy[0].deleted=true;expect=stem;
            for(size_t c=0;c<stem.size();++c)for(int j=a.begin;j<a.end;++j)expect[c][j]-=shot[c][j-a.begin];
            assert(err(renderIsolated(stem,r,copy,sr,s),expect)<1e-7);
            // Deleting another marker must not extend or shorten a region.
            auto withoutSecond=moved;withoutSecond.pop_back();assert(err(renderIsolated(stem,r,withoutSecond,sr,s),actual)<1e-7);
            moved[0].manualMs=-10000;auto dest=isolatedTargets(moved,r,n,sr,s);assert(dest[0]==0);assert(renderIsolated(stem,r,moved,sr,s)[0].size()==size_t(n));
        }
    }
    // A clipped edge is faded at the destination, not left as an orphan at
    // its original location. Same edge treatment in exported one-shot.
    Hit edge=hit(0,Instrument::HandDrum);edge.regionBegin=0;edge.regionEnd=1000;
    Audio edgeBuffer(2,std::vector<float>(1000,.2f));auto edgeShot=extractEventRegion(edgeBuffer,edge,48000);
    assert(edgeShot[0].front()==0&&edgeShot[0].back()==0);
    assert(edgeShot[0][500]==edgeBuffer[0][500]);
    assert(eventRegionWeight(eventRegion(edge),0)==1.f&&eventRegionWeight(eventRegion(edge),999)==1.f);
    // A moved event retains its original source frame and immutable full
    // region; the destination offset and lock survive the session codec.
    tgstate::State state;
    state.legacyOnly=false;
    state.wave=pcm24Wave(64,44100);
    tgstate::Marker marker;
    marker.id=42;marker.frame=20;marker.instrument=std::uint32_t(Instrument::HandDrum);
    marker.flags=tgstate::MarkerFlags::Locked|tgstate::MarkerFlags::ManualPosition|
                 tgstate::MarkerFlags::IsolatedOrigin;
    state.markers.push_back(marker);
    state.sessionJson="{\"emptySession\":false,\"editCounter\":8,\"activeTab\":1,"
        "\"isolationActive\":true,\"quarterNoteSidechain\":true,\"bassSubMuted\":true,\"sourceDisplayName\":\"loop\",\"sourceSampleRate\":44100,"
        "\"sourceFrameCount\":64,\"hits\":[{\"id\":42,\"isolatedOrigin\":true,"
        "\"manualMs\":7.5,\"locked\":true,\"regionBegin\":12,\"regionEnd\":40,"
        "\"regionFadeIn\":2,\"regionFadeOut\":4,\"sourceSlot\":5}]}";
    tgstate::Bytes encoded;
    assert(tgstate::serialize(state,encoded));
    tgstate::State restored;
    assert(tgstate::deserialize(encoded.data(),encoded.size(),restored));
    tgstate::SessionJsonFields fields;
    assert(tgstate::validateSessionJson(restored.sessionJson,fields));
    assert(restored.markers.size()==1&&restored.markers[0].frame==20);
    assert(fields.hits.size()==1&&fields.hits[0].manualMs==7.5&&fields.hits[0].locked);
    assert(fields.quarterNoteSidechain==true);
    assert(fields.bassSubMuted==true);
    assert(fields.hits[0].regionBegin==12&&fields.hits[0].regionEnd==40);
    assert(fields.hits[0].regionFadeIn==2&&fields.hits[0].regionFadeOut==4);
    assert(tgstate::preserveHitOnReconstruction(restored.markers[0],fields.hits[0]));
    {
        auto inactive=state;
        inactive.wave.back()=1;
        tgstate::Bytes independent,shared;
        assert(tgstate::serialize(inactive,independent));
        assert(tgstate::serialize(inactive,shared,true));
        assert(shared.size()+inactive.wave.size()==independent.size());
        auto parent=state;
        parent.tabs.push_back({0,0,independent});
        tgstate::Bytes withSecond;
        assert(tgstate::serialize(parent,withSecond));
        tgstate::State reopened;
        assert(tgstate::deserialize(withSecond.data(),withSecond.size(),reopened));
        std::array<tgstate::State,2> children;
        std::array<bool,2> present{};
        assert(tgstate::decodeSavedTabs(reopened,children,present));
        assert(present[0]&&!present[1]&&children[0].wave==inactive.wave);
        assert(children[0].markers[0].flags==marker.flags);
        tgstate::SessionJsonFields childFields;
        assert(tgstate::validateSessionJson(children[0].sessionJson,childFields));
        assert(childFields.hits[0].manualMs==7.5&&childFields.hits[0].regionEnd==40);

        parent.tabs={{0,1,shared}};
        assert(tgstate::serialize(parent,withSecond));
        assert(tgstate::deserialize(withSecond.data(),withSecond.size(),reopened));
        assert(tgstate::decodeSavedTabs(reopened,children,present));
        assert(children[0].wave==parent.wave);

        parent.tabs={{0,0,independent},{1,2,shared}};
        assert(tgstate::serialize(parent,withSecond));
        assert(tgstate::deserialize(withSecond.data(),withSecond.size(),reopened));
        assert(tgstate::decodeSavedTabs(reopened,children,present));
        assert(present[0]&&present[1]&&children[0].wave==children[1].wave);
        tgstate::State emptyParent;
        emptyParent.sessionJson="{\"emptySession\":true,\"editCounter\":1,\"activeTab\":2,\"hits\":[]}";
        emptyParent.tabs=parent.tabs;
        assert(tgstate::serialize(emptyParent,withSecond));
        assert(tgstate::deserialize(withSecond.data(),withSecond.size(),reopened));
        assert(reopened.wave.empty()&&tgstate::decodeSavedTabs(reopened,children,present));
        assert(present[0]&&present[1]&&children[0].wave==inactive.wave&&children[1].wave==inactive.wave);
        parent.tabs={{0,2,shared}};
        assert(!tgstate::decodeSavedTabs(parent,children,present));
        parent.tabs={{0,0,tgstate::Bytes{1,2,3}}};
        assert(!tgstate::decodeSavedTabs(parent,children,present));
    }
    auto legacyJson=restored.sessionJson;
    const auto option=legacyJson.find(",\"quarterNoteSidechain\":true");
    assert(option!=std::string::npos);
    legacyJson.erase(option,std::string(",\"quarterNoteSidechain\":true").size());
    const auto muteOption=legacyJson.find(",\"bassSubMuted\":true");
    assert(muteOption!=std::string::npos);
    legacyJson.erase(muteOption,std::string(",\"bassSubMuted\":true").size());
    tgstate::SessionJsonFields legacyFields;
    assert(tgstate::validateSessionJson(legacyJson,legacyFields));
    assert(!legacyFields.quarterNoteSidechain.value_or(false));
    assert(!legacyFields.bassSubMuted.value_or(false));
    auto invalidOption=restored.sessionJson;
    const auto trueOption=invalidOption.find(",\"quarterNoteSidechain\":true");
    assert(trueOption!=std::string::npos);
    invalidOption.replace(trueOption,std::string(",\"quarterNoteSidechain\":true").size(),
                          ",\"quarterNoteSidechain\":1");
    tgstate::SessionJsonFields invalidFields;
    assert(!tgstate::validateSessionJson(invalidOption,invalidFields));
    auto invalidBassMute=restored.sessionJson;
    const auto bassMuteOption=invalidBassMute.find(",\"bassSubMuted\":true");
    assert(bassMuteOption!=std::string::npos);
    invalidBassMute.replace(bassMuteOption,std::string(",\"bassSubMuted\":true").size(),
                            ",\"bassSubMuted\":1");
    assert(!tgstate::validateSessionJson(invalidBassMute,invalidFields));
    std::cout<<"PASS atomic regions: all 7 editing families, 44.1/48 kHz, shared export/move, duplicate, delete, bypass and overlap\n";
}
