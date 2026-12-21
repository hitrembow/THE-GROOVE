#ifdef NDEBUG
#undef NDEBUG
#endif
#include "OffgridEngine.h"
#include "EventRegions.h"
#include <cassert>
#include <cmath>
#include <algorithm>
#include <iostream>
using namespace groove;
namespace {
double err(const Audio& a,const Audio& b){double e=0;assert(a.size()==b.size());for(size_t c=0;c<a.size();++c){assert(a[c].size()==b[c].size());for(size_t i=0;i<a[c].size();++i)e=std::max(e,std::abs(double(a[c][i])-b[c][i]));}return e;}
Hit hit(int at,Instrument inst){Hit h;h.sample=at;h.instrument=inst;h.instrumentConfidence=.96f;return h;}
}
int main(){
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
    std::cout<<"PASS atomic regions: all 7 editing families, 44.1/48 kHz, shared export/move, duplicate, delete, bypass and overlap\n";
}
