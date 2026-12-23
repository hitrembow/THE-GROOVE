#ifdef NDEBUG
#undef NDEBUG
#endif
#include "RhythmicContext.h"
#include "EventRegions.h"
#include "ResidualCleanup.h"
#include "CreativeEngine.h"
#include <cassert>
#include <cmath>
#include <algorithm>
#include <iostream>
using namespace groove;
int main(){
    double sr=48000,bpm=120;int n=48000;
    Audio zero(2,std::vector<float>(n)),a=zero,b=zero;
    // Structural arithmetic fixtures, not synthetic training instruments.
    for(int j=2000;j<8000;++j){a[0][j]=.1f;a[1][j]=.05f;}
    for(int j=2000;j<30000;++j){b[0][j]=.04f;b[1][j]=.03f;}
    Audio mix=a;for(int c=0;c<2;++c)for(int j=0;j<n;++j)mix[c][j]+=b[c][j];
    NeuralSeparation r;r.valid=r.grouped=true;r.stems[4]=a;r.stems[residualSlot]=b;r.supported[4]=r.supported[residualSlot]=true;
    Hit x;x.sample=2200;x.instrument=Instrument::Clap;x.instrumentConfidence=.99;
    x.regionBegin=2000;x.regionEnd=8000;x.regionFadeIn=0;x.regionFadeOut=0;
    Hit y=x;y.instrument=Instrument::Unknown;y.regionEnd=30000;
    r.hits[4]={x};r.hits[residualSlot]={y};assignContextMetadata(r,sr,bpm);
    auto h=isolatedHits(r);assert(h.size()==2&&h[0].eventId!=h[1].eventId);
    Settings s;s.bpm=bpm;s.strength=0;s.gridLock=false;
    assert(renderIsolated(mix,r,h,sr,s)==mix);
    auto others=s;others.soloInstrument=Instrument::Unknown;assert(renderIsolated(mix,r,h,sr,others)==b);
    auto mute=s;mute.stemGain[size_t(Instrument::Unknown)]=0;
    auto err=[](const Audio& u,const Audio& v){double e=0;for(size_t c=0;c<u.size();++c)for(size_t j=0;j<u[c].size();++j)e=std::max(e,std::abs(double(u[c][j])-v[c][j]));return e;};
    assert(err(renderIsolated(mix,r,h,sr,mute),a)<1e-7);
    auto it=std::find_if(h.begin(),h.end(),[](auto& v){return v.instrument==Instrument::Unknown;});assert(it!=h.end());int ix=int(it-h.begin());
    auto id=it->eventId;it->instrument=Instrument::HandDrum;it->instrumentManual=true;
    assert(renderIsolated(mix,r,h,sr,s)==mix);
    others.soloInstrument=Instrument::HandDrum;assert(err(renderIsolated(mix,r,h,sr,others),b)<1e-7);
    others.soloInstrument=Instrument::All;others.soloEvent=id;assert(err(renderIsolated(mix,r,h,sr,others),b)<1e-7);
    it->muted=true;assert(err(renderIsolated(mix,r,h,sr,s),a)<1e-7);it->muted=false;
    auto d=isolatedTargets(h,r,n,sr,s);
    RhythmicContext ctx;ctx.rebuild(h,d,n,sr,bpm,4);assert(ctx.events.size()==2&&!ctx.edges.empty());
    auto free=ctx.suggest(ix,12001,2200,h,&r,false,false);assert(free.sample==12001);
    auto smart=ctx.suggest(ix,n-1,2200,h,&r,true,false);assert(smart.sample>=0&&smart.sample<n);auto tight=h;tight[ix].instrument=Instrument::Shaker;auto limited=ctx.suggest(ix,n-1,2200,tight,&r,true,false);assert(limited.limited);
    auto deep=s;deep.removeClap=true;deep.deepRemove[size_t(Instrument::Clap)]=true;deep.protectOthers=false;
    auto removed=renderIsolated(mix,r,h,sr,deep);
    assert(std::abs(removed[0][2400])<.015f);
    assert(removed[0][12000]==mix[0][12000]);
    auto quarterDeep=deep;quarterDeep.quarterNoteSidechain=true;
    auto quarterRemoved=renderIsolated(mix,r,h,sr,quarterDeep);
    assert(quarterRemoved[0][12000]<removed[0][12000]);
    assert(std::abs(quarterRemoved[0][27000]-mix[0][27000])<1e-6);
    Hit target;target.regionBegin=2000;target.regionEnd=5000;
    Hit residual;residual.regionBegin=2100;residual.regionEnd=4000;
    assert(residualEventMatchesTarget(residual,target,n));
    residual.regionBegin=4800;residual.regionEnd=5800;
    assert(!residualEventMatchesTarget(residual,target,n));
    residual.regionBegin=5000;residual.regionEnd=5500;
    assert(!residualEventMatchesTarget(residual,target,n));
    residual.regionBegin=-1;residual.regionEnd=-1;
    assert(!residualEventMatchesTarget(residual,target,n));
    auto precision=s;precision.removeClap=true;assert(err(renderIsolated(mix,r,h,sr,precision),b)<1e-7);
    RhythmPattern p;p.beats=4;p.hits={{.09,.5f,false},{1.31,.8f,false}};auto pattern=fitPatternLength(p,4);assert(pattern.beats==16&&pattern.hits.size()==8&&std::abs(pattern.hits[2].beat-4.09)<1e-9);
    auto stretch=adaptTempo(mix,sr,120,128,{2200});assert(stretch[0].size()==45000&&stretch[1].size()==45000);
    assert(adaptTempo(mix,sr,120,120)==mix);
    std::cout<<"PASS contextual identities, editable residual, reclassify/solo/mute, residual cleanup overlap, quarter-note Deep sidechain, Deep vs Precision, transfer length, tempo output\n";
}
