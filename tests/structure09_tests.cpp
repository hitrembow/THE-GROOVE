#ifdef NDEBUG
#undef NDEBUG
#endif
#include "OffgridEngine.h"
#include "CreativeEngine.h"
#include "BassSubDetector.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
using namespace groove;
int main(){
    static_assert(modelClasses.size()==15);
    Settings s;s.strength=0;s.freeMode=false;Hit h;h.sample=6000;h.instrument=Instrument::Conga;
    std::vector<Hit> hits{h};auto t=targets(hits,44100,44100.,s);assert(t.size()==1&&t[0]==6000);
    NeuralSeparation r;r.valid=true;r.supported[6]=true;
    r.supported[7]=true;Hit b=h;b.instrument=Instrument::Bongo;hits.push_back(b);
    s.freeMode=true;s.applyTo=Instrument::Conga;hits[0].manualMs=20.;
    auto d=isolatedTargets(hits,r,44100,44100.,s);
    assert(d[0]==6882&&d[1]==6000);
    s.independentTiming=true;s.globalTiming.enabled=true;s.globalTiming.freeMode=true;
    s.stemTiming[size_t(Instrument::Conga)]=s.globalTiming;
    s.stemTiming[size_t(Instrument::Bongo)]=s.globalTiming;
    hits[1].manualMs=-10.;s.applyTo=Instrument::Bongo;
    d=isolatedTargets(hits,r,44100,44100.,s);
    assert(d[0]==6882&&d[1]==5559); // independent coincident marker coordinates
    assert(supportsInstrument(r,Instrument::Conga)&&!supportsInstrument(r,Instrument::Kick));
    Audio silence(2,std::vector<float>(2048,0.f));r.stems[6]=silence;r.stems[7]=silence;
    assert(renderIsolated(silence,r,hits,44100.,s)==silence);
    auto p=generatePattern(Instrument::Bongo,2,.7,.5,.75,123);
    auto q=generatePattern(Instrument::Bongo,2,.7,.5,.75,123);
    assert(p.learned&&p.beats==8&&p.hits.size()==q.hits.size()&&!p.hits.empty());
    for(size_t i=0;i<p.hits.size();++i)assert(p.hits[i].beat==q.hits[i].beat&&p.hits[i].gain==q.hits[i].gain);
    p.hits[0].locked=true;auto p2=generatePattern(Instrument::Bongo,2,.8,.8,.8,124,p);
    bool locked=false;for(auto& x:p2.hits)if(x.locked&&x.beat==p.hits[0].beat)locked=true;assert(locked);
    Audio noAudio=renderPatternBank({silence},44100,128,p);
    assert(noAudio[0].size()==size_t(std::round(8*60./128*44100)));
    for(auto& c:noAudio)for(float x:c)assert(x==0);
    Audio edgeShot(1,std::vector<float>(800,.5f));
    RhythmPattern edgePattern;edgePattern.beats=.1;edgePattern.hits={{0,.8f,false,-1}};
    auto edgeLoop=renderPatternBank({edgeShot},8000,120,edgePattern);
    assert(edgeLoop.size()==1&&edgeLoop[0].size()==400);
    assert(std::abs(edgeLoop[0].front()-edgeLoop[0].back())<1e-7f);
    assert(edgeLoop[0].front()==0&&edgeLoop[0].back()==0);
    assert(std::abs(edgeLoop[0][200]-.4f)<1e-6f);
    Audio bassTone(1,std::vector<float>(18000));
    for(size_t i=0;i<bassTone[0].size();++i)bassTone[0][i]=.5f*std::sin(2*3.141592653589793*55*i/12000.);
    const float bassSample=bassTone[0][1234];
    auto bassRegions=detectBassSubRegions(bassTone,12000,false);
    assert(!bassRegions.empty()&&bassRegions[0].begin==0&&bassRegions[0].end<=int(bassTone[0].size()));
    assert(!bassRegions[0].experimental&&bassTone[0][1234]==bassSample);
    assert(safePitchFallScore(0.0,55.0)==0.0);
    assert(safePitchFallScore(55.0,0.0)==0.0);
    assert(safePitchFallScore(std::numeric_limits<double>::infinity(),55.0)==0.0);
    assert(std::isfinite(safePitchFallScore(55.0,110.0)));
    Audio bassMuteAudio(2,std::vector<float>(1000,1.f));
    const auto bassMuteOriginal=bassMuteAudio;
    muteBassSubRegions(bassMuteAudio,{{100,900,false}},1000,1000.);
    assert(bassMuteAudio[0][99]==1.f&&bassMuteAudio[0][100]==1.f);
    assert(bassMuteAudio[0][105]>.49f&&bassMuteAudio[0][105]<.51f);
    assert(bassMuteAudio[0][500]==0.f&&bassMuteAudio[1][500]==0.f);
    assert(bassMuteAudio[0][895]>.49f&&bassMuteAudio[0][895]<.51f);
    assert(bassMuteAudio[0][900]==1.f&&bassMuteOriginal[0][500]==1.f);
    float gr=-1;assert(glueOutput(silence,44100,100,gr)==silence&&gr==0);
    std::cout<<"PASS: deterministic patterns, locked event, exact length, silence render and compression bypass\n";
    std::cout<<"PASS: timing coordinates, coincident class independence, unsupported stem, silence null (no synthetic instrument tests)\n";
}
