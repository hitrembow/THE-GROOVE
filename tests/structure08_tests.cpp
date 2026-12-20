#ifdef NDEBUG
#undef NDEBUG
#endif
#include "OffgridEngine.h"
#include <cassert>
#include <cmath>
#include <iostream>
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
    std::cout<<"PASS: timing coordinates, coincident class independence, unsupported stem, silence null (no synthetic instrument tests)\n";
}
