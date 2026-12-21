#ifdef NDEBUG
#undef NDEBUG
#endif
#include "OffgridEngine.h"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace groove;
int main(){
    // Silence and invalid buffers only. No fabricated percussion/audio fixtures.
    Audio silent(2,std::vector<float>(48000,0.f));
    for(int onset:{0,1000,47999}){auto p=recogniseAt(silent,48000,onset);for(float q:p)assert(std::isfinite(q)&&q==0.f);}
    for(bool transfer:{false,true}){auto q=recogniseAt093Experimental(silent,48000,0,48000,transfer);for(float x:q)assert(std::isfinite(x)&&x==0.f);auto v=recogniseAt093Experimental({},44100,0,0,transfer);for(float x:v)assert(x==0.f);}
    for(auto v:{recogniseAt094Experimental(silent,48000,0,48000),recogniseAt094Experimental({},44100,0,0)})for(float x:v)assert(std::isfinite(x)&&x==0.f);
    for(auto v:{recogniseAt095Experimental(silent,48000,0,48000),recogniseAt095Experimental({},44100,0,0),recogniseAt095Experimental(silent,48000,-1,48000)})for(float x:v)assert(std::isfinite(x)&&x==0.f);
    assert(detectHandDrum096(silent,48000).empty());assert(detectHandDrum096({},44100).empty());assert(handDrumFrameScores096(silent,48000).empty());
    assert(detectHandDrum097(silent,48000).empty());assert(detectHandDrum097({},44100).empty());assert(handDrumFrameScores097(silent,48000).empty());
    assert(detectHandDrum097(silent,0).empty());
    auto nonfinite=silent;nonfinite[0][0]=NAN;assert(detectHandDrum097(nonfinite,48000).empty());
    auto kickEvidence=analyseKickPresence098(silent,48000);assert(!kickEvidence.allow&&kickEvidence.samples.empty());
    auto emptyKick=analyseKickPresence098({},44100);assert(!emptyKick.valid&&!emptyKick.allow);
    auto invalidKick=analyseKickPresence098(silent,0);assert(!invalidKick.valid&&!invalidKick.allow);
    auto nonfiniteKick=analyseKickPresence098(nonfinite,48000);assert(!nonfiniteKick.allow);
    auto invalid=recogniseAt({},44100,0);for(float q:invalid)assert(q==0.f);
    // Old classes without enough independent recordings remain callable and bounded.
    for(auto inst:modelClasses)assert(recognitionThreshold(inst)>=0&&recognitionThreshold(inst)<=1);
    std::cout<<"PASS recognition rejects silence and invalid buffers; thresholds finite\n";
}
