#include "OffgridEngine.h"
#include "EventRegions.h"
#include "RhythmicContext.h"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace groove;
int main(){
    // Silence is a numerical invariant fixture, never a training recording.
    const double sr=44100;Audio silence(2,std::vector<float>(22050,0.f));
    for(int mode:{1,2,6,7,9,10,11,12}){
        auto r=separateAdaptive0102(silence,sr,{},false,55,mode);
        assert(r.valid);r=groupVisibleStems(silence,sr,128,std::move(r));
        auto hits=isolatedHits(r);assert(hits.empty());
        Settings s;s.bpm=128;s.strength=0;s.humanize=0;
        auto y=renderIsolated(silence,r,hits,sr,s);assert(y==silence);
        s.removeKick=true;assert(renderIsolated(silence,r,hits,sr,s)==silence);
    }
    auto invalid=separateAdaptive0102({},sr,{},false,55,9);assert(!invalid.valid);
    int progressCalls=0;auto cancelled=separateAdaptive0102(silence,sr,[&](float f){++progressCalls;return false;},false,55,9);assert(!cancelled.valid&&progressCalls>0);
    std::cout<<"adaptive: silence, exact bypass, no fabricated events, invalid and cancellation passed\n";
}
