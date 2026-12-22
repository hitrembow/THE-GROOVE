#pragma once
#include "OffgridEngine.h"
#include "EventRegions.h"
#include "RhythmicContext.h"
#include <algorithm>
#include <cmath>

namespace groove {
// Explicit caller declaration only. This is not a recognition classifier.
// In this mode a hand-percussion-only file stays full-band and stereo.
// Do not use this route automatically on uncertain or mixed loops.
inline NeuralSeparation knownHandLoop(const Audio& a,double sr,double bpm,double sensitivity){
    NeuralSeparation r;
    if(a.empty()||a[0].empty()||!std::isfinite(sr)||sr<8000||sr>192000||
        !std::isfinite(bpm)||bpm<=0||std::any_of(a.begin(),a.end(),[&](const auto& ch){return ch.size()!=a[0].size();}))return r;
    for(const auto& ch:a)for(float v:ch)if(!std::isfinite(v))return r;
    auto hits=detect(a,sr,Profile::Auto,sensitivity);
    auto more=detect(a,sr,Profile::Percussion,sensitivity,true);
    // Supplement weak fresh articulations from the original full-band
    // audio; reject near duplicates and tails in the shared region builder.
    for(const auto& h:more)if(std::none_of(hits.begin(),hits.end(),[&](const Hit& e){return std::abs(e.sample-h.sample)<.014*sr;}))hits.push_back(h);
    for(auto& h:hits){
        h.instrument=Instrument::HandDrum;
        h.acousticSubtype=Instrument::HandDrum;
        h.intrinsicGridLock=false;h.gridProtected=false;h.sourceSlot=-1;h.eventId=0;
        // The family is a user declaration, not a probability.
        h.instrumentConfidence=0.f;h.instrumentManual=true;
    }
    buildEventRegions(a,sr,hits,true);
    if(hits.empty())return r;
    r.valid=true;r.grouped=true;r.adaptive=false;
    r.stems[6]=a;r.hits[6]=std::move(hits);
    r.supported[6]=true;r.energyRatio[6]=1.f;
    assignContextMetadata(r,sr,bpm);
    return r;
}
}
