#pragma once
#include "OffgridEngine.h"
namespace groove {
enum class Interaction { Compatible, Nearby, Conflicting };
struct ContextEvent {
    uint64_t id=0; size_t index=0;
    Instrument family=Instrument::Unknown;
    int attack=0,begin=0,end=0;
    float energy=0,confidence=0;
    double gridOffsetMs=0;
};
struct ContextEdge {
    uint64_t a=0,b=0; int distance=0,overlap=0;
    bool sameFamily=false,exact=false,previousTail=false;
};
struct MoveAdvice {
    int sample=0; Interaction interaction=Interaction::Compatible;
    bool limited=false,layered=false,phaseRisk=false;
};
struct RhythmicContext {
    std::vector<ContextEvent> events;
    std::vector<ContextEdge> edges;
    double sr=44100,bpm=128; int length=0,divisions=4;
    void rebuild(const std::vector<Hit>&,const std::vector<int>&,int,double,double,int);
    MoveAdvice suggest(size_t selected,int requested,int origin,const std::vector<Hit>&,const NeuralSeparation*,bool smart,bool lock) const;
};
void assignContextMetadata(NeuralSeparation&,double sr,double bpm);
}
