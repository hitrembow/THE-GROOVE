#pragma once
#include "OffgridEngine.h"
namespace groove {
struct PatternHit { double beat=0; float gain=1; bool locked=false; int voice=-1; };
struct RhythmPattern { std::vector<PatternHit> hits; double beats=4; bool learned=false; };
RhythmPattern transferPattern(const Audio&,double sr,double bpm,Instrument,const NeuralSeparation* separation=nullptr);
RhythmPattern fitPatternLength(const RhythmPattern&,int bars);
RhythmPattern generatePattern(Instrument,int bars,double density,double complexity,double groove,uint32_t seed,const RhythmPattern& preserve={},int style=0);
bool patternPhaseRisk(const Audio&,double sr,double bpm,const RhythmPattern&);
Audio renderPatternBank(const std::vector<Audio>& shots,double sr,double bpm,const RhythmPattern&,int exactSamples=0);
std::vector<Audio> slicePattern(const Audio&,double sr,const std::vector<Hit>&);
Audio resampleShot(const Audio&,double from,double to);
Audio extractShot(const Audio&,double sr,const NeuralSeparation*,Instrument);
Audio glueOutput(const Audio&,double sr,double amount,float& maxReductionDb);
void preventOvers(Audio&,float& reductionDb);
}
