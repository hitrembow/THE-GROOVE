#pragma once
#include "GrooveEngine.h"
#include <functional>
namespace groove {
// Model classes are independent presence estimates, not calibrated probabilities.
inline constexpr std::array<Instrument,15> modelClasses{Instrument::OpenHat,Instrument::ClosedHat,Instrument::HiHat,Instrument::Shaker,Instrument::Clap,Instrument::Snare,Instrument::Conga,Instrument::Bongo,Instrument::Timbale,Instrument::Kick,Instrument::Tom,Instrument::Crash,Instrument::Rimshot,Instrument::Clave,Instrument::Cowbell};
using Presence = std::array<float,15>;
Presence recogniseAt(const Audio&,double sr,int onset,int nextOnset=-1);
float recognitionThreshold(Instrument);
// Research only; 17 outputs include hat family, tambourine and hand-drum family.
std::array<float,17> recogniseAt093Experimental(const Audio&,double sr,int onset,int end,bool transfer);
std::array<float,17> recogniseAt094Experimental(const Audio&,double sr,int onset,int end);
std::array<float,17> recogniseAt095Experimental(const Audio&,double sr,int onset,int end);
struct NeuralSeparation {
    std::array<Audio,15> stems;
    std::array<std::vector<Hit>,15> hits;
    std::array<bool,15> supported{};
    std::array<float,15> energyRatio{};
    bool valid=false;
};
NeuralSeparation separateExperimental(const Audio&,double sr,const std::function<bool(float)>& progress={},bool allowKick=true,double sensitivity=52);
// Timelines are per separated stem; coincident instruments may be edited independently.
std::vector<Hit> isolatedHits(const NeuralSeparation&);
std::vector<int> isolatedTargets(const std::vector<Hit>&,const NeuralSeparation&,int length,double sr,const Settings&);
Audio renderIsolated(const Audio&,const NeuralSeparation&,const std::vector<Hit>&,double sr,const Settings&);
bool supportsInstrument(const NeuralSeparation&,Instrument);
// The residual is kept intact; subtraction is non-destructive and only applied
// when the user explicitly enables the experimental mask engine.
Audio removeNeural(const Audio&,const NeuralSeparation&,const Settings&);
}
