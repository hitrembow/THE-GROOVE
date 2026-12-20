#pragma once
#include "GrooveEngine.h"
#include <functional>
namespace groove {
// Model classes are independent presence estimates, not calibrated probabilities.
inline constexpr std::array<Instrument,9> modelClasses{Instrument::OpenHat,Instrument::ClosedHat,Instrument::HiHat,Instrument::Shaker,Instrument::Clap,Instrument::Snare,Instrument::Conga,Instrument::Bongo,Instrument::Timbale};
using Presence = std::array<float,9>;
Presence recogniseAt(const Audio&,double sr,int onset,int nextOnset=-1);
float recognitionThreshold(Instrument);
struct NeuralSeparation {
    std::array<Audio,9> stems;
    bool valid=false;
};
NeuralSeparation separateExperimental(const Audio&,double sr,const std::function<bool(float)>& progress={});
// The residual is kept intact; subtraction is non-destructive and only applied
// when the user explicitly enables the experimental mask engine.
Audio removeNeural(const Audio&,const NeuralSeparation&,const Settings&);
}
