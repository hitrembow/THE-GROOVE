#pragma once
#include "GrooveEngine.h"
#include <functional>
namespace groove {
// Model classes are independent presence estimates, not calibrated probabilities.
inline constexpr std::array<Instrument,8> modelClasses{Instrument::Kick,Instrument::HiHat,Instrument::Shaker,Instrument::Conga,Instrument::Bongo,Instrument::Timbale,Instrument::Clap,Instrument::Unknown};
using Presence = std::array<float,8>;
Presence recogniseAt(const Audio&,double sr,int onset);
struct NeuralSeparation {
    std::array<Audio,7> stems;
    bool valid=false;
};
NeuralSeparation separateExperimental(const Audio&,double sr,const std::function<bool(float)>& progress={});
// The residual is kept intact; subtraction is non-destructive and only applied
// when the user explicitly enables the experimental mask engine.
Audio removeNeural(const Audio&,const NeuralSeparation&,const Settings&);
}
