#pragma once
#include "GrooveEngine.h"
#include <functional>
namespace groove {
// Model classes are independent presence estimates, not calibrated probabilities.
inline constexpr std::array<Instrument,15> modelClasses{Instrument::OpenHat,Instrument::ClosedHat,Instrument::HiHat,Instrument::Shaker,Instrument::Clap,Instrument::Snare,Instrument::Conga,Instrument::Bongo,Instrument::Timbale,Instrument::Kick,Instrument::Tom,Instrument::Crash,Instrument::Rimshot,Instrument::Clave,Instrument::Cowbell};
using Presence = std::array<float,15>;
enum class RecognitionWindow { Default, IsolatedOneShot };
struct RecognitionDiagnostics {
    bool valid=false, observesTail=false;
    int end=0, longerEnd=0;
    float closed=0;
    double tailRatio=0;
    Presence familyBlend{}, subtypeStage{}, candidateStage{}, finalStage{};
};
Presence recogniseAt(const Audio&,double sr,int onset,int nextOnset=-1,RecognitionDiagnostics* diagnostics=nullptr,RecognitionWindow window=RecognitionWindow::Default);
float recognitionThreshold(Instrument);
// Research only; 17 outputs include hat family, tambourine and hand-drum family.
std::array<float,17> recogniseAt093Experimental(const Audio&,double sr,int onset,int end,bool transfer);
std::array<float,17> recogniseAt094Experimental(const Audio&,double sr,int onset,int end);
std::array<float,17> recogniseAt095Experimental(const Audio&,double sr,int onset,int end);
// Research-only grouped detector, 220-sample frame hop at 44.1kHz.
std::vector<float> handDrumFrameScores096(const Audio&,double sr);
std::vector<Hit> detectHandDrum096(const Audio&,double sr);
std::vector<float> handDrumFrameScores097(const Audio&,double sr);
std::vector<Hit> detectHandDrum097(const Audio&,double sr);
struct KickEvidence098 { bool valid=false,allow=false; float maxScore=0; std::vector<int> samples; };
KickEvidence098 analyseKickPresence098(const Audio&,double sr);
KickEvidence098 analyseKickPresence099(const Audio&,double sr);
struct NeuralSeparation {
    std::array<Audio,15> stems;
    std::array<std::vector<Hit>,15> hits;
    std::array<bool,15> supported{};
    std::array<float,15> energyRatio{};
    bool valid=false;
    bool grouped=false;
    bool adaptive=false;
    int adaptiveMode=0;
};
// Presentation classes are independent of acoustic model output indices.
inline constexpr std::array<Instrument,7> editingClasses{Instrument::Kick,Instrument::HiHat,Instrument::Shaker,Instrument::Clap,Instrument::ClapGhost,Instrument::HandDrum,Instrument::Tom};
inline constexpr int residualSlot=8;
inline Instrument stemInstrument(const NeuralSeparation& r,size_t k){
    if(r.grouped&&k==residualSlot)return Instrument::Unknown;
    if(r.grouped&&k==5)return Instrument::ClapGhost;
    if(r.grouped&&k==6)return Instrument::HandDrum;
    return modelClasses[k];
}
NeuralSeparation groupVisibleStems(const Audio&,double sr,double bpm,NeuralSeparation);

NeuralSeparation separateExperimental(const Audio&,double sr,const std::function<bool(float)>& progress={},bool allowKick=true,double sensitivity=52,bool familyCandidate=false,int adaptiveMode=0);
NeuralSeparation separateAdaptive0102(const Audio&,double sr,const std::function<bool(float)>& progress,bool allowKick,double sensitivity,int mode=12);
// Research adapter. Keeps non-hand stems byte-for-byte unchanged, combines
// supported conga/bongo masks, and supplements the shared hit timeline.
NeuralSeparation groupHandDrumStems096(const Audio&,double sr,NeuralSeparation);
NeuralSeparation groupHandDrumStems097(const Audio&,double sr,NeuralSeparation);
 // Timelines are per separated stem; coincident instruments may be edited independently.
int sourceSlotFor(const NeuralSeparation&,const Hit&);
std::vector<Hit> isolatedHits(const NeuralSeparation&);
// Match only unambiguous raw attacks to compatible, non-residual stems.
void inheritRawClassification(NeuralSeparation&,const std::vector<Hit>& raw,double sr);
struct SwingEventDiagnostic {
    uint64_t eventId=0;
    Instrument instrument=Instrument::Unknown, acousticSubtype=Instrument::Unknown;
    double requestedOffset=0, appliedOffset=0; // milliseconds
    const char* blockedReason="none";
    int regionBegin=-1,regionEnd=-1,collisionPeerOnset=-1,collisionPeerSlot=-1;
    int overlapBeforeSamples=0,overlapAfterSamples=0;
    double safeOffsetMs=0;
};
std::vector<int> isolatedTargets(const std::vector<Hit>&,const NeuralSeparation&,int length,double sr,const Settings&,std::vector<SwingEventDiagnostic>* diagnostics=nullptr);
Audio renderIsolated(const Audio&,const NeuralSeparation&,const std::vector<Hit>&,double sr,const Settings&);
bool supportsInstrument(const NeuralSeparation&,Instrument);
// The residual is kept intact; subtraction is non-destructive and only applied
// when the user explicitly enables the experimental mask engine.
Audio removeNeural(const Audio&,const NeuralSeparation&,const Settings&);
}
