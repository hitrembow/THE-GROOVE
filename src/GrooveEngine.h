#pragma once
#include <vector>
#include <cstddef>
#include <cstdint>
#include <array>
#include <optional>
#include <string>

namespace groove {
using Audio = std::vector<std::vector<float>>;
enum class Profile { Auto, Hats, Shakers, Percussion };
enum class Instrument { All, Unknown, Kick, HiHat, Shaker, Conga, Bongo, Timbale, HandDrum, TopPerc, Clap, OpenHat, ClosedHat, Snare, Tom, Crash, Rimshot, Clave, Cowbell, ClapGhost, Count };
const char* instrumentName(Instrument);
const char* instrumentShort(Instrument);
bool instrumentMatches(Instrument filter,Instrument actual);
using InstrumentFeatures = std::array<double,21>;
InstrumentFeatures instrumentFeatures(const Audio&,double sr,int onset);
// Pure/harmonic sub-bass tone (no stroke noise above 1 kHz, near-zero spectral
// flatness, low peak). Hand-drum labels are withheld; kick logic is not involved.
bool tonalLowGuard(const Audio&,double sr,int onset);

enum class Preset { Straight, Underground, Latin, UKShuffle, Funky, Loose, Tight, House2026, TechHouseGroove };
struct GrooveMap {
    std::array<double,16> offsets{};       // fraction of a sixteenth, relative to reference phase
    std::array<double,16> confidence{};    // 0..1, heuristic evidence, not probability
    std::array<int,16> observations{};
    double referenceBpm=128, phaseMs=0;
    int hitsUsed=0;
    bool valid=false;
};
struct Hit {
    int sample = 0;
    float confidence = 0, bass = 0;
    bool locked = false;
    double manualMs = 0;
    Instrument instrument=Instrument::Unknown;
    float instrumentConfidence=0;
    bool instrumentManual=false;
    bool gridProtected=false, manualUnlock=false, deleted=false, duplicate=false;
    bool intrinsicGridLock=false; // retained when grouping open hats / backbeat drums
    Instrument acousticSubtype=Instrument::Unknown;
    float gain=1.f;
    std::array<float,15> classPresence{};
    int regionBegin=-1,regionEnd=-1,regionFadeIn=0,regionFadeOut=0; // source-space atomic event
    uint64_t eventId=0; // stable through moves, undo and classification
    int sourceSlot=-1; // immutable estimated audio ownership, not display category
    bool muted=false,manualPosition=false;
    std::string customName;
    float attackRms=0;
    double gridOffsetMs=0;
};
struct StemTiming {
    double swing=58,strength=85,humanize=0;
    int divisions=4;
    bool freeMode=false,referenceMode=false,enabled=false;
    Preset preset=Preset::Underground;
};
struct Settings {
    double bpm = 128, swing = 58, strength = 85, humanize = 0;
    int divisions = 4; // subdivisions per quarter note (4=1/16)
    bool freeMode = false, referenceMode = false, lockKicks = true, allowBassLock=true;
    GrooveMap reference;
    bool removeKick=false, removeClap=false, lockClaps=true;
    bool gridLock=true, manualEdit=false;
    std::array<bool,size_t(Instrument::Count)> deepRemove{};
    std::array<bool,size_t(Instrument::Count)> removed{};
    std::array<float,size_t(Instrument::Count)> stemGain=[] {std::array<float,size_t(Instrument::Count)> g{};g.fill(1.f);return g;}();
    float removeAmount=1.f;bool protectOthers=true;Instrument soloInstrument=Instrument::All;
    bool quarterNoteSidechain=false;
    uint64_t soloEvent=0;
    Instrument applyTo=Instrument::All;
    Preset preset = Preset::Underground;
    uint32_t seed = 41;
    bool independentTiming=false;
    StemTiming globalTiming;
    std::array<StemTiming,size_t(Instrument::Count)> stemTiming{};
};
std::optional<double> tempoHintFromFilename(const std::string&,double durationSeconds);
void classifyInstruments(const Audio&,double sr,std::vector<Hit>&,bool allowKick=true);
enum class DetectionContext { Default, IsolatedOneShot };
// Explicit one-shot context: secondary onsets inside this window are retained-attack tails/re-attacks.
inline constexpr double oneShotReattackMinMs=30.,oneShotReattackMaxMs=150.;
enum class DetectRejection { GlobalThreshold, LocalThreshold, MinSeparation };
// Flux peaks that did not become hits (diagnostics only; ratio is flux/loudest flux, needed is the ratio that would have passed).
struct RejectedOnset { int sample=0; DetectRejection reason=DetectRejection::GlobalThreshold; double ratio=0, needed=0; };
struct DetectDiagnostics {
    std::vector<RejectedOnset> rejectedOnsets;
    uint64_t suppressedOneShotReattacks=0;
    uint64_t framesAnalyzed=0;
    uint64_t rejectedGlobalThreshold=0;
    uint64_t rejectedNonPeak=0;
    uint64_t rejectedLocalThreshold=0;
    uint64_t rejectedEmptyContext=0;
    uint64_t minSeparationConflicts=0;
    uint64_t rejectedMinSeparation=0;
    uint64_t replacedPreviousHit=0;
    uint64_t acceptedNearReattack=0;
    uint64_t finalHits=0;
};
std::vector<Hit> detect(const Audio&, double sr, Profile = Profile::Auto, double sensitivity = 55, bool micro=false, DetectDiagnostics* diagnostics=nullptr, DetectionContext context=DetectionContext::Default);
GrooveMap extractGroove(const Audio&,double sr,double bpm);
GrooveMap genreGroove(Preset);
bool structuralHit(const Hit&,double sr,double bpm);
void markStructuralHits(std::vector<Hit>&,double sr,double bpm);
double offsetMs(const Hit&, std::size_t hitIndex, double sr, const Settings&);
std::vector<int> targets(const std::vector<Hit>&, int length, double sampleRate, const Settings&);
Audio adaptTempo(const Audio&,double sr,double sourceBpm,double outputBpm,const std::vector<int>& anchors={});
Audio render(const Audio&, const std::vector<Hit>&, double sr, const Settings&);
}
