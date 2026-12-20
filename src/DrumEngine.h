#pragma once
#include "GrooveEngine.h"
namespace groove {
// Dedicated, conservative repeated-drum separation. Events are estimated;
// a removable event requires coherent recurrence, not merely a grid hit.
struct DrumEvent {
    int sample = 0;
    Instrument instrument = Instrument::Unknown;
    float confidence = 0;
    bool removable = false;
};
struct DrumAnalysis {
    std::vector<DrumEvent> events;
    Audio kick, clap; // estimated coherent source components (stereo-linked)
    double phaseMs = 0;
    int kicks = 0, claps = 0;
    int removableKicks = 0, removableClaps = 0;
};
DrumAnalysis analyseGridDrums(const Audio&, double sr, double bpm, bool allowKick=true);
Audio removeGridDrums(const Audio&, const DrumAnalysis&, bool kick, bool clap);
void applyGridLabels(std::vector<Hit>&, const DrumAnalysis&, double sr);
// Other instrument removal is a non-destructive transient-region edit,
// not full source separation. A protected overlapping kick/clap is skipped.
Audio removePercussionRegions(const Audio&, const std::vector<Hit>&, double sr,
                              const Settings&, const DrumAnalysis&);
}
