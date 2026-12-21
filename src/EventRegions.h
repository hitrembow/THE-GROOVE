#pragma once
#include "GrooveEngine.h"
namespace groove {
// Immutable source-space event bounds. A region owns its attack, body and
// decay; edits move the region, never recompute its extent from edited hits.
struct EventRegion {
    int begin=-1,end=-1,fadeIn=0,fadeOut=0;
    bool valid(int n) const {return begin>=0&&end>begin&&end<=n&&fadeIn>=0&&fadeOut>=0&&fadeIn+fadeOut<=end-begin;}
};
EventRegion eventRegion(const Hit&);
float eventRegionWeight(const EventRegion&,int sample);
float eventOutputWeight(const EventRegion&,int sample,int sourceLength,double sr);
// Group candidate transients on the SAME estimated source using acoustic
// re-attack evidence, not grid position. Then commit immutable source bounds.
void buildEventRegions(const Audio&,double sr,std::vector<Hit>&,bool mergeDecay=true,bool mergeNearOnly=false);
// Shared by rendering and exporting: linked stereo weights, exact same bounds.
Audio extractEventRegion(const Audio&,const Hit&,double sr);
}
