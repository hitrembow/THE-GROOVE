#include "RhythmicContext.h"
#include "EventRegions.h"
#include "RhythmFamilies099.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
namespace groove {
namespace {
bool layerFamily(Instrument i){return i==Instrument::Clap||i==Instrument::HiHat||i==Instrument::Shaker;}
int family(Instrument i){return i==Instrument::Shaker?0:i==Instrument::HandDrum?1:-1;}
double prior(Instrument inst,int position,double beat){
    int f=family(inst);if(f<0)return .5;
    int step=int(std::lround(position/beat*8.))%32;step=(step+32)%32;
    double sum=0,w=0;for(int k=0;k<8;++k){double q=rhythm099::weight[f*8+k];sum+=q*rhythm099::probability[(f*8+k)*32+step];w+=q;}
    return w>0?sum/w:.5;
}
}
void assignContextMetadata(NeuralSeparation& r,double sr,double bpm){
    if(sr<=0||bpm<=0)return;double u=sr*60/bpm/4.;
    for(size_t k=0;k<r.hits.size();++k)for(size_t i=0;i<r.hits[k].size();++i){
        auto& h=r.hits[k][i];h.sourceSlot=int(k);
        h.eventId=(uint64_t(k+1)<<56)|(uint64_t(uint32_t(h.sample))<<16)|uint64_t(i%65536);
        h.gridOffsetMs=(h.sample-std::round(h.sample/u)*u)*1000/sr;
        double e=0;int ct=0;for(auto& c:r.stems[k])for(int j=std::max(0,h.sample);j<std::min(int(c.size()),h.sample+int(.025*sr));++j){e+=double(c[j])*c[j];++ct;}
        h.attackRms=float(std::sqrt(e/std::max(1,ct)));
    }
}
void RhythmicContext::rebuild(const std::vector<Hit>& hits,const std::vector<int>& dest,int n,double rate,double tempo,int div){
    events.clear();edges.clear();sr=rate;bpm=tempo;length=n;divisions=std::max(1,div);
    if(n<=0||sr<=0||bpm<=0)return;double unit=sr*60/bpm/divisions;
    for(size_t i=0;i<hits.size();++i){auto& h=hits[i];if(h.deleted||h.muted)continue;int p=i<dest.size()?dest[i]:h.sample;int d=p-h.sample;auto r=eventRegion(h);
        events.push_back({h.eventId,i,h.instrument,p,r.valid(n)?r.begin+d:p,r.valid(n)?r.end+d:p+1,h.attackRms,h.instrumentConfidence,(p-std::round(p/unit)*unit)*1000/sr});}
    std::stable_sort(events.begin(),events.end(),[](auto& a,auto& b){return a.attack<b.attack;});
    // Time-local graph (one beat plus actual tail). Wraps handled during scoring.
    for(size_t i=0;i<events.size();++i)for(size_t j=i+1;j<events.size();++j){
        auto& a=events[i];auto& b=events[j];int dt=b.attack-a.attack;
        if(dt>std::max(int(sr*60/bpm),a.end-a.attack+int(sr*.05)))break;
        int ov=std::max(0,std::min(a.end,b.end)-std::max(a.begin,b.begin));
        edges.push_back({a.id,b.id,dt,ov,a.family==b.family,dt<=int(sr*.001),b.attack<a.end});
    }
}
MoveAdvice RhythmicContext::suggest(size_t ix,int requested,int origin,const std::vector<Hit>& hits,const NeuralSeparation* separation,bool smart,bool lock)const{
    MoveAdvice out;out.sample=std::clamp(requested,0,std::max(0,length-1));
    if(ix>=hits.size()||length<=0||sr<=0||bpm<=0)return out;
    auto& h=hits[ix]; if(h.locked||(lock&&structuralHit(h,sr,bpm))){out.sample=h.sample;out.limited=true;return out;}
    const double beat=sr*60/bpm,unit=beat/divisions;auto reg=eventRegion(h);
    auto evaluate=[&](int p,MoveAdvice* advice){
        double cost=0.;for(auto& e:events){
            if(e.index==ix||e.index>=hits.size())continue;
            int dt=std::abs(p-e.attack);if(dt>length/2)dt=length-dt;
            bool exact=dt<=sr*.001,near=dt<sr*.023;
            if(exact&&layerFamily(h.instrument)&&layerFamily(e.family)&&h.instrument!=e.family){cost-=.25;if(advice)advice->layered=true;}
            if((e.family==h.instrument&&near)||(!exact&&near&&layerFamily(h.instrument)&&layerFamily(e.family))){
                cost+=e.family==h.instrument?2.8:1.6;if(advice)advice->interaction=Interaction::Nearby;
            }
            int begin=reg.valid(length)?reg.begin+p-h.sample:p,end=reg.valid(length)?reg.end+p-h.sample:p+1;
            int overlap=0;for(int wrap:{-length,0,length})overlap=std::max(overlap,std::min(end,e.end+wrap)-std::max(begin,e.begin+wrap));
            if(overlap>0&&(h.instrument==Instrument::HandDrum||h.instrument==Instrument::Tom||h.instrument==Instrument::Kick)&&(e.family==Instrument::HandDrum||e.family==Instrument::Tom||e.family==Instrument::Kick)){
                cost+=.45*std::min(1.,double(overlap)/(.06*sr));
                if(advice&&near)advice->interaction=Interaction::Nearby;
            }
            // Only inspect phase on the chosen candidate; no automatic sign reversal.
            if(advice&&separation&&overlap>0&&near){
                auto& q=hits[e.index];int a=sourceSlotFor(*separation,h),b=sourceSlotFor(*separation,q);
                if(a<0||b<0)continue;const auto& x=separation->stems[a];const auto& y=separation->stems[b];
                if(x.empty()||y.empty())continue;double xx=0,yy=0,xy=0;
                for(size_t c=0;c<std::min(x.size(),y.size());++c)for(int j=std::max(p,e.attack);j<std::min(p,e.attack)+int(.025*sr);j+=2){
                    int u=j-p+h.sample,v=j-e.attack+q.sample;if(u<0||v<0||u>=int(x[c].size())||v>=int(y[c].size()))continue;
                    double A=x[c][u],B=y[c][v];xx+=A*A;yy+=B*B;xy+=A*B;
                }
                if(xx>1e-10&&yy>1e-10&&xy/std::sqrt(xx*yy)<-.55&&std::min(xx,yy)/std::max(xx,yy)>.15){advice->phaseRisk=true;advice->interaction=Interaction::Conflicting;}
            }
        }return cost;
    };
    if(smart){
        // Context-relative maximum: wider for hand drums, tighter for dense
        // shakers. Never impose a fixed ms limit across tempos.
        double nearest=beat;for(auto& e:events)if(e.index!=ix&&e.family==h.instrument){int d=std::abs(e.attack-origin);if(d>0)nearest=std::min(nearest,double(d));}
        double radius=h.instrument==Instrument::HandDrum||h.instrument==Instrument::Tom?2*beat:h.instrument==Instrument::Shaker?std::max(unit,std::min(beat,nearest*3)):beat;
        double center=std::clamp(double(requested),std::max(0.,origin-radius),std::min(double(length-1),origin+radius));
        out.limited=std::abs(center-requested)>1;
        double native=origin-std::round(origin/unit)*unit,best=1e30;
        std::vector<int> candidates{std::clamp(origin,0,length-1)};
        for(int k=int(std::floor(center/unit))-2;k<=int(std::ceil(center/unit))+2;++k){
            candidates.push_back(int(std::lround(k*unit+native)));
            for(auto& e:events)if(e.family==h.instrument&&std::abs(e.attack-k*unit)<unit*.45)candidates.push_back(int(std::lround(k*unit+e.gridOffsetMs*sr/1000)));
        }
        // Exact intentional layering is a candidate only close to the cursor.
        for(auto& e:events)if(layerFamily(h.instrument)&&layerFamily(e.family)&&e.family!=h.instrument&&std::abs(e.attack-center)<unit*.45)candidates.push_back(e.attack);
        for(int p:candidates){if(p<0||p>=length||std::abs(p-origin)>radius||std::abs(p-center)>unit*2)continue;
            double score=std::abs(p-center)/unit+evaluate(p,nullptr)-.22*prior(h.instrument,p,beat);
            if(score<best){best=score;out.sample=p;}}
        if(best==1e30){out.sample=std::clamp(origin,0,length-1);out.limited=true;}
    }
    evaluate(out.sample,&out);return out;
}
}
