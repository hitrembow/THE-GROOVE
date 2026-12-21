#include "EventRegions.h"
#include <algorithm>
#include <cmath>
#include <limits>
namespace groove {
namespace {
constexpr double pi=3.14159265358979323846;
struct Envelope {
    int hop,n;
    std::vector<double> rms,edge;
    double peak=0,edgePeak=0;
    Envelope(const Audio& stem,double sr,Instrument inst):hop(std::max(1,int(std::round(sr*.001)))),n(int(stem[0].size())){
        int count=(n+hop-1)/hop;
        rms.assign(count,0);edge.assign(count,0);
        // Same envelope for both sides. A difference-energy feature supplies
        // evidence for quiet but fresh percussive articulations.
        for(int i=0;i<count;++i){
            int lo=std::max(0,(i-1)*hop),hi=std::min(n,(i+2)*hop);
            int radius=(inst==Instrument::Kick||inst==Instrument::Tom)?4:(inst==Instrument::HandDrum||inst==Instrument::Conga||inst==Instrument::Bongo)?2:1;
            int bodyLo=std::max(0,(i-radius)*hop),bodyHi=std::min(n,(i+radius+1)*hop);
            double a=0,b=0;
            for(auto& c:stem){for(int j=bodyLo;j<bodyHi;++j){double x=c[j];a+=x*x;}for(int j=lo;j<hi;++j){double x=c[j],d=j?x-c[j-1]:x;b+=d*d;}}
            double count=std::max(1,hi-lo)*stem.size();
            rms[i]=std::sqrt(a/(std::max(1,bodyHi-bodyLo)*stem.size()));edge[i]=std::sqrt(b/count);
            peak=std::max(peak,rms[i]);edgePeak=std::max(edgePeak,edge[i]);
        }
    }
    double max(const std::vector<double>& v,int lo,int hi) const {
        lo=std::clamp(lo,0,int(v.size()));hi=std::clamp(hi,lo,int(v.size()));
        return lo==hi?0:*std::max_element(v.begin()+lo,v.begin()+hi);
    }
    double min(const std::vector<double>& v,int lo,int hi) const {
        lo=std::clamp(lo,0,int(v.size()));hi=std::clamp(hi,lo,int(v.size()));
        return lo==hi?0:*std::min_element(v.begin()+lo,v.begin()+hi);
    }
    double avg(const std::vector<double>& v,int lo,int hi) const {
        lo=std::clamp(lo,0,int(v.size()));hi=std::clamp(hi,lo,int(v.size()));
        double sum=0;for(int j=lo;j<hi;++j)sum+=v[j];return sum/std::max(1,hi-lo);
    }
    bool reattack(int previous,int at,Instrument inst) const{
        const int t=at/hop,p=previous/hop,gap=t-p;
        if(gap<(inst==Instrument::Clap||inst==Instrument::Snare||inst==Instrument::ClapGhost?17:8))return false;  // sub-8ms fluctuations/flams are one event
        if(peak<1e-8)return true; // silent metadata fixtures retain labels
        const int before=std::max(p+3,t-13);
        const double pre=avg(rms,before,t-4),post=max(rms,t-2,t+13);
        const double low=min(rms,std::max(p+3,t-8),t+1);
        const double preEdge=avg(edge,before,t-2),postEdge=max(edge,t-2,t+11);
        const double prevPeak=max(rms,p-1,std::min(t,p+45));
        const double floor=std::max(peak*.0008,1e-8),ef=std::max(edgePeak*.0012,1e-9);
        if(post<floor*2)return false;
        // A quiet interval followed by an attack is a new hit regardless of
        // its loudness. In an ongoing tail require both rise and new edge
        // energy, rather than a spectral-flux spike with falling amplitude.
        bool quiet=gap>=13&&low<std::max(floor,prevPeak*.035)&&post>std::max(floor*2,low*2.6);
        bool body=post>std::max(floor*2,pre*1.65)&&post>low*1.65&&postEdge>std::max(ef,preEdge*1.22);
        bool edgeAttack=gap>=16&&post>std::max(floor*2,pre*1.10)&&postEdge>std::max(ef*2,preEdge*2.9)&&post>low*1.28;
        bool fresh=post>prevPeak*.065||postEdge>std::max(ef*3,preEdge*4.5);
        return quiet||(fresh&&(body||edgeAttack));
    }
};
void mergeMetadata(Hit& base,const Hit& tail){
    base.instrumentConfidence=std::max(base.instrumentConfidence,tail.instrumentConfidence);
    base.confidence=std::max(base.confidence,tail.confidence);
    base.intrinsicGridLock|=tail.intrinsicGridLock;
    base.gridProtected|=tail.gridProtected;
    for(size_t i=0;i<base.classPresence.size();++i)base.classPresence[i]=std::max(base.classPresence[i],tail.classPresence[i]);
}
}
EventRegion eventRegion(const Hit& h){return {h.regionBegin,h.regionEnd,h.regionFadeIn,h.regionFadeOut};}
float eventRegionWeight(const EventRegion& r,int j){
    if(j<r.begin||j>=r.end)return 0.f;
    auto raised=[](double t){return .5-.5*std::cos(pi*std::clamp(t,0.,1.));};
    // Adjacent overlap uses exactly complementary cosine weights.
    double in=r.fadeIn>1?raised(double(j-r.begin)/(r.fadeIn-1)):r.fadeIn==1&&j==r.begin?.5:1.;
    double out=r.fadeOut>1?raised(double(r.end-1-j)/(r.fadeOut-1)):r.fadeOut==1&&j==r.end-1?.5:1.;
    return float(in*out);
}
float eventOutputWeight(const EventRegion& r,int j,int n,double sr){
    float w=eventRegionWeight(r,j);if(w<=0)return 0;
    // At a physical file edge there is no adjacent region to crossfade
    // against. Cut ownership is still complete, but exported/moved audio
    // gets a tiny edge taper to prevent a hard discontinuity at its new location.
    auto ramp=[](int d,int len){return len<=1?1.f:float(.5-.5*std::cos(pi*std::clamp(double(d)/(len-1),0.,1.)));};
    int cap=std::max(1,(r.end-r.begin)/3);
    if(r.begin==0&&r.fadeIn==0)w*=ramp(j,std::min(cap,std::max(1,int(sr*.0006))));
    if(r.end==n&&r.fadeOut==0)w*=ramp(n-1-j,std::min(cap,std::max(1,int(sr*.004))));
    return w;
}
void buildEventRegions(const Audio& stem,double sr,std::vector<Hit>& h,bool mergeDecay,bool mergeNearOnly){
    if(stem.empty()||stem[0].empty()||!std::isfinite(sr)||sr<=0||h.empty())return;
    const int n=int(stem[0].size());
    if(std::any_of(stem.begin(),stem.end(),[&](const auto& ch){return int(ch.size())!=n;}))return;
    Envelope env(stem,sr,h.front().instrument);
    auto ms=[&](double m){return std::max(1,int(std::lround(sr*m*.001)));};
    h.erase(std::remove_if(h.begin(),h.end(),[&](const Hit& e){return e.sample<0||e.sample>=n;}),h.end());
    std::stable_sort(h.begin(),h.end(),[](auto& a,auto& b){return a.sample<b.sample;});
    std::vector<Hit> canonical;
    for(auto e:h){
        if(!canonical.empty()&&(e.sample==canonical.back().sample||((mergeDecay||(mergeNearOnly&&e.sample-canonical.back().sample<int(.035*sr)))&&!env.reattack(canonical.back().sample,e.sample,e.instrument)))){
            mergeMetadata(canonical.back(),e);
        }else canonical.push_back(e);
    }
    h.swap(canonical);if(h.empty())return;
    // The full decay is retained through the last active envelope cell
    // before a genuinely independent attack. No fixed 90/900ms tail limit.
    for(size_t i=0;i<h.size();++i){
        auto& e=h[i];int next=i+1<h.size()?h[i+1].sample:n;
        int begin=std::max(0,e.sample-ms(7));
        if(i)begin=std::max(begin,h[i-1].sample+1);
        int limit=i+1<h.size()?std::max(e.sample+1,next-ms(3)):n;
        int startCell=e.sample/env.hop,stopCell=std::min(int(env.rms.size()),(limit+env.hop-1)/env.hop);
        double localPeak=env.max(env.rms,startCell,stopCell);
        double threshold=std::max(1e-9,localPeak*.004); // about -48 dB relative to this event
        int lastActive=startCell;
        for(int j=startCell;j<stopCell;++j)if(env.rms[j]>=threshold)lastActive=j;
        int end=env.peak<1e-8?limit:std::min(limit,std::max(e.sample+1,(lastActive+2)*env.hop+ms(7)));
        e.regionBegin=begin;e.regionEnd=end;
        e.regionFadeIn=begin==0?0:std::min({ms(2),e.sample-begin,(end-begin)/3});
        e.regionFadeOut=end==n?0:std::min(ms(5),std::max(0,(end-begin-e.regionFadeIn)/2));
    }
    for(size_t i=1;i<h.size();++i){
        auto& prev=h[i-1];auto& cur=h[i];
        // An overlap at a real retrigger is not a new tail fragment.
        // Partition the estimated stem with shared, complementary tapers.
        if(prev.regionEnd>cur.regionBegin){
            int boundary=std::max(prev.sample+1,cur.sample-ms(5));
            int end=std::min(cur.sample,std::max(boundary+1,cur.sample-ms(1)));
            end=std::min(end,cur.regionEnd); boundary=std::min(boundary,end-1);
            cur.regionBegin=boundary;prev.regionEnd=end;
            const int overlap=end-boundary;
            prev.regionFadeOut=overlap;cur.regionFadeIn=overlap;
            prev.regionFadeIn=std::min(prev.regionFadeIn,std::max(0,boundary-prev.regionBegin));
            cur.regionFadeOut=std::min(cur.regionFadeOut,std::max(0,cur.regionEnd-end));
        }
    }
}
Audio extractEventRegion(const Audio& stem,const Hit& h,double sr){
    if(stem.empty())return {};
    auto r=eventRegion(h);if(!r.valid(int(stem[0].size())))return {};
    Audio out(stem.size(),std::vector<float>(r.end-r.begin));
    for(size_t c=0;c<stem.size();++c){
        if(stem[c].size()!=stem[0].size())return {};
        for(int j=r.begin;j<r.end;++j)out[c][j-r.begin]=stem[c][j]*eventOutputWeight(r,j,int(stem[0].size()),sr);
    }
    return out;
}
}
