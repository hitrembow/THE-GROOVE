#include "GrooveEngine.h"
#include "OffgridEngine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cctype>
#include <limits>
#include <numeric>
namespace groove {
namespace {
constexpr double pi = 3.14159265358979323846;
template <class T> T clamp(T v,T lo,T hi) {return std::max(lo,std::min(hi,v));}
void fft(std::vector<std::complex<double>>& a) {
    const size_t n=a.size();
    for(size_t i=1,j=0;i<n;++i){size_t bit=n>>1; for(;j&bit;bit>>=1) j^=bit; j^=bit; if(i<j) std::swap(a[i],a[j]);}
    for(size_t len=2;len<=n;len<<=1){
        const std::complex<double> w0=std::polar(1.0,-2*pi/len);
        for(size_t i=0;i<n;i+=len){std::complex<double> w=1;for(size_t j=0;j<len/2;++j){auto u=a[i+j],v=a[i+j+len/2]*w;a[i+j]=u+v;a[i+j+len/2]=u-v;w*=w0;}}
    }
}
float energyAt(const Audio& a,int pos) {
    float e=0; if(pos<0||pos>=static_cast<int>(a[0].size())) return 0;
    for(const auto& ch:a)e+=std::abs(ch[pos]);
    return e/a.size();
}
uint32_t randHash(uint32_t x){x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu;return x^(x>>16);}
bool good(const Audio& a){return !a.empty()&&!a[0].empty()&&std::all_of(a.begin(),a.end(),[&](const auto& ch){return ch.size()==a[0].size();});}
}
const char* instrumentName(Instrument v){
    switch(v){
        case Instrument::All:return "All instruments";
        case Instrument::Kick:return "Kick";
        case Instrument::Clap:return "Clap / Snare";
        case Instrument::ClapGhost:return "Clap / Snare ghost";
        case Instrument::Snare:return "Snare";
        case Instrument::Tom:return "Tom";
        case Instrument::Crash:return "Crash";
        case Instrument::Rimshot:return "Rimshot";
        case Instrument::Clave:return "Clave";
        case Instrument::Cowbell:return "Cowbell";
        case Instrument::OpenHat:return "Open hi-hat";
        case Instrument::ClosedHat:return "Closed hi-hat";
        case Instrument::HiHat:return "Hi-hat";
        case Instrument::Shaker:return "Shaker";
        case Instrument::Conga:return "Conga";
        case Instrument::Bongo:return "Bongo";
        case Instrument::Timbale:return "Timbale";
        case Instrument::HandDrum:return "Hand drum";
        case Instrument::TopPerc:return "Top percussion";
        default:return "Unclassified";
    }
}
const char* instrumentShort(Instrument v){
    switch(v){
        case Instrument::Kick:return "KICK";
        case Instrument::Clap:return "CLAP";
        case Instrument::ClapGhost:return "GHOST";
        case Instrument::Snare:return "SNARE";
        case Instrument::Tom:return "TOM";
        case Instrument::Crash:return "CRASH";
        case Instrument::Rimshot:return "RIM";
        case Instrument::Clave:return "CLAVE";
        case Instrument::Cowbell:return "COWBELL";
        case Instrument::OpenHat:return "OPEN HAT";
        case Instrument::ClosedHat:return "CLOSED HAT";
        case Instrument::HiHat:return "HAT";
        case Instrument::Shaker:return "SHAKER";
        case Instrument::Conga:return "CONGA";
        case Instrument::Bongo:return "BONGO";
        case Instrument::Timbale:return "TIMBAL";
        case Instrument::HandDrum:return "DRUM";
        case Instrument::TopPerc:return "TOP";
        default:return "OTHER";
    }
}
bool instrumentMatches(Instrument filter,Instrument actual){
    if(filter==Instrument::All||filter==actual)return true;
    if(filter==Instrument::HiHat&&(actual==Instrument::OpenHat||actual==Instrument::ClosedHat))return true;
    if(filter==Instrument::HandDrum&&(actual==Instrument::Conga||actual==Instrument::Bongo))return true;
    if(filter==Instrument::TopPerc&&(actual==Instrument::HiHat||actual==Instrument::OpenHat||actual==Instrument::ClosedHat||actual==Instrument::Shaker||actual==Instrument::Crash))return true;
    return false;
}
InstrumentFeatures instrumentFeatures(const Audio& a,double sr,int onset){
    InstrumentFeatures x{};
    if(!good(a)||sr<8000)return x;
    const int n=int(a[0].size());
    if(onset<0||onset>=n)return x;
    // A window centered in the attack/body of the transient, stereo-linked
    // energy rather than a mono sum (avoids phase cancellation).
    const int span=std::max(32,int(sr*.030)),start=onset-int(sr*.002);
    int N=256;while(N<span)N*=2;
    std::vector<std::complex<double>> f(N);
    std::vector<double> power(N/2,0);
    for(const auto& ch:a){
        for(int j=0;j<N;++j){
            int k=start+j;double w=j<span?.5-.5*std::cos(2*pi*j/std::max(1,span-1)):0;
            f[j]=(k>=0&&k<n?ch[k]:0.f)*w;
        }
        fft(f);
        for(int j=1;j<N/2;++j)power[j]+=std::norm(f[j]);
    }
    const std::array<double,7> edges{180,450,1000,2500,6000,12000,24000};
    std::array<double,7> bands{};double total=1e-14,weighted=0,logsum=0,peak=0,peakHz=0,flatTotal=0;int bins=0;
    for(int j=1;j<N/2;++j){
        double hz=j*sr/N,p=power[j];if(hz>24000)break;
        int b=0;while(b<6&&hz>edges[size_t(b)])++b;
        bands[size_t(b)]+=p;total+=p;weighted+=std::log(std::max(20.,hz))*p;
        if(p>peak){peak=p;peakHz=hz;}
        if(hz>=80){flatTotal+=p;logsum+=std::log(p+1e-12);++bins;}
    }
    for(size_t j=0;j<7;++j)x[j]=std::log10(bands[j]/total+1e-7);
    x[7]=weighted/total;x[8]=std::log10(std::max(20.,peakHz));x[9]=peak/total;
    x[10]=bins?std::log10(std::exp(logsum/bins)/(flatTotal/bins+1e-12)+1e-7):0;
    auto energy=[&](double l,double r){
        int lo=std::max(0,onset+int(sr*l)),hi=std::min(n,onset+int(sr*r));double en=0;
        for(auto& c:a)for(int j=lo;j<hi;++j)en+=double(c[j])*c[j];
        return en/std::max(1,(hi-lo)*int(a.size()))+1e-12;
    };
    double e0=energy(0,.005),e1=energy(.005,.015),e2=energy(.015,.035),e3=energy(.035,.065),e4=energy(-.012,0);
    x[11]=std::log10(e1/e0);x[12]=std::log10(e2/e0);x[13]=std::log10(e3/e0);x[14]=std::log10(e4/e0);
    int m=std::min(n,onset+int(sr*.025));double abs=0,sq=0,maxv=0,diff=0,zc=0,count=0;
    for(auto& c:a)for(int j=onset;j<m;++j){
        double v=c[j];abs+=std::abs(v);sq+=v*v;maxv=std::max(maxv,std::abs(v));++count;
        if(j>onset){diff+=std::abs(v-c[j-1]);zc+=(v>=0)!=(c[j-1]>=0);}
    }
    x[15]=zc/std::max(1.,count)*sr/44100.;x[16]=diff/(abs+1e-9);x[17]=maxv/(std::sqrt(sq/std::max(1.,count))+1e-9);
    x[18]=std::log10((bands[0]+bands[1]+1e-12)/(total+1e-12));
    x[19]=std::log10((bands[4]+bands[5]+bands[6]+1e-12)/(total+1e-12));
    x[20]=std::log10(e3/e2);
    return x;
}
bool tonalLowGuard(const Audio& a,double sr,int onset){
    if(!good(a)||sr<8000)return false;
    // A 30 ms analysis window cut by the file end leaks broadband energy; look at the last full window instead.
    const int onsetSafe=std::min(onset,int(a[0].size())-int(sr*.032));
    if(onsetSafe<0)return false;
    const auto f=instrumentFeatures(a,sr,onsetSafe);
    // Measured margins: real conga/tumba one-shots have f[3]>=-3.9 and f[10]>=-4.7; pure lows sit at <=-6.3 and -6.7.
    return f[8]<std::log10(260.)&&f[3]<-5.0&&f[10]<-5.5;
}
void classifyInstruments(const Audio& a,double sr,std::vector<Hit>& hits,bool allowKick){
    if(!good(a)||sr<8000)return;
    // One-shot files: align recognition to the genuine first energy rise,
    // just as training does. Do not interpret ringing/decay as new hits.
    int firstAttack=-1;
    const int n=int(a[0].size());
    if(!hits.empty()&&n<=int(sr*1.35)&&std::none_of(hits.begin(),hits.end(),[](auto& h){return h.instrumentManual;})){
        const int W=std::max(8,int(sr*.002)),step=std::max(4,W/2);
        std::vector<double> env;
        for(int p=0;p<n;p+=step){double en=0;for(auto& ch:a)for(int j=p;j<std::min(n,p+W);++j)en+=double(ch[j])*ch[j];env.push_back(std::sqrt(en/(W*a.size())));}
        double peak=*std::max_element(env.begin(),env.end());
        size_t first=0;while(first<env.size()&&env[first]<peak*.055)++first;
        if(first<env.size()&&peak>1e-8){
            int onset=std::max(0,int(first)*step-int(sr*.0009));
            auto p=recogniseAt(a,sr,onset,n);if(!allowKick)p[9]=0;
            auto best=std::max_element(p.begin(),p.end());size_t k=size_t(best-p.begin());
            // Smooth the envelope for reattack detection: a kick's waveform
            // crosses zero repeatedly but those cycles are not attacks.
            std::vector<double> smoothEnv(env.size());
            const int radius=std::max(2,int(.012*sr/step));
            for(size_t j=0;j<env.size();++j){double en=0;int ct=0;for(int z=std::max(0,int(j)-radius);z<=std::min(int(env.size())-1,int(j)+radius);++z){en+=env[z]*env[z];++ct;}smoothEnv[j]=std::sqrt(en/std::max(1,ct));}
            double slowPeak=*std::max_element(smoothEnv.begin(),smoothEnv.end());bool reattack=false;
            for(size_t j=first+size_t(std::max(1,int(.055*sr/step)));j<env.size();++j){
                size_t back=j>size_t(.030*sr/step)?j-size_t(.030*sr/step):0;
                double valley=*std::min_element(smoothEnv.begin()+back,smoothEnv.begin()+j+1);
                if(smoothEnv[j]>.30*slowPeak&&smoothEnv[j]>valley*2.7&&smoothEnv[j]-valley>.21*slowPeak){reattack=true;break;}
            }
            // Only collapse if the file really looks like a lone attack and
            // model evidence is strong; fast short loops keep all their hits.
            if(!reattack&&*best>=.74f&&std::abs(hits.front().sample-onset)<.065*sr){
                firstAttack=onset;
                if(hits.size()>1&&(k==9||k==4||k==5||k==10||k>=12||n<.45*sr)){
                    Hit firstHit=hits.front();firstHit.sample=onset;hits.assign(1,firstHit);
                }
            }
        }
    }
    for(size_t i=0;i<hits.size();++i){
        auto& h=hits[i]; if(h.instrumentManual)continue;
        int next=i+1<hits.size()?hits[i+1].sample:int(a[0].size());
        int onset=i==0&&firstAttack>=0?firstAttack:h.sample;
        auto p=recogniseAt(a,sr,onset,(i==0&&firstAttack>=0)?n:next);
        if(firstAttack<0&&next-onset<.075*sr){
            auto context=recogniseAt(a,sr,onset,std::min(n,onset+int(.15*sr)));
            auto b=std::max_element(p.begin(),p.end()),c=std::max_element(context.begin(),context.end());
            size_t k=size_t(c-context.begin());
            if(b-p.begin()==c-context.begin()||(*b<.67f&&*c>.78f&&p[k]>.30f))
                for(size_t j=0;j<p.size();++j)p[j]=.60f*p[j]+.40f*context[j];
        }
        if(!allowKick)p[9]=0;
        h.classPresence=p;
        auto best=std::max_element(p.begin(),p.end());
        auto index=size_t(best-p.begin());
        h.instrument=Instrument::Unknown;h.instrumentConfidence=*best;
        if(*best>=recognitionThreshold(modelClasses[index]))h.instrument=modelClasses[index];
        // Subtype estimates are weak on unfamiliar hats. Only allow a label
        // when temporal/acoustic evidence agrees, otherwise keep the umbrella.
        const bool uncertainHatSubtype=std::min(p[0],p[1])>=.55f&&std::abs(p[0]-p[1])<.13f;
        if((h.instrument==Instrument::OpenHat||h.instrument==Instrument::ClosedHat)&&uncertainHatSubtype){
            h.instrument=Instrument::HiHat;h.instrumentConfidence=std::max(p[0],p[1]);
        }
        if(h.instrument==Instrument::HiHat&&!uncertainHatSubtype){
            if(p[0]>.62f&&p[0]>.80f*p[2]){h.instrument=Instrument::OpenHat;h.instrumentConfidence=p[0];}
            else if(p[1]>.62f&&p[1]>.80f*p[2]){h.instrument=Instrument::ClosedHat;h.instrumentConfidence=p[1];}
        }
        if(std::max(p[6],p[7])>.56f&&std::abs(p[6]-p[7])<.17f&&p[6]+p[7]>1.05f&&
           (h.instrument==Instrument::Conga||h.instrument==Instrument::Bongo||h.instrument==Instrument::Unknown)){
            h.instrument=Instrument::HandDrum;h.instrumentConfidence=std::max(p[6],p[7]);
        }
        if(h.instrument==Instrument::Unknown&&std::max(p[2],p[3])>=.55f&&p[2]+p[3]>=.90f)
            h.instrument=Instrument::TopPerc;
        if(allowKick&&p[9]>.40f&&h.bass>.65f&&h.instrument==Instrument::Unknown){
            auto f=instrumentFeatures(a,sr,h.sample);
            if(f[18]>std::log10(.75)&&f[8]<std::log10(170.)){h.instrument=Instrument::Kick;h.instrumentConfidence=.80f;}
        }
        // Applied after the kick rule so kick decisions are unchanged.
        if((h.instrument==Instrument::Conga||h.instrument==Instrument::Bongo||h.instrument==Instrument::HandDrum)&&tonalLowGuard(a,sr,onset)){
            h.instrument=Instrument::Unknown;
        }
    }
}
std::optional<double> tempoHintFromFilename(const std::string& name,double durationSeconds){
    if(!std::isfinite(durationSeconds)||durationSeconds<=0)return {};
    const std::array<int,12> supportedBeats{1,2,3,4,6,8,12,16,24,32,48,64};
    std::vector<std::pair<double,double>> candidates;
    for(size_t i=0;i<name.size();){
        if(!std::isdigit(static_cast<unsigned char>(name[i]))){++i;continue;}
        int val=0,digits=0;
        while(i<name.size()&&std::isdigit(static_cast<unsigned char>(name[i]))){
            if(digits<4)val=val*10+(name[i]-'0');
            ++digits;++i;
        }
        if(digits<2||digits>3||val<65||val>180)continue;
        if(std::any_of(candidates.begin(),candidates.end(),[&](const auto& c){return c.second==val;}))continue;
        double beats=durationSeconds*val/60.,err=100;
        for(int beatsInLoop:supportedBeats)err=std::min(err,std::abs(beats-beatsInLoop)/std::max(beats,1.));
        bool explicitlyTagged=i+3<=name.size()&&std::tolower(static_cast<unsigned char>(name[i]))=='b'
            &&std::tolower(static_cast<unsigned char>(name[i+1]))=='p'
            &&std::tolower(static_cast<unsigned char>(name[i+2]))=='m';
        if(err<.025||(explicitlyTagged&&err*durationSeconds<=.075))candidates.emplace_back(err,val);
    }
    if(candidates.empty())return {};
    std::sort(candidates.begin(),candidates.end());
    if(candidates.size()>1&&candidates[1].first-candidates[0].first<.01)return {}; // ambiguous
    return candidates[0].second;
}
std::vector<Hit> detect(const Audio& a,double sr,Profile profile,double sensitivity,bool micro,DetectDiagnostics* diagnostics,DetectionContext context){
    if(diagnostics)*diagnostics={};
    if(!good(a)||sr<8000) return {};
    const int n=static_cast<int>(a[0].size());
    if(n<8)return {};
    int N=512; while(N<sr*(micro?.009:.018))N*=2;
    const int hop=std::max(32,static_cast<int>(sr*(micro?.0018:.0025))), bins=N/2;
    const size_t frames=static_cast<size_t>((n+hop-1)/hop)+1;
    std::vector<double> flux(frames), low(frames);
    std::vector<double> prev(bins), mag(bins), window(N);
    std::vector<std::complex<double>> f(N);
    for(int j=0;j<N;++j) window[j]=.5-.5*std::cos(2*pi*j/(N-1));
    std::array<double,5> weights{1.,1.,1.,1.,1.};
    if(profile==Profile::Hats)weights={.15,.25,.6,1.2,1.6};
    if(profile==Profile::Shakers)weights={.1,.3,.85,1.3,1.3};
    if(profile==Profile::Percussion)weights={1.2,1.3,1.25,1.,.55};
    for(size_t k=0;k<frames;++k){
        int center=static_cast<int>(k)*hop;
        std::fill(mag.begin(),mag.end(),0.);
        for(const auto& ch:a){
            for(int j=0;j<N;++j){int idx=center+j-N/2;f[j]=(idx>=0&&idx<n?ch[idx]:0.f)*window[j];}
            fft(f);
            for(int j=1;j<bins;++j)mag[j]+=std::norm(f[j]);
        }
        double sum=0,bass=0,all=0;
        for(int j=1;j<bins;++j){
            double hz=j*sr/N; int band=hz<180?0:hz<700?1:hz<2500?2:hz<6500?3:4;
            double power=mag[j];
            if(hz<200)bass+=power;
            all+=power;
            const double cur=std::log1p(30*std::sqrt(power/a.size())/N);
            sum+=weights[band]*std::max(0.,cur-prev[j])/(band==0?1.:std::sqrt(static_cast<double>(j)));
            prev[j]=cur;
        }
        flux[k]=sum; low[k]=all>1e-12?bass/all:0;
    }
    if(diagnostics)diagnostics->framesAnalyzed=frames;
    const double highest=*std::max_element(flux.begin(),flux.end());
    if(highest<1e-7)return {};
    sensitivity=clamp(sensitivity,0.,100.);
    const int radius=std::max(4,int(.085*sr/hop));
    const int minSep=std::max(1,int((micro?.013:profile==Profile::Hats?.020:.028)*sr));
    std::vector<Hit> result;
    for(size_t k=0;k<frames;++k){
        double v=flux[k];
        if(v<highest*(.025-.00020*sensitivity)){
            if(diagnostics){
                ++diagnostics->rejectedGlobalThreshold;
                if(v>highest*.002&&(k==0||flux[k-1]<v)&&(k+1>=frames||flux[k+1]<=v))
                    diagnostics->rejectedOnsets.push_back({int(k)*hop,DetectRejection::GlobalThreshold,v/highest,.025-.00020*sensitivity});
            }
            continue;
        }
        if((k>0&&flux[k-1]>=v)||(k+1<frames&&flux[k+1]>v)){if(diagnostics)++diagnostics->rejectedNonPeak;continue;}
        std::vector<double> local;
        for(int j=std::max(0,int(k)-radius);j<=std::min(int(frames)-1,int(k)+radius);++j)if(std::abs(j-int(k))>2)local.push_back(flux[j]);
        if(local.empty()){if(diagnostics)++diagnostics->rejectedEmptyContext;continue;}
        auto mid=local.begin()+local.size()/2;
        std::nth_element(local.begin(),mid,local.end());
        const double median=*mid;
        if(v<median*(3.25-.021*sensitivity)+highest*.007){
            if(diagnostics){
                ++diagnostics->rejectedLocalThreshold;
                diagnostics->rejectedOnsets.push_back({int(k)*hop,DetectRejection::LocalThreshold,v/highest,(median*(3.25-.021*sensitivity)+highest*.007)/highest});
            }
            continue;
        }
        // Seek the first meaningful amplitude rise near the spectral-flux peak.
        int center=int(k)*hop;
        int left=std::max(0,center-int((micro?.006:.014)*sr)),right=std::min(n-1,center+int((micro?.010:.021)*sr));
        const int smooth=std::max(1,int(.0015*sr));
        auto avg=[&](int p){double e=0;for(int j=0;j<smooth;++j)e+=energyAt(a,p+j);return e/smooth;};
        double maxE=0,base=avg(left-smooth);
        for(int p=left;p<=right;p+=std::max(1,smooth/3))maxE=std::max(maxE,avg(p));
        const double threshold=std::max(maxE*.13,base+(maxE-base)*.16);
        int start=clamp(center,0,n-1);
        for(int p=left;p<=right;p+=std::max(1,smooth/5))if(avg(p)>=threshold){start=clamp(p,0,n-1);break;}
        double bass=0;for(size_t j=k;j<std::min(frames,k+5);++j)bass=std::max(bass,low[j]);
        Hit hit{start,float(clamp(v/highest,0.,1.)),float(bass),false,0};
        if(!result.empty()&&start-result.back().sample<minSep){
            if(diagnostics)++diagnostics->minSeparationConflicts;
            if(hit.confidence>result.back().confidence*1.25f){
                if(diagnostics)++diagnostics->replacedPreviousHit;
                result.back()=hit;
            }else if(diagnostics){
                ++diagnostics->rejectedMinSeparation;
                diagnostics->rejectedOnsets.push_back({start,DetectRejection::MinSeparation,v/highest,0.});
            }
        }else result.push_back(hit);
    }
    std::sort(result.begin(),result.end(),[](auto& x,auto& y){return x.sample<y.sample;});
    // Explicit offline one-shot context only. Keep the first onset and
    // suppress nearby secondary candidates relative to the retained attack.
    // Do not infer one-shot identity from duration alone.
    if(context==DetectionContext::IsolatedOneShot && n<2.*sr && result.size()>1){
        size_t kept=1;
        for(size_t i=1;i<result.size();++i){
            const double gap=(result[i].sample-result[kept-1].sample)*1000./sr;
            if(gap>=oneShotReattackMinMs&&gap<=oneShotReattackMaxMs){
                if(diagnostics)++diagnostics->suppressedOneShotReattacks;
            }else result[kept++]=result[i];
        }
        result.resize(kept);
    }
    if(diagnostics){
        diagnostics->finalHits=result.size();
        for(size_t i=1;i<result.size();++i){
            const double gap=(result[i].sample-result[i-1].sample)*1000./sr;
            if(gap>=30.&&gap<=89.)++diagnostics->acceptedNearReattack;
        }
    }
    return result;
}
namespace {
double median(std::vector<double> values) {
    if(values.empty())return 0;
    std::sort(values.begin(),values.end());auto n=values.size();
    return n%2?values[n/2]:(values[n/2-1]+values[n/2])*.5;
}
Audio bandForGroove(const Audio& a,double sr,double hz,bool high){
    Audio out=a;
    double pole=std::exp(-2*pi*hz/sr);
    // Two cascaded one-pole filters for stable band weighting. The same
    // filter settings are applied on each channel independently.
    for(auto& channel:out)for(int stage=0;stage<2;++stage){
        double state=0,previous=0;
        for(auto& v:channel){
            double x=v;
            if(high)state=pole*(state+x-previous);
            else state=(1-pole)*x+pole*state;
            previous=x;v=float(state);
        }
    }
    return out;
}
}
GrooveMap extractGroove(const Audio& a,double sr,double bpm){
    GrooveMap map;
    if(!good(a)||sr<8000||!std::isfinite(bpm)||bpm<60||bpm>200)return map;
    map.referenceBpm=bpm;
    const double beat=60000./bpm, unit=beat/4;
    if(a[0].size()/sr*1000<beat*2)return map;
    // Estimate global phase from upper-band attacks modulo the 16th grid.
    // MP3 reference clips often include codec priming or a globally offset
    // cut. That common delay is NOT musical swing.
    auto tops=bandForGroove(a,sr,1200,true);
    auto events=detect(tops,sr,Profile::Hats,63);
    double cx=0,sy=0,weight=0;
    for(const auto& h:events){
        double w=std::sqrt(std::max(.0f,h.confidence));
        double angle=2*pi*h.sample*1000./sr/unit;
        cx+=w*std::cos(angle);sy+=w*std::sin(angle);weight+=w;
    }
    if(weight<=0||std::hypot(cx,sy)/weight<.30)return map;
    double phase=std::atan2(sy,cx)*unit/(2*pi);
    // Refine from actual quarter positions. This prevents a pronounced
    // long/short swing from shifting all extracted slots together.
    std::vector<double> anchor;
    for(const auto& h:events){
        double relative=(h.sample*1000./sr-phase)/unit;
        long step=std::lround(relative);
        if(step>=0&&step%4==0&&std::abs(relative-step)<.32&&h.confidence>.055f)
            anchor.push_back((relative-step)*unit);
    }
    if(anchor.size()>=2){
        double m=median(anchor);std::vector<double> deviations;
        for(double r:anchor)deviations.push_back(std::abs(r-m));
        if(median(deviations)<unit*.14)phase+=m;
    }
    map.phaseMs=phase;
    // Keep only one prominent candidate for any actual sixteenth occurrence.
    // Avoid having a dense roll dominate the groove profile.
    struct Pick {long step;double res,quality;};
    std::vector<Pick> picks;
    for(auto h:events){
        double time=h.sample*1000./sr-phase;
        long step=std::lround(time/unit);
        double r=time/unit-step;
        if(step<0||std::abs(r)>.39||h.confidence<.024f)continue;
        if(!picks.empty()&&picks.back().step==step){
            if(h.confidence>picks.back().quality)picks.back()={step,r,h.confidence};
        }else picks.push_back({step,r,h.confidence});
    }
    std::array<std::vector<double>,16> perBar;
    std::array<std::vector<double>,4> perBeat;
    for(const auto& p:picks){
        perBar[size_t(p.step%16)].push_back(p.res);
        perBeat[size_t(p.step%4)].push_back(p.res);
    }
    map.hitsUsed=int(picks.size());
    int supported=0;
    for(size_t q=0;q<16;++q){
        auto& bar=perBar[q];auto& pulse=perBeat[q%4];
        map.observations[q]=int(bar.size());
        const auto& group=bar.size()>=2?bar:pulse;
        if(group.size()<(bar.size()>=2?2u:3u))continue;
        double m=median(group);std::vector<double> deviations;
        for(double r:group)deviations.push_back(std::abs(r-m));
        double mad=median(deviations);
        // Reject highly inconsistent groupings rather than force a rhythm.
        if(mad>.115)continue;
        double confidence=std::min(1.,.50+.1*group.size())*(1.-std::min(.6,mad*4.));
        if(bar.size()<2)confidence*=.84;
        map.offsets[q]=clamp(m,-.30,.30);
        map.confidence[q]=confidence;
        if(confidence>=.35)++supported;
    }
    map.valid=supported>=4&&map.hitsUsed>=6&&std::abs(phase)<=unit*.42;
    return map;
}
GrooveMap genreGroove(Preset preset){
    GrooveMap map;
    // Original curated timing templates, expressed in sixteenth-note fractions.
    std::array<double,4> pattern{};
    if(preset==Preset::House2026)pattern={0,.14,0,.035};
    else if(preset==Preset::TechHouseGroove)pattern={0,.065,-.015,.025};
    else return map;
    for(size_t i=0;i<16;++i){map.offsets[i]=pattern[i%4];map.confidence[i]=.8;}
    map.valid=true;return map;
}
bool structuralHit(const Hit& h,double sr,double bpm){
    if(sr<=0||bpm<=0)return false;
    if(h.manualUnlock)return false;
    if(h.intrinsicGridLock||h.gridProtected||h.instrument==Instrument::Kick||h.instrument==Instrument::OpenHat)return true;
    const double beat=sr*60/bpm, pos=h.sample/beat;
    const double q=std::round(pos), half=std::round(pos*2)/2.;
    if(h.instrument==Instrument::Clap||h.instrument==Instrument::Snare)
        return std::abs(pos-q)*beat<sr*.045;
    if(h.instrument==Instrument::ClosedHat||h.instrument==Instrument::HiHat)
        return std::abs(pos-half)*beat<sr*.032;
    return false;
}
void markStructuralHits(std::vector<Hit>& hits,double sr,double bpm){
    if(sr<=0||bpm<=0)return;
    const double beat=sr*60/bpm;
    for(auto& h:hits){
        h.gridProtected=false;
        if(h.manualUnlock)continue;
        if(structuralHit(h,sr,bpm)){h.gridProtected=true;continue;}
        // Repeated hats and backbeat drums can carry intentional native delays.
        // Match rhythmic phase across beats, not a forced quantized grid.
        if(h.instrument!=Instrument::Clap&&h.instrument!=Instrument::Snare&&h.instrument!=Instrument::ClosedHat&&h.instrument!=Instrument::HiHat)continue;
        double pos=h.sample/beat, grid=(h.instrument==Instrument::Clap||h.instrument==Instrument::Snare)?std::round(pos):std::round(pos*2)/2.;
        if(std::abs(pos-grid)*beat>sr*.065)continue;
        int recurrent=0;
        for(auto& q:hits){
            if(q.instrument!=h.instrument||&q==&h)continue;
            double gap=(q.sample-h.sample)/beat;
            if(std::abs(gap)>=.9&&std::abs(gap-std::round(gap))*beat<sr*.018)++recurrent;
        }
        h.gridProtected=recurrent>=2;
    }
}
double offsetMs(const Hit& h,std::size_t index,double sr,const Settings& s){
    if(h.locked||sr<=0||!instrumentMatches(s.applyTo,h.instrument))return 0;
    if(s.gridLock && (structuralHit(h,sr,s.bpm)||(h.instrument==Instrument::Unknown&&!s.manualEdit)))return 0;
    const double bpm=clamp(s.bpm,40.,250.),unit=60000./bpm/std::max(1,s.divisions),pos=h.sample*1000./sr;
    const long step=std::lround(pos/unit);
    const int q=int((step%4+4)%4);
    if(s.freeMode||s.manualEdit||h.manualPosition)return clamp(h.manualMs,-30000.,30000.);
    if(s.lockClaps && h.instrument==Instrument::Clap && !h.manualUnlock && !s.gridLock)return 0;
    if(s.lockKicks&&!h.manualUnlock&&(h.instrument==Instrument::Kick||(s.allowBassLock&&h.instrument==Instrument::Unknown&&h.bass>.63f&&std::abs(pos-std::round(pos/(60000./bpm))*(60000./bpm))<30.)))return 0;
    const bool genre=s.preset==Preset::House2026||s.preset==Preset::TechHouseGroove;
    if(s.referenceMode||genre){
        // Reference timing is defined on a 16th-note grid. Confidence gates
        // unsupported slots rather than changing the strength control.
        GrooveMap map=s.referenceMode?s.reference:genreGroove(s.preset);
        if(!map.valid)return 0;
        const double refUnit=60000./bpm/4.;long refStep=std::lround(pos/refUnit);
        int slot=int((refStep%16+16)%16);
        double current=pos/refUnit-refStep;
        if(std::abs(current)>.39||map.confidence[size_t(slot)]<.35)return 0;
        double desired=map.offsets[size_t(slot)];
        // Current House presets have a Swing knob that adjusts alternating
        // subdivisions around the learned pattern, centered at 50%.
        if(genre&&!s.referenceMode&&refStep%2)desired=clamp(desired+(2*s.swing/100.-1.),-.38,.38);
        double rnd=(double(randHash(s.seed+uint32_t(index)*0x9e3779b9u))/4294967295.0)*2-1;
        // Curated House presets layer a pocket onto the native microtiming.
        // Extract mode instead transfers the reference's target position.
        double ms=(s.referenceMode?desired-current:desired)*refUnit+h.manualMs;
        return (ms+rnd*clamp(s.humanize,0.,100.)*.10)*clamp(s.strength,0.,100.)/100.;
    }
    // Swing uses the conventional long/short subdivision pair ratio.
    double amount=(step%2!=0)?unit*(2*clamp(s.swing,50.,75.)/100.-1):0.;
    std::array<double,4> pattern{};
    switch(s.preset){
        case Preset::Straight: pattern={0,0,0,0}; break;
        case Preset::Underground: pattern={0,0,-.018,.012};break;
        case Preset::Latin: pattern={0,-.025,.035,-.012};break;
        case Preset::UKShuffle:pattern={0,.018,0,.026};break;
        case Preset::Funky:pattern={0,.025,-.03,.035};break;
        case Preset::Loose:pattern={0,-.028,.024,.021};break;
        case Preset::Tight:pattern={0,0,0,-.008};break;
        case Preset::House2026: case Preset::TechHouseGroove:break;
    }
    // Preserve native microtiming by ADDING offsets, never snap to grid.
    amount+=pattern[q]*unit;
    double rnd=(double(randHash(s.seed+uint32_t(index)*0x9e3779b9u))/4294967295.0)*2-1;
    amount+=rnd*clamp(s.humanize,0.,100.)*.10; // max +/-10 ms
    return (amount+h.manualMs)*clamp(s.strength,0.,100.)/100.;
}
std::vector<int> targets(const std::vector<Hit>& hits,int length,double sr,const Settings& s) {
    std::vector<int> t;
    if(length<=0)return t;
    t.reserve(hits.size());
    const int sep=std::max(1,int(sr*.004));
    for(std::size_t i=0;i<hits.size();++i){
        int off=int(std::lround(offsetMs(hits[i],i,sr,s)*sr/1000));
        if(s.manualEdit||off==0){t.push_back(clamp(hits[i].sample+off,0,length-1));continue;}
        int lower=i?std::min(length-1,t.back()+sep):0;
        int upper=i+1<hits.size()?std::max(lower,hits[i+1].sample-sep):length-1;
        upper=clamp(upper,lower,length-1);
        t.push_back(clamp(hits[i].sample+off,lower,upper));
    }return t;
}
namespace {
// Stereo-linked waveform-similarity overlap/add. Fixed-rate reads maintain
// the local pitch; shared offsets preserve the stereo image.
// Work on the decay after the protected attack, not on the attack itself.
void stretchTail(const Audio& a, Audio& out, int src, int srcLen, int dst, int dstLen, double sr) {
    if(srcLen<=0||dstLen<=0)return;
    const int channels=int(a.size());
    auto copy=[&](int count){for(int c=0;c<channels;++c)for(int j=0;j<count;++j)out[c][dst+j]=a[c][src+j];};
    if(srcLen==dstLen){copy(srcLen);return;}
    const int grain=std::min({srcLen,dstLen,std::max(16,int(sr*.018))});
    if(grain<8){
        // Sub-millisecond region: copy the nearest available sample.
        for(int c=0;c<channels;++c)for(int j=0;j<dstLen;++j)out[c][dst+j]=a[c][src+std::min(j,srcLen-1)];
        return;
    }
    const int hop=std::max(1,grain/2),maxStart=srcLen-grain;
    const int search=std::min(maxStart,int(sr*.0035)),stride=std::max(1,int(sr/12000.));
    const int lastOut=dstLen-grain;
    copy(grain);
    if(lastOut<=0){
        // Shrinking a very short tail: blend its middle towards the source ending.
        if(srcLen>grain)for(int c=0;c<channels;++c)for(int j=0;j<dstLen;++j){
            double mix=double(j)/std::max(1,dstLen-1);
            out[c][dst+j]=float((1.-mix)*a[c][src+j]+mix*a[c][src+srcLen-dstLen+j]);
        }
        return;
    }
    int previous=0;
    for(int pos=std::min(hop,lastOut);;pos=std::min(pos+hop,lastOut)){
        int overlap=std::max(0,previous+grain-pos);
        int expected=clamp(int(std::lround(double(pos)*maxStart/lastOut)),0,maxStart);
        int best=expected;
        if(pos!=lastOut && overlap>=8 && search>0){
            double bestScore=-2;
            for(int candidate=std::max(0,expected-search);candidate<=std::min(maxStart,expected+search);candidate+=stride){
                double dot=0,ex=0,ey=0;
                for(int c=0;c<channels;++c)for(int j=0;j<overlap;j+=stride){
                    double x=out[c][dst+pos+j],y=a[c][src+candidate+j];
                    dot+=x*y;ex+=x*x;ey+=y*y;
                }
                double score=dot/std::sqrt(ex*ey+1.e-20)-.08*std::abs(candidate-expected)/std::max(1,search);
                if(score>bestScore){bestScore=score;best=candidate;}
            }
        }
        for(int c=0;c<channels;++c)for(int j=0;j<grain;++j){
            float sample=a[c][src+best+j];
            if(j<overlap){
                float w=float(j+1)/float(overlap+1);
                out[c][dst+pos+j]=out[c][dst+pos+j]*(1-w)+sample*w;
            }else out[c][dst+pos+j]=sample;
        }
        if(pos==lastOut)break;
        previous=pos;
    }
}
}
Audio adaptTempo(const Audio& a,double sr,double sourceBpm,double outputBpm,const std::vector<int>& anchors){
    if(!good(a)||sr<8000||sourceBpm<40||outputBpm<40||sourceBpm>250||outputBpm>250||std::abs(sourceBpm-outputBpm)<.001)return a;
    int n=int(a[0].size());double ratio=sourceBpm/outputBpm;
    int m=int(std::lround(n*ratio));if(m<1||m>sr*95)return a;
    Audio out(a.size(),std::vector<float>(m,0));
    // Anchor attacks while retaining pitch and using one shared OLA path
    // for both channels. Source stays immutable; all edits remain source-space.
    std::vector<int> edges{0};int pre=std::max(1,int(sr*.002));
    for(auto at:anchors)if(at>pre&&at<n)edges.push_back(at-pre);
    std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    std::vector<int> accepted{0};for(auto e:edges)if(e-accepted.back()>=int(sr*.018)&&n-e>=int(sr*.012))accepted.push_back(e);
    accepted.push_back(n);
    int lastDst=0;
    for(size_t k=0;k+1<accepted.size();++k){
        int l=accepted[k],r=accepted[k+1],d=lastDst,e=k+2==accepted.size()?m:int(std::lround(r*ratio));
        e=std::clamp(e,d,m);lastDst=e;if(e<=d)continue;
        int sl=r-l,dl=e-d;int preserve=std::min({int(.012*sr),sl/3,dl/3});
        for(size_t c=0;c<a.size();++c)std::copy_n(a[c].begin()+l,preserve,out[c].begin()+d);
        stretchTail(a,out,l+preserve,sl-preserve,d+preserve,dl-preserve,sr);
        if(k>0){
            int fade=std::min({d,l,int(.002*sr)});
            for(size_t c=0;c<a.size();++c)for(int j=0;j<fade;++j){double w=.5-.5*std::cos(pi*(j+1)/(fade+1));out[c][d-fade+j]=float((1-w)*out[c][d-fade+j]+w*a[c][l-fade+j]);}
        }
    }
    return out;
}
Audio render(const Audio& a,const std::vector<Hit>& hits,double sr,const Settings& s){
    if(!good(a)||hits.empty()||sr<8000)return a;
    const int n=int(a[0].size());
    const auto t=targets(hits,n,sr,s);
    bool changed=false;for(size_t i=0;i<t.size();++i)changed|=t[i]!=hits[i].sample;
    if(!changed)return a; // exact null at zero intensity
    Audio out(a.size(),std::vector<float>(n,0));
    // Boundaries are just before each attack so even the pre-transient travels.
    // Pitch-preserving OLA adjusts decay durations instead of inserting silence.
    const int pre=std::max(1,int(sr*.002)),attack=std::max(1,int(sr*.016));
    const int deClick=std::max(1,int(sr*.0067));
    std::vector<int> srcEdges{0},dstEdges{0};
    for(size_t k=0;k<hits.size();++k){
        int lead=std::min({pre,hits[k].sample,t[k]});
        int src=clamp(hits[k].sample-lead,0,n),dst=clamp(t[k]-lead,0,n);
        if(src>=srcEdges.back()&&dst>=dstEdges.back()&&(src>srcEdges.back()||dst>dstEdges.back())){srcEdges.push_back(src);dstEdges.push_back(dst);}
    }
    srcEdges.push_back(n);dstEdges.push_back(n);
    for(size_t k=0;k+1<srcEdges.size();++k){
        int src=srcEdges[k],dst=dstEdges[k],sl=srcEdges[k+1]-src,dl=dstEdges[k+1]-dst;
        if(sl<=0||dl<=0)continue;
        if(sl==dl){
            for(size_t c=0;c<a.size();++c)std::copy_n(a[c].begin()+src,sl,out[c].begin()+dst);
        }else{
            // The first short region after each marker is copied verbatim.
            // For a dense roll, leave enough room for both the attack and its tail.
            int protectedSamples=std::min({attack+pre,sl*2/5,dl*2/5});
            for(size_t c=0;c<a.size();++c)std::copy_n(a[c].begin()+src,protectedSamples,out[c].begin()+dst);
            stretchTail(a,out,src+protectedSamples,sl-protectedSamples,dst+protectedSamples,dl-protectedSamples,sr);
        }
    }
    // Repair any seam between different source offsets with short, stereo-linked
    // ramp blending. Keep attacks intact: the blend finishes before the onset.
    for(size_t k=1;k+1<dstEdges.size();++k){
        int d=dstEdges[k], b=srcEdges[k];
        if(d<=0||d>=n||b<=0||b>=n)continue;
        double step=0,local=0;for(size_t c=0;c<a.size();++c){step=std::max(step,std::abs(double(out[c][d-1])-a[c][b]));local=std::max(local,std::abs(double(a[c][b])));}
        int adaptive=std::max(1,int(sr*(.0007+.006*std::clamp(step/(local+.025),0.,1.))));
        int width=std::min({adaptive,deClick,d-dstEdges[k-1],b});
        if(width<=0)continue;
        for(size_t c=0;c<a.size();++c)for(int j=0;j<width;++j){
            double blend=.5-.5*std::cos(pi*(j+1)/(width+1));
            out[c][d-width+j]=float((1-blend)*out[c][d-width+j]+blend*a[c][b-width+j]);
        }
    }
    return out;
}
}
