#include "OffgridEngine.h"
#include "EventRegions.h"
#include "RhythmicContext.h"
#include "RealDrum08.h"
#include "RealDrum09.h"
#include "RealMask08.h"
#include "Recognition091.h"
#include "Recognition092.h"
#include "Recognition093.h"
#include "Recognition094.h"
#include "Recognition095.h"
#include "HandDrum096.h"
#include "HandDrum097.h"
#include "Kick098.h"
#include "Family099.h"
#include "Family0101.h"
#include "AdaptiveOnset0102.h"
#include "AdaptiveMask0102.h"
#include "AdaptiveRelative0102.h"
#include "AdaptiveNative0102.h"
#include "AdaptiveContext0102.h"
#include <cmath>
#include <algorithm>
#include <complex>
#include <iterator>
#include <numeric>
namespace groove {
namespace {
constexpr int N=2048,H=512,B=64,C=15;
using Complex=std::complex<float>;
using Spectrum=std::array<Complex,N>;
using Features=std::array<float,B+1>;
using Mask=std::array<std::array<float,C>,B>;
const auto window=[] {std::array<float,N> w{};for(int j=0;j<N;++j)w[j]=.5f-.5f*std::cos(6.28318530718f*j/(N-1));return w;}();
bool valid(const Audio& a,double sr){return std::isfinite(sr)&&sr>=8000&&sr<=192000&&!a.empty()&&!a[0].empty()&&std::all_of(a.begin(),a.end(),[&](const auto& c){return c.size()==a[0].size();});}
template<size_t Size> void fft(std::array<Complex,Size>& a,bool inv=false){
    constexpr int N=int(Size);
    for(int i=1,j=0;i<N;++i){int bit=N>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j)std::swap(a[i],a[j]);}
    for(int l=2;l<=N;l<<=1){
        Complex root=std::polar(1.f,(inv?1.f:-1.f)*6.28318530718f/l);
        for(int i=0;i<N;i+=l){Complex w=1;for(int j=0;j<l/2;++j){Complex u=a[i+j],v=a[i+j+l/2]*w;a[i+j]=u+v;a[i+j+l/2]=u-v;w*=root;}}
    }
    if(inv)for(auto& x:a)x/=float(N);
}
auto bandMap(double sr){
    std::array<int,N> map{};for(int j=0;j<N;++j){double hz=std::min(j,N-j)*sr/N;map[j]=hz<350.?std::clamp(int(hz*16./350.),0,15):std::clamp(16+int(std::floor(48.*std::log(hz/350.)/std::log(22050./350.))),16,B-1);}return map;
}
Features features(const Audio& a,int centre,const std::array<int,N>& bands,std::vector<Spectrum>* save=nullptr){
    Features out{};Spectrum f;
    for(size_t c=0;c<a.size();++c){
        for(int j=0;j<N;++j){int k=centre-N/2+j;f[j]=(k>=0&&k<int(a[c].size())?a[c][size_t(k)]:0.f)*window[j];}
        fft(f);for(int j=0;j<=N/2;++j)out[bands[j]]+=std::norm(f[j])/float(a.size());if(save)(*save)[c]=f;
    }
    float total=std::accumulate(out.begin(),out.begin()+B,0.f);
    for(int k=0;k<B;++k)out[k]=std::log(std::max(out[k]/(total+1.e-12f),1.e-7f));
    out[B]=total;
    return out;
}
template<int D,int K,int J,int O>
std::array<float,O> logits(const std::array<float,D>& x,const float* mean,const float* scale,
 const float* w1,const float* b1,const float* w2,const float* b2,const float* w3,const float* b3){
    std::array<float,K> h{};std::array<float,J> z{};std::array<float,O> v{};
    std::copy(b1,b1+K,h.begin());std::copy(b2,b2+J,z.begin());std::copy(b3,b3+O,v.begin());
    for(int i=0;i<D;++i){float f=(x[i]-mean[i])/scale[i];for(int j=0;j<K;++j)h[j]+=f*w1[i*K+j];}
    for(auto& f:h)f=std::max(0.f,f);
    for(int i=0;i<K;++i)for(int j=0;j<J;++j)z[j]+=h[i]*w2[i*J+j];
    for(auto& f:z)f=std::max(0.f,f);
    for(int i=0;i<J;++i)for(int j=0;j<O;++j)v[j]+=z[i]*w3[i*O+j];
    return v;
}
float sigmoid(float x){return 1.f/(1.f+std::exp(-std::clamp(x,-18.f,18.f)));}
Mask predict(const std::vector<Features>& f,int t){
    namespace m=real_mask08;
    constexpr int ctx[5]={-4,-1,0,1,4};
    std::array<float,m::D> x{};float maxe=1.e-12f;
    for(int k=0;k<5;++k)maxe=std::max(maxe,f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))][B]);
    for(int k=0;k<5;++k){const auto& a=f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))];
        std::copy(a.begin(),a.begin()+B,x.begin()+k*(B+1));
        x[k*(B+1)+B]=std::log(std::max(a[B]/maxe,1.e-7f));
    }
    auto v=logits<m::D,m::K,m::J,m::O>(x,m::mean,m::scale,m::w1,m::b1,m::w2,m::b2,m::w3,m::b3);
    Mask r{};
    for(int i=0;i<B;++i){auto begin=v.begin()+i*C;float mx=*std::max_element(begin,begin+C),sum=0;for(int k=0;k<C;++k)sum+=(r[i][k]=std::exp(begin[k]-mx));for(auto& f:r[i])f/=sum;}
    return r;
}
// A separate grouped mask head. Partial top-loop supervision only concerns
// kick/no-kick; no estimated labels for unknown top constituents.
using FamilyMask=std::array<std::array<float,7>,B>;
FamilyMask predictFamily099(const std::vector<Features>& f,int t){
    namespace m=family099;
    constexpr int ctx[5]={-4,-1,0,1,4};
    std::array<float,m::D> x{};float maxe=1.e-12f;
    for(int k=0;k<5;++k)maxe=std::max(maxe,f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))][B]);
    for(int k=0;k<5;++k){const auto& a=f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))];
        std::copy(a.begin(),a.begin()+B,x.begin()+k*(B+1));
        x[k*(B+1)+B]=std::log(std::max(a[B]/maxe,1.e-7f));
    }
    std::array<float,m::K> h{};std::array<float,m::J> z{};std::array<float,m::O> v{};
    std::copy(m::b1,m::b1+m::K,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());std::copy(m::b3,m::b3+m::O,v.begin());
    for(int i=0;i<m::D;++i){float q=(x[i]-m::mean[i])/m::scale[i]*m::w1scale[0];for(int j=0;j<m::K;++j)h[j]+=q*m::w1[i*m::K+j];}
    for(int i=0;i<m::K;++i){float q=std::max(0.f,h[i])*m::w2scale[0];for(int j=0;j<m::J;++j)z[j]+=q*m::w2[i*m::J+j];}
    for(int i=0;i<m::J;++i){float q=std::max(0.f,z[i])*m::w3scale[0];for(int j=0;j<m::O;++j)v[j]+=q*m::w3[i*m::O+j];}
    FamilyMask r{};for(int b=0;b<B;++b){auto q=v.begin()+b*7;float mx=*std::max_element(q,q+7),sum=0;for(int k=0;k<7;++k)sum+=(r[b][k]=std::exp(q[k]-mx));for(auto& x:r[b])x/=sum;}return r;
}
FamilyMask predictFamily0101(const std::vector<Features>& f,int t){
    namespace m=family0101;
    constexpr int ctx[5]={-4,-1,0,1,4};
    std::array<float,m::D> x{};float maxe=1.e-12f;
    for(int k=0;k<5;++k)maxe=std::max(maxe,f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))][B]);
    for(int k=0;k<5;++k){const auto& a=f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))];
        std::copy(a.begin(),a.begin()+B,x.begin()+k*(B+1));
        x[k*(B+1)+B]=std::log(std::max(a[B]/maxe,1.e-7f));
    }
    std::array<float,m::K> h{};std::array<float,m::J> z{};std::array<float,m::O> v{};
    std::copy(m::b1,m::b1+m::K,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());std::copy(m::b3,m::b3+m::O,v.begin());
    for(int i=0;i<m::D;++i){float q=(x[i]-m::mean[i])/m::scale[i]*m::w1scale[0];for(int j=0;j<m::K;++j)h[j]+=q*m::w1[i*m::K+j];}
    for(int i=0;i<m::K;++i){float q=std::max(0.f,h[i])*m::w2scale[0];for(int j=0;j<m::J;++j)z[j]+=q*m::w2[i*m::J+j];}
    for(int i=0;i<m::J;++i){float q=std::max(0.f,z[i])*m::w3scale[0];for(int j=0;j<m::O;++j)v[j]+=q*m::w3[i*m::O+j];}
    FamilyMask r{};for(int b=0;b<B;++b){auto q=v.begin()+b*7;float mx=*std::max_element(q,q+7),sum=0;for(int k=0;k<7;++k)sum+=(r[b][k]=std::exp(q[k]-mx));for(auto& x:r[b])x/=sum;}return r;
}
FamilyMask predictFamily0102(const std::vector<Features>& f,int t){
    namespace m=adaptive_mask0102;
    constexpr int ctx[5]={-4,-1,0,1,4};
    std::array<float,m::D> x{};float maxe=1.e-12f;
    for(int k=0;k<5;++k)maxe=std::max(maxe,f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))][B]);
    for(int k=0;k<5;++k){const auto& a=f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))];
        std::copy(a.begin(),a.begin()+B,x.begin()+k*(B+1));
        x[k*(B+1)+B]=std::log(std::max(a[B]/maxe,1.e-7f));
    }
    std::array<float,m::K> h{};std::array<float,m::J> z{};std::array<float,m::O> v{};
    std::copy(m::b1,m::b1+m::K,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());std::copy(m::b3,m::b3+m::O,v.begin());
    for(int i=0;i<m::D;++i){float q=(x[i]-m::mean[i])/m::scale[i]*m::w1scale[0];for(int j=0;j<m::K;++j)h[j]+=q*m::w1[i*m::K+j];}
    for(int i=0;i<m::K;++i){float q=std::max(0.f,h[i])*m::w2scale[0];for(int j=0;j<m::J;++j)z[j]+=q*m::w2[i*m::J+j];}
    for(int i=0;i<m::J;++i){float q=std::max(0.f,z[i])*m::w3scale[0];for(int j=0;j<m::O;++j)v[j]+=q*m::w3[i*m::O+j];}
    FamilyMask r{};for(int b=0;b<B;++b){auto q=v.begin()+b*7;float mx=*std::max_element(q,q+7),sum=0;for(int k=0;k<7;++k)sum+=(r[b][k]=std::exp(q[k]-mx));for(auto& x:r[b])x/=sum;}return r;
}
FamilyMask predictFamilyNative0102(const std::vector<Features>& f,int t){
    namespace m=adaptive_native0102;
    constexpr int ctx[5]={-4,-1,0,1,4};
    std::array<float,m::D> x{};float maxe=1.e-12f;
    for(int k=0;k<5;++k)maxe=std::max(maxe,f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))][B]);
    for(int k=0;k<5;++k){const auto& a=f[size_t(std::clamp(t+ctx[k],0,int(f.size())-1))];
        std::copy(a.begin(),a.begin()+B,x.begin()+k*(B+1));
        x[k*(B+1)+B]=std::log(std::max(a[B]/maxe,1.e-7f));
    }
    std::array<float,m::K> h{};std::array<float,m::J> z{};std::array<float,m::O> v{};
    std::copy(m::b1,m::b1+m::K,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());std::copy(m::b3,m::b3+m::O,v.begin());
    for(int i=0;i<m::D;++i){float q=(x[i]-m::mean[i])/m::scale[i]*m::w1scale[0];for(int j=0;j<m::K;++j)h[j]+=q*m::w1[i*m::K+j];}
    for(int i=0;i<m::K;++i){float q=std::max(0.f,h[i])*m::w2scale[0];for(int j=0;j<m::J;++j)z[j]+=q*m::w2[i*m::J+j];}
    for(int i=0;i<m::J;++i){float q=std::max(0.f,z[i])*m::w3scale[0];for(int j=0;j<m::O;++j)v[j]+=q*m::w3[i*m::O+j];}
    FamilyMask r{};for(int b=0;b<B;++b){auto q=v.begin()+b*7;float mx=*std::max_element(q,q+7),sum=0;for(int k=0;k<7;++k)sum+=(r[b][k]=std::exp(q[k]-mx));for(auto& x:r[b])x/=sum;}return r;
}
Mask hybridFamily099(const std::vector<Features>& f,int t){
    auto old=predict(f,t);auto fam=predictFamily0101(f,t);Mask result{};
    // Keep fine-grained legacy hats/kick. Replace only grouped target evidence
    // using the candidate; preserve unassigned energy conservatively.
    for(int b=0;b<B;++b){
        auto& q=old[b];auto& r=result[b];auto& m=fam[b];
        auto best=std::max_element(q.begin(),q.end());
        if(*best>.78f){float boost=.30f*(*best-.78f)/.22f;for(auto& x:q)x*=1-boost;*best+=boost;}
        r[0]=q[0];r[1]=q[1];r[2]=q[2];
        r[9]=q[9];
        r[3]=.35f*q[3]+.65f*m[2];
        r[4]=.2f*(q[4]+q[5])+.8f*m[3];
        r[6]=.15f*(q[6]+q[7])+.85f*m[4];
        r[10]=.25f*q[10]+.75f*m[5];
        float reserved=r[0]+r[1]+r[2]+r[9];float other=r[3]+r[4]+r[6]+r[10];
        float budget=std::max(0.f,1.f-reserved);
        if(other>budget&&other>0)for(int k:{3,4,6,10})r[k]*=budget/other;
    }
    return result;
}
// New grouped head trained on known, rhythmically arranged recorded sources.
Mask hybridAdaptive0102(const std::vector<Features>& f,int t,int mode){
    auto old=hybridFamily099(f,t);auto fam=predictFamily0102(f,t);
    if(mode>=7){auto native=predictFamilyNative0102(f,t);for(int b=0;b<B;++b)for(int k=0;k<7;++k)fam[b][k]=.55f*fam[b][k]+.45f*native[b][k];}
    Mask result{};
    for(int b=0;b<B;++b){
        auto& q=old[b];auto& r=result[b];auto& m=fam[b];
        float blend=mode==3?.92f:.72f;
        r[2]=(1-blend)*(q[0]+q[1]+q[2])+blend*m[1];
        r[3]=(1-blend)*q[3]+blend*m[2];
        r[4]=(1-blend)*q[4]+blend*m[3];
        r[6]=(1-blend)*q[6]+blend*m[4];
        r[9]=mode>=12?q[9]:.65f*q[9]+.35f*m[0];
        r[10]=mode>=10?q[10]:(1-blend)*q[10]+blend*m[5];
        float total=r[2]+r[3]+r[4]+r[6]+r[9]+r[10];
        if(total>1){
            if(mode>=12){float reserved=r[9]+r[10],free=std::max(1.e-12f,total-reserved),budget=std::max(0.f,1.f-reserved);for(int k:{2,3,4,6})r[k]*=budget/free;}
            else for(int k:{2,3,4,6,9,10})r[k]/=total;
        }
    }
    return result;
}
constexpr int R=1024,RB=22,RL=11907;
constexpr std::array<int,8> starts{0,353,1058,1940,3263,5027,7673,10319};
static_assert(real08::family::D==228 && real08::subtype::D==228);
using RecFeatures=std::array<float,228>;
using Event=std::array<float,RL>;
Event eventWave(const Audio& a,double sr,int onset,int end){
    Event x{};const double ratio=sr/44100.;int n=std::clamp(int(std::ceil((end-onset)/ratio)),0,RL);
    size_t ch=0;double maxEnergy=-1;
    // Match training channel selection locally, avoiding phase cancellation.
    for(size_t c=0;c<a.size();++c){double en=0;for(int i=onset;i<end&&i<onset+int(.27*sr);++i)en+=double(a[c][i])*a[c][i];if(en>maxEnergy){maxEnergy=en;ch=c;}}
    for(int i=0;i<n;++i){double pos=onset+i*ratio;int j=int(pos);float f=float(pos-j);
        // Anti-alias on downsampling; linear interpolation otherwise.
        if(ratio>1.1){double sum=0,w=0;const int radius=8;for(int k=j-radius+1;k<=j+radius;++k)if(k>=onset&&k<end){double t=(k-pos)/ratio, z=3.141592653589793*t;
            double v=(std::abs(z)<1e-10?1.:std::sin(z)/z)*(.5+.5*std::cos(3.141592653589793*(k-pos)/radius));sum+=a[ch][k]*v;w+=v;}x[i]=float(sum/std::max(w,.1));}
        else x[i]=a[ch][std::min(j,end-1)]*(1-f)+a[ch][std::min(j+1,end-1)]*f;
    }
    int fade=std::min(n,80);for(int i=0;i<fade;++i)x[n-fade+i]*=float(fade-1-i)/std::max(1,fade-1);
    double en=0;for(int i=0;i<2205;++i)en+=double(x[i])*x[i];float rms=float(std::sqrt(en/2205));
    if(rms>1e-6f)for(auto& v:x)v/=rms;
    return x;
}
RecFeatures recognitionFeatures(const Event& x){
    static const auto win=[](){std::array<float,R> w{};for(int i=0;i<R;++i)w[i]=float(.5-.5*std::cos(6.283185307179586*i/(R-1)));return w;}();
    static const auto bm=[](){std::array<int,R/2+1> b{};for(int i=0;i<=R/2;++i)b[i]=std::clamp(int(std::floor(RB*std::log(std::max(65.,i*44100./R)/65.)/std::log(20000./65.))),0,RB-1);return b;}();
    RecFeatures out{};std::array<double,8> totals{};double maxTotal=1e-10;
    std::array<Complex,R> f{};
    for(size_t t=0;t<starts.size();++t){
        for(int i=0;i<R;++i)f[i]=x[starts[t]+i]*win[i];
        fft(f);
        double total=0,cent=0,logs=0;std::array<double,RB> power{};
        for(int i=0;i<=R/2;++i){double p=std::norm(f[i]);total+=p;cent+=p*i*44100./R;logs+=std::log(p+1e-12);power[bm[i]]+=p;}
        totals[t]=total;maxTotal=std::max(maxTotal,total);int o=int(t)*(RB+3);
        for(int i=0;i<RB;++i)out[o+i]=float(std::log10(std::max(power[i]/(total+1e-10),1e-7)));
        out[o+RB+1]=float(cent/(total+1e-10)/20000.);
        out[o+RB+2]=float(std::log10(std::max(std::exp(logs/(R/2+1))/(total/(R/2+1)+1e-12),1e-7)));
    }
    for(size_t t=0;t<starts.size();++t)out[t*(RB+3)+RB]=float(std::log10(std::max(totals[t]/maxTotal,1e-7)));
    std::array<double,28> env{};double peak=0;for(int t=0;t<28;++t){for(int i=0;i<176;++i)env[t]+=double(x[t*176+i])*x[t*176+i]/176.;peak=std::max(peak,env[t]);}
    for(int t=0;t<28;++t)out[200+t]=float(std::log10(std::max(env[t]/(peak+1e-12),1e-7)));
    return out;
}
#include "Recognition092Frontend.h"
#include "Recognition093Frontend.h"
#include "Recognition094Frontend.h"
#include "Recognition095Frontend.h"
#include "HandDrum096Frontend.h"
#include "HandDrum097Frontend.h"
#include "Kick098Frontend.h"
#include "AdaptiveOnset0102Frontend.h"
}
float recognitionThreshold(Instrument inst){
    namespace m=real08::family;
    for(size_t k=0;k<12;++k)if(modelClasses[k]==inst&&recognition092::generalWeight[k]+recognition092::specialistWeight[k]>0)return .56f;
    size_t i=0;
    for(size_t k=2;k<modelClasses.size();++k)if(modelClasses[k]==inst){i=k-2;break;}
    return std::max(.58f,m::threshold[i]);
}
Presence recogniseAt(const Audio& a,double sr,int onset,int nextOnset,RecognitionDiagnostics* diagnostics,RecognitionWindow window){
    if(diagnostics)*diagnostics={};
    if(!valid(a,sr)||onset<0||onset>=int(a[0].size()))return {};
    if(window==RecognitionWindow::IsolatedOneShot && a[0].size()<2.*sr)nextOnset=int(a[0].size());
    int end=nextOnset>onset?std::min(nextOnset,int(a[0].size())):std::min(int(a[0].size()),onset+int(.27*sr));
    auto x=eventWave(a,sr,onset,end);
    if(std::none_of(x.begin(),x.end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;}))return {};
    auto v=recognitionFeatures(x);
    namespace m=real08::family;namespace u=real08::subtype;namespace q=real08::kick_specialist;
    auto family=logits<m::D,m::K,m::J,m::C>(v,m::mean,m::scale,m::w1,m::b1,m::w2,m::b2,m::w3,m::b3);
    auto subtype=logits<u::D,u::K,u::J,u::C>(v,u::mean,u::scale,u::w1,u::b1,u::w2,u::b2,u::w3,u::b3);
    namespace n=real09::family;
    auto processed=logits<n::D,n::K,n::J,n::C>(v,n::mean,n::scale,n::w1,n::b1,n::w2,n::b2,n::w3,n::b3);
    Presence p{};for(size_t i=0;i<family.size();++i)p[i+2]=.35f*sigmoid(family[i])+.65f*sigmoid(processed[i]);
    auto specialist=logits<q::D,q::K,q::J,q::C>(v,q::mean,q::scale,q::w1,q::b1,q::w2,q::b2,q::w3,q::b3);
    float kick=sigmoid(specialist[7]); // specifically trained on filtered/processed actual kicks
    if(p[9]>.38f||(kick>.89f&&std::max({p[6],p[7],p[10]})<.90f))p[9]=std::max(p[9],kick*.98f);

    if(diagnostics){diagnostics->valid=true;diagnostics->end=end;diagnostics->familyBlend=p;}
    float closed=sigmoid(subtype[0]);
    // Weak subtype evidence: an interrupted tail must never be treated as a
    // closed hat. Require sustained tail or natural choke plus network agreement.
    double peak=0,late=0;
    for(int i=0;i<4;++i){double en=0;for(int j=0;j<220;++j)en+=double(x[i*220+j])*x[i*220+j]/220.;peak=std::max(peak,en);}
    for(int i=3520;i<4410;++i)late+=double(x[i])*x[i]/890.;
    // Full one-shots may end before 100ms; the natural end is useful evidence.
    const bool observesTail=(end-onset>=.080*sr)||(end==int(a[0].size())&&onset<.05*sr&&a[0].size()<.50*sr);
    if(observesTail&&late/(peak+1e-12)>.007)p[0]=p[2]*(1-closed);
    if(observesTail&&late/(peak+1e-12)<.025)p[1]=p[2]*closed;
    if(diagnostics){diagnostics->closed=closed;diagnostics->observesTail=observesTail;diagnostics->tailRatio=late/(peak+1e-12);diagnostics->subtypeStage=p;}
    namespace t=candidate091;
    auto improved=logits<t::D,t::K,t::J,t::C>(v,t::mean,t::scale,t::w1,t::b1,t::w2,t::b2,t::w3,t::b3);
    for(size_t k=0;k<p.size();++k)if(t::blend[k]>0)p[k]=(1.f-t::blend[k])*p[k]+t::blend[k]*sigmoid(improved[k]);
    // 0.9.2: calibrated multi-resolution specialist, only enabled for classes
    // whose source-held-out validation supports it. Keep prior detector as fallback.
    const int longerEnd=nextOnset>onset?std::min(nextOnset,int(a[0].size())):std::min(int(a[0].size()),onset+int(.48*sr));
    if(diagnostics){diagnostics->candidateStage=p;diagnostics->longerEnd=longerEnd;}
    auto result=blend092(features092(waveform092(a,sr,onset,longerEnd)),p);
    if(diagnostics)diagnostics->finalStage=result;
    return result;
}
// Experimental research path only. No replacement of validated 0.9.2 detection.
std::array<float,17> recogniseAt093Experimental(const Audio& a,double sr,int onset,int end,bool transfer){
    if(!valid(a,sr)||onset<0||onset>=int(a[0].size()))return {};
    end=std::min(int(a[0].size()),end>onset?end:onset+int(.48*sr));
    auto wave=waveform092(a,sr,onset,end);
    if(std::none_of(wave[0].begin(),wave[0].end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;})&&std::none_of(wave[1].begin(),wave[1].end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;}))return {};
    return run093(features093(wave),transfer);
}
// Experimental 0.9.4 head. Default 0.9.2 recognizer remains intact.
std::array<float,17> recogniseAt094Experimental(const Audio& a,double sr,int onset,int end){
    if(!valid(a,sr)||onset<0||onset>=int(a[0].size()))return {};
    end=std::min(int(a[0].size()),end>onset?end:onset+int(.48*sr));
    auto wave=waveform092(a,sr,onset,end);
    if(std::none_of(wave[0].begin(),wave[0].end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;})&&std::none_of(wave[1].begin(),wave[1].end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;}))return {};
    return run094(features093(wave));
}
// 0.9.5 targeted specialist, experimental only.
std::array<float,17> recogniseAt095Experimental(const Audio& a,double sr,int onset,int end){
    if(!valid(a,sr)||onset<0||onset>=int(a[0].size()))return {};
    end=std::min(int(a[0].size()),end>onset?end:onset+int(.48*sr));
    auto wave=waveform092(a,sr,onset,end);
    if(std::none_of(wave[0].begin(),wave[0].end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;})&&std::none_of(wave[1].begin(),wave[1].end(),[](float v){return std::isfinite(v)&&std::abs(v)>1.e-7f;}))return {};
    return run095(features093(wave));
}
// Independent family onset detector. Does not change other recognizers.
std::vector<float> handDrumFrameScores096(const Audio& a,double sr){return dense096(a,sr);}
std::vector<Hit> detectHandDrum096(const Audio& a,double sr){
    if(!valid(a,sr))return {};
    return denseHits096(dense096(a,sr),int(a[0].size()),sr);
}
std::vector<float> handDrumFrameScores097(const Audio& a,double sr){return dense097(a,sr);}
std::vector<Hit> detectHandDrum097(const Audio& a,double sr){
    if(!valid(a,sr))return {};
    return denseHits097(dense097(a,sr),int(a[0].size()),sr);
}
// Independent kick-presence evidence. Does not change the default classifier
// or source separator. When denied by the caller all existing kick routes
// must use allowKick=false, including the dedicated-grid fallback.
KickEvidence098 analyseKickPresence098(const Audio& a,double sr){return evidence098(a,sr);}
KickEvidence098 analyseKickPresence099(const Audio& a,double sr){
    KickEvidence098 result;
    if(!valid(a,sr)||sr<32000||sr>64000)return result;
    for(auto& c:a)if(std::any_of(c.begin(),c.end(),[](float v){return !std::isfinite(v);}))return result;
    const int n=int(a[0].size()),count=(n+H-1)/H+1;auto bands=bandMap(sr);
    std::vector<Features> f(size_t(count),Features{});float maxE=0;
    for(int t=0;t<count;++t){f[t]=features(a,t*H,bands);maxE=std::max(maxE,f[t][B]);}
    result.valid=true;if(maxE<=1e-12f)return result;
    std::vector<float> q(count);
    for(int t=0;t<count;++t)if(f[t][B]>maxE*.002f){auto p=predictFamily099(f,t);for(int b=0;b<B;++b)q[t]+=p[b][0]*std::exp(f[t][b]);result.maxScore=std::max(result.maxScore,q[t]);}
    std::vector<int> peaks;for(int t=0;t<count;++t)if(q[t]>=.75f&&(t==0||q[t]>=q[t-1])&&(t==count-1||q[t]>q[t+1]))peaks.push_back(t);
    std::stable_sort(peaks.begin(),peaks.end(),[&](int a,int b){return q[a]>q[b];});
    std::vector<int> chosen;for(int t:peaks)if(std::none_of(chosen.begin(),chosen.end(),[&](int u){return std::abs(u-t)<10;}))chosen.push_back(t);
    for(int t:chosen)if(t*H<n)result.samples.push_back(t*H);std::sort(result.samples.begin(),result.samples.end());
    result.allow=result.maxScore>=.80f||chosen.size()>=2;return result;
}
NeuralSeparation separateExperimental(const Audio& a,double sr,const std::function<bool(float)>& progress,bool allowKick,double sensitivity,bool familyCandidate,int adaptiveMode){
    NeuralSeparation r;
    // 0.8 mask frontend is calibrated at 44.1 kHz. Limit this beta to
    // conventional loop rates until the high-rate multiresolution path is validated.
    if(!valid(a,sr)||sr<32000||sr>64000)return r;
    int n=int(a[0].size()),count=(n+H-1)/H+1;
    auto bands=bandMap(sr);std::vector<Features> f(size_t(count),Features{});
    std::vector<std::array<float,C>> evidence(size_t(count),std::array<float,C>{});
    for(int t=0;t<count;++t){if(progress&&t%32==0&&!progress(.12f*t/count))return {};f[t]=features(a,t*H,bands);}
    for(auto& stem:r.stems)stem=Audio(a.size(),std::vector<float>(size_t(n),0.f));
    std::vector<float> norm(size_t(n),0.f);std::vector<Spectrum> s(a.size());Spectrum tmp;
    for(int t=0;t<count;++t){
        if(progress&&t%8==0&&!progress(.12f+.73f*t/count))return {};
        features(a,t*H,bands,&s);auto p=adaptiveMode>=2?hybridAdaptive0102(f,t,adaptiveMode):familyCandidate?hybridFamily099(f,t):predict(f,t);
        // Sharpen only unambiguous spectral bins, never force a winner when
        // competing real instruments share the frequency band.
        for(int b=0;b<B;++b){
            auto best=std::max_element(p[b].begin(),p[b].end());
            if(!familyCandidate&&*best>.78f){float boost=.30f*(*best-.78f)/.22f;for(auto& v:p[b])v*=1-boost;*best+=boost;}
            float weight=std::exp(f[size_t(t)][b]);
            for(int k=0;k<C;++k)if(p[b][k]>.66f)evidence[size_t(t)][k]+=weight*p[b][k];
        }
        int base=t*H-N/2,lo=std::max(0,-base),hi=std::min(N,n-base);
        for(int j=lo;j<hi;++j)norm[size_t(base+j)]+=window[j]*window[j];
        // Nonnegative masks with shared stereo phase, sum <= 1. Uncertain
        // energy is intentionally not allocated; the exact residual stays put.
        for(int k=0;k<C;++k){
            if((k==9&&!allowKick)||(familyCandidate&&(k==5||k==7||k==8||k>=11)))continue;
            bool rare=k>=12;float floor=rare?.57f:.22f,full=rare?.90f:.48f;
            if(adaptiveMode>=2&&!rare&&k!=9&&!(adaptiveMode>=10&&k==10)){floor=adaptiveMode==3?.055f:.12f;full=adaptiveMode==3?.22f:.38f;}
            std::array<float,B> m{};
            for(int b=0;b<B;++b)m[b]=p[b][k]*std::clamp((p[b][k]-floor)/(full-floor),0.f,1.f);
            for(size_t c=0;c<a.size();++c){
                for(int j=0;j<N;++j)tmp[j]=s[c][j]*m[bands[j]];
                fft(tmp,true);
                for(int j=lo;j<hi;++j)r.stems[k][c][size_t(base+j)]+=tmp[j].real()*window[j];
            }
        }
    }
    double energy=0;for(auto& ch:a)for(float v:ch)energy+=double(v)*v;
    for(int k=0;k<C;++k){
        if(progress&&!progress(.85f+.14f*k/C))return {};
        auto& stem=r.stems[k];double en=0;
        for(auto& ch:stem)for(int j=0;j<n;++j){ch[j]/=std::max(1.e-8f,norm[j]);en+=double(ch[j])*ch[j];}
        r.energyRatio[k]=float(en/(energy+1e-20));
        if((k==9&&!allowKick)||r.energyRatio[k]<.00035f)continue;
        auto candidates=detect(stem,sr,Profile::Auto,sensitivity);
        if(k<=3||(k>=6&&k<=8)){
            auto micro=detect(stem,sr,Profile::Auto,std::min(85.,sensitivity+13),true);
            for(auto& h:micro){
                if(std::any_of(candidates.begin(),candidates.end(),[&](const auto& q){return std::abs(q.sample-h.sample)<.014*sr;}))continue;
                if(h.confidence<.08f)continue;
                auto p=recogniseAt(stem,sr,h.sample,std::min(n,h.sample+int(.065*sr)));
                if(p[k]>.58f||(familyCandidate&&k==6&&p[7]>.58f))candidates.push_back(h);
            }
            std::stable_sort(candidates.begin(),candidates.end(),[](auto& a,auto& b){return a.sample<b.sample;});
        }
        for(size_t j=0;j<candidates.size();++j){
            auto h=candidates[j];int end=j+1<candidates.size()?candidates[j+1].sample:n;
            double local=0,localSource=0;
            for(size_t c=0;c<a.size();++c)for(int q=h.sample;q<std::min(n,h.sample+int(.035*sr));++q){
                local+=double(stem[c][q])*stem[c][q];localSource+=double(a[c][q])*a[c][q];
            }
            if(local<1.e-11||local/(localSource+1.e-15)<.003)continue;
            // Pure/harmonic lows are not hand drums; judged on the source mix, since masked stems always look low-passed.
            if((k==6||k==7)&&tonalLowGuard(a,sr,h.sample))continue;
            auto p=recogniseAt(stem,sr,h.sample,end);
            float conf=p[k];
            if(familyCandidate&&(k==4||k==6))conf=std::max(p[k],p[k+1]);
            auto mixP=recogniseAt(a,sr,h.sample,end);
            conf=std::max(conf,.89f*mixP[k]);
            if(familyCandidate&&(k==4||k==6))conf=std::max(conf,.89f*mixP[k+1]);
            // Generic hats are a family; subtype confidence cannot be
            // inferred just because the mask assigned some energy.
            if(k==0||k==1)conf=std::max(conf,.66f*p[2]);
            const float minConf=k>=12?.78f:.48f;
            float strong=0;int t=int(h.sample/H);
            for(int q=std::max(0,t-1);q<=std::min(count-1,t+3);++q)strong=std::max(strong,evidence[size_t(q)][k]);
            // Some timbre is altered by the analysis mask; accept a high
            // local mass of independently confident bins as extra evidence.
            if(conf<minConf && (k>=12||strong<.21f||local/(localSource+1.e-15)<.018))continue;
            if(conf<minConf)conf=std::min(.70f,.45f+strong);
            // Reject repeated tail detections from the same attack, without
            // hard quantization or a minimum gap for genuine rapid attacks.
            if(!r.hits[k].empty()){
                int gap=h.sample-r.hits[k].back().sample;
                double before=0,after=0;int span=std::max(1,int(.008*sr));
                for(auto& c:stem)for(int q=0;q<span;++q){
                    if(h.sample-span+q>=0)before+=double(c[h.sample-span+q])*c[h.sample-span+q];
                    if(h.sample+q<n)after+=double(c[h.sample+q])*c[h.sample+q];
                }
                int guard=int(sr*(k==9||k==10?.075:k==4||k==5||k==11?.055:.026));
                if(gap<guard&&after<before*1.50)continue;
            }
            h.instrument=modelClasses[k];h.instrumentConfidence=conf;h.classPresence=p;r.hits[k].push_back(h);
        }
        // An allocated stem needs both energy and recognizable attacks before
        // editing. No unsupported class is cut from the mix.
        r.supported[k]=!r.hits[k].empty();
    }
    r.valid=true;if(progress)progress(1);return r;
}
// Research candidate: a prediction only creates an editable event where the
// estimated source has measured energy. No kick override or synthetic audio.
NeuralSeparation separateAdaptive0102(const Audio& a,double sr,const std::function<bool(float)>& progress,bool allowKick,double sensitivity,int mode){
    auto r=separateExperimental(a,sr,progress?std::function<bool(float)>([&](float f){return progress(.85f*f);}):std::function<bool(float)>(),allowKick,sensitivity,true,mode);
    if(!r.valid||!valid(a,sr))return r;
    if(progress&&!progress(.85f))return {};
    auto p=denseAdaptive0102(a,sr,mode>=6,mode>=9,mode>=11);if(progress&&!progress(.96f))return {};
    if(p.empty()){if(progress)progress(1);return r;}
    int n=int(a[0].size());Audio zero(a.size(),std::vector<float>(n));
    constexpr std::array<int,6> dest{9,2,3,4,6,10};
    for(int k=0;k<6;++k){
        int d=dest[k];if(mode>=12&&k==0)continue;
        if(mode>=10&&k==5){
            auto& legacy=r.hits[d];legacy.erase(std::remove_if(legacy.begin(),legacy.end(),[&](const Hit& h){auto f=instrumentFeatures(r.stems[d],sr,h.sample);return h.instrumentConfidence<.65f||f[8]>std::log10(280.)||f[18]<std::log10(.62)||f[13]<-2.2;}),legacy.end());r.supported[d]=!legacy.empty();continue;
        }auto stem=r.stems[d];auto legacy=r.hits[d];
        auto merge=[&](int j){for(size_t c=0;c<a.size();++c)for(int i=0;i<n;++i)stem[c][i]+=r.stems[j][c][i];
            legacy.insert(legacy.end(),r.hits[j].begin(),r.hits[j].end());r.stems[j]=zero;r.hits[j].clear();r.supported[j]=false;r.energyRatio[j]=0;};
        if(k==1){merge(0);merge(1);}else if(k==3)merge(5);else if(k==4)merge(7);
        std::vector<Hit> out;
        if(k!=0||allowKick)for(auto h:adaptiveHits0102(p,k,n,sr,mode>=6,mode>=9,mode>=11,sensitivity)){
            if(d==6&&tonalLowGuard(a,sr,h.sample))continue;
            double e=0,m=0;int lo=std::max(0,h.sample-int(.003*sr));int hi=std::min(n,h.sample+int(.035*sr));
            for(size_t c=0;c<a.size();++c)for(int i=lo;i<hi;++i){e+=double(stem[c][i])*stem[c][i];m+=double(a[c][i])*a[c][i];}
            if(e<1e-12||e/(m+1e-15)<.0015)continue;
            h.instrument=modelClasses[d];h.classPresence[d]=h.instrumentConfidence;
            // Keep grid protection inferred by the old hat subtype where known;
            // grouped hats on the beat/offbeat remain protected separately.
            for(auto& q:legacy)if(std::abs(q.sample-h.sample)<.022*sr){h.intrinsicGridLock|=q.intrinsicGridLock||q.instrument==Instrument::OpenHat;}
            out.push_back(h);
        }
        // Mode 4 is a conservative fallback; evaluated independently.
        if(mode==4&&out.empty()&&!legacy.empty()&&(k!=0||allowKick))out=legacy;
        r.stems[d]=std::move(stem);r.hits[d]=std::move(out);r.supported[d]=!r.hits[d].empty();
    }
    r.adaptive=true;r.adaptiveMode=mode;if(progress&&!progress(1))return {};return r;
}
// Experimental adapter: combine only stems already supported by the separation
// engine. No extra spectral energy is taken from other tracks or the residual.
static NeuralSeparation groupHandDrumStems(const Audio& source,double sr,NeuralSeparation r,bool candidate097){
    if(!r.valid||!valid(source,sr)||(!r.supported[6]&&!r.supported[7]))return r;
    const auto n=source[0].size();
    Audio group(source.size(),std::vector<float>(n,0.f));std::vector<Hit> candidates;
    for(int k:{6,7})if(r.supported[k]){
        if(r.stems[k].size()!=source.size()||std::any_of(r.stems[k].begin(),r.stems[k].end(),[&](const auto& c){return c.size()!=n;}))return r;
        for(size_t c=0;c<source.size();++c)for(size_t i=0;i<n;++i)group[c][i]+=r.stems[k][c][i];
        candidates.insert(candidates.end(),r.hits[k].begin(),r.hits[k].end());
    }
    // Family score supplements legacy candidates only where the existing
    // isolated stem actually has local energy. Never cut the original mixture.
    auto detected=candidate097?detectHandDrum097(source,sr):detectHandDrum096(source,sr);
    const int span=std::max(1,int(.035*sr)),near=std::max(1,int(.014*sr));
    for(auto h:detected){
        double local=0,mix=0;for(size_t c=0;c<source.size();++c)for(int j=h.sample;j<std::min(int(n),h.sample+span);++j){local+=double(group[c][j])*group[c][j];mix+=double(source[c][j])*source[c][j];}
        if(local<1e-11||local/(mix+1e-15)<.003)continue;
        // Prefer the dedicated family timestamp for matched legacy events.
        candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const Hit& old){return std::abs(old.sample-h.sample)<near;}),candidates.end());
        candidates.push_back(h);
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const Hit& a,const Hit& b){return a.sample<b.sample;});
    std::vector<Hit> merged;
    for(auto h:candidates){
        h.instrument=Instrument::Conga; // private storage slot; UI presents HandDrum.
        h.classPresence[6]=std::max({h.classPresence[6],h.classPresence[7],h.instrumentConfidence});
        if(!merged.empty()&&h.sample-merged.back().sample<near){if(h.instrumentConfidence>merged.back().instrumentConfidence)merged.back()=h;}
        else merged.push_back(h);
    }
    if(merged.empty())return r;
    double en=0,total=0;for(size_t c=0;c<source.size();++c)for(size_t j=0;j<n;++j){en+=double(group[c][j])*group[c][j];total+=double(source[c][j])*source[c][j];}
    r.stems[6]=std::move(group);r.energyRatio[6]=float(en/(total+1e-20));r.hits[6]=std::move(merged);r.supported[6]=true;
    r.stems[7]=Audio(source.size(),std::vector<float>(n));r.energyRatio[7]=0;r.hits[7].clear();r.supported[7]=false;
    return r;
}
NeuralSeparation groupHandDrumStems096(const Audio& source,double sr,NeuralSeparation r){
    return groupHandDrumStems(source,sr,std::move(r),false);
}
NeuralSeparation groupHandDrumStems097(const Audio& source,double sr,NeuralSeparation r){
    return groupHandDrumStems(source,sr,std::move(r),true);
}
// Group supported estimates after analysis, keeping every unallocated or
// hidden class in the original residual. No independent normalization per side.
NeuralSeparation groupVisibleStems(const Audio& source,double sr,double bpm,NeuralSeparation r){
    if(!r.valid||r.grouped||!valid(source,sr)||bpm<=0)return r;
    const int n=int(source[0].size());
    const Audio zero(source.size(),std::vector<float>(n));
    auto clear=[&](int k){r.stems[k]=zero;r.hits[k].clear();r.supported[k]=false;r.energyRatio[k]=0;};
    auto combine=[&](std::initializer_list<int> ids,int dest,Instrument inst,bool mergeDecay){
        Audio a=zero;std::vector<Hit> hits;
        for(int k:ids)if(r.supported[k]&&r.stems[k].size()==source.size()){
            for(size_t c=0;c<a.size();++c)for(int j=0;j<n;++j)a[c][j]+=r.stems[k][c][j];
            for(auto h:r.hits[k]){
                h.acousticSubtype=h.instrument;
                if(inst==Instrument::HiHat && h.instrument==Instrument::OpenHat)h.intrinsicGridLock=true;
                h.instrument=inst;hits.push_back(h);
            }
        }
        for(int k:ids)clear(k);
        buildEventRegions(a,sr,hits,mergeDecay,!mergeDecay);
        if(!hits.empty()){r.stems[dest]=std::move(a);r.hits[dest]=std::move(hits);r.supported[dest]=true;}
    };
    combine({0,1,2},2,Instrument::HiHat,true);
    // Long hand-drum and clap tails can hide distinct fast attacks.
    combine({6,7},6,Instrument::HandDrum,false);
    combine({4,5},4,Instrument::Clap,false);
    // Clap ghost: suppress decay-only detections. Split one summed estimate
    // using complementary raised-cosine ownership; tails aren't independent
    // sources, so overlapped ghost/main strikes remain approximate.
    if(r.supported[4]){
        auto combined=r.stems[4];auto kept=r.hits[4];
        auto rms=[&](int lo,int hi){double en=0;int ct=0;for(auto& c:combined)for(int j=std::max(0,lo);j<std::min(n,hi);++j){en+=double(c[j])*c[j];++ct;}return std::sqrt(en/std::max(1,ct));};
        const int attack=std::max(1,int(.012*sr));
        const double beat=sr*60/bpm;
        double mainPeak=0;for(auto h:kept)if(std::abs(h.sample-std::round(h.sample/beat)*beat)<=.022*sr)mainPeak=std::max(mainPeak,rms(h.sample,h.sample+attack));
        std::vector<Hit> main,ghost;
        std::vector<float> ownership(n,0.f);
        std::vector<bool> ghosts;
        for(auto& h:kept){
            double distance=std::abs(h.sample-std::round(h.sample/beat)*beat);
            ghosts.push_back(distance>.022*sr||(mainPeak>0&&rms(h.sample,h.sample+attack)<mainPeak*.22));
        }
        for(size_t i=0;i<kept.size();++i){
            auto h=kept[i];bool isGhost=ghosts[i];
            h.instrument=isGhost?Instrument::ClapGhost:Instrument::Clap;h.intrinsicGridLock=!isGhost;
            auto reg=eventRegion(h);
            if(isGhost&&reg.valid(n))for(int j=reg.begin;j<reg.end;++j)ownership[j]=std::min(1.f,ownership[j]+eventRegionWeight(reg,j));
            // The ghost/main split already applies the shared taper where
            // different lanes meet; do not taper those samples a second time.
            bool mixed=std::any_of(ghosts.begin(),ghosts.end(),[&](bool g){return g!=isGhost;});
            if(mixed){
                bool sameBefore=i>0&&ghosts[i-1]==isGhost&&kept[i-1].regionEnd>h.regionBegin;
                bool sameAfter=i+1<kept.size()&&ghosts[i+1]==isGhost&&kept[i+1].regionBegin<h.regionEnd;
                bool beforeOther=i>0&&ghosts[i-1]!=isGhost&&kept[i-1].regionEnd>h.regionBegin;
                bool afterOther=i+1<kept.size()&&ghosts[i+1]!=isGhost&&kept[i+1].regionBegin<h.regionEnd;
                if(beforeOther||(isGhost&&!sameBefore))h.regionFadeIn=0;
                if(afterOther||(isGhost&&!sameAfter))h.regionFadeOut=0;
            }
            (isGhost?ghost:main).push_back(h);
        }
        clear(4);clear(5);
        // All-ghost or all-main has no split, so exact source estimate remains.
        if(main.empty()&&!ghost.empty()){r.stems[5]=std::move(combined);}
        else if(ghost.empty()){r.stems[4]=std::move(combined);}
        else for(size_t c=0;c<source.size();++c)for(int j=0;j<n;++j){
            float g=combined[c][j]*ownership[j];r.stems[5][c][j]=g;r.stems[4][c][j]=combined[c][j]-g;
        }
        r.hits[4]=std::move(main);r.hits[5]=std::move(ghost);
        r.supported[4]=!r.hits[4].empty();r.supported[5]=!r.hits[5].empty();
    }
    // Only clearly low, body-bearing toms are exposed. Uncertain tom energy
    // stays in residual, not relabelled as a hand drum.
    if(r.supported[10]){
        buildEventRegions(r.stems[10],sr,r.hits[10],true);
        auto& hits=r.hits[10];hits.erase(std::remove_if(hits.begin(),hits.end(),[&](const Hit& h){
            auto f=instrumentFeatures(r.stems[10],sr,h.sample);
            return !r.adaptive&&(h.instrumentConfidence<.65f||f[8]>std::log10(280.)||f[18]<std::log10(.62)||f[13]<-2.2);
        }),hits.end());if(hits.empty())clear(10);
    }
    for(int k:{3,9})if(r.supported[k])buildEventRegions(r.stems[k],sr,r.hits[k],true);
    for(int k:{8,11,12,13,14})clear(k);
    double total=0;for(auto& c:source)for(float v:c)total+=double(v)*v;
    for(int k=0;k<15;++k){double en=0;if(r.supported[k])for(auto& c:r.stems[k])for(float v:c)en+=double(v)*v;r.energyRatio[k]=float(en/(total+1e-20));}
    r.grouped=true;
    // The unassigned remainder is an explicit editable estimate, not a second
    // copy of the input. Preserve the exact mixture at neutral settings.
    Audio residual=source;
    for(size_t k=0;k<r.stems.size();++k)if(r.supported[k]&&r.stems[k].size()==source.size())
        for(size_t c=0;c<source.size();++c)for(int j=0;j<n;++j)residual[c][j]-=r.stems[k][c][j];
    double energy=0;for(auto& c:residual)for(auto v:c)energy+=double(v)*v;
    if(energy>std::max(1e-14,total*1e-7)){
        auto candidates=detect(residual,sr,Profile::Auto,65);
        for(auto& h:candidates){h.instrument=Instrument::Unknown;h.instrumentConfidence=0;}
        // Residual audio may contain leakage. Never claim these events are
        // new identified instruments; keep them accessible for manual review.
        buildEventRegions(residual,sr,candidates);
        r.stems[residualSlot]=std::move(residual);r.hits[residualSlot]=std::move(candidates);
        r.supported[residualSlot]=true;r.energyRatio[residualSlot]=float(energy/(total+1e-20));
    }
    assignContextMetadata(r,sr,bpm);return r;
}
bool supportsInstrument(const NeuralSeparation& r,Instrument inst){
    if(!r.valid)return false;
    for(size_t k=0;k<modelClasses.size();++k)if(r.supported[k]&&instrumentMatches(inst,stemInstrument(r,k)))return true;
    return false;
}
int sourceSlotFor(const NeuralSeparation& r,const Hit& h){
    if(h.sourceSlot>=0&&h.sourceSlot<int(r.stems.size())&&r.supported[size_t(h.sourceSlot)])return h.sourceSlot;
    for(size_t k=0;k<r.stems.size();++k)if(r.supported[k]&&stemInstrument(r,k)==h.instrument)return int(k);
    return -1;
}
std::vector<Hit> isolatedHits(const NeuralSeparation& r){
    std::vector<Hit> out;if(!r.valid)return out;
    for(size_t k=0;k<modelClasses.size();++k)if(r.supported[k])out.insert(out.end(),r.hits[k].begin(),r.hits[k].end());
    std::stable_sort(out.begin(),out.end(),[](const Hit& a,const Hit& b){return a.sample<b.sample;});return out;
}
void inheritRawClassification(NeuralSeparation& r,const std::vector<Hit>& raw,double sr){
    if(!r.valid||!r.grouped||!std::isfinite(sr)||sr<8000||sr>768000)return;
    std::vector<const Hit*> originals;
    std::vector<Hit*> isolated;
    for(const auto& hit:raw)if(hit.sample>=0)originals.push_back(&hit);
    for(size_t slot=0;slot<r.hits.size();++slot)
        if(r.supported[slot])for(auto& hit:r.hits[slot])if(hit.sample>=0)isolated.push_back(&hit);
    auto order=[](const auto* a,const auto* b){return a->sample<b->sample;};
    std::stable_sort(originals.begin(),originals.end(),order);
    std::stable_sort(isolated.begin(),isolated.end(),order);
    const auto window=std::int64_t(std::lround(sr*.008));
    auto uniqueNear=[window](const auto& items,int sample){
        const auto first=std::lower_bound(items.begin(),items.end(),std::int64_t(sample)-window,
            [](const auto* hit,std::int64_t value){return hit->sample<value;});
        const auto last=std::upper_bound(first,items.end(),std::int64_t(sample)+window,
            [](std::int64_t value,const auto* hit){return value<hit->sample;});
        return first!=last&&std::next(first)==last?*first:nullptr;
    };
    for(auto* target:isolated){
        const int slot=target->sourceSlot;
        if(target->instrumentManual||slot<0||slot>=int(r.hits.size()))continue;
        const auto* match=uniqueNear(originals,target->sample);
        if(!match||uniqueNear(isolated,match->sample)!=target||
           match->instrumentManual||!std::isfinite(match->instrumentConfidence)||
           !std::isfinite(target->instrumentConfidence)||
           target->instrumentConfidence<=0.f||match->instrumentConfidence>1.f)continue;
        const bool hand=slot==6&&target->instrument==Instrument::HandDrum&&
            (match->instrument==Instrument::Conga||match->instrument==Instrument::Bongo||
             match->instrument==Instrument::HandDrum);
        const bool shaker=slot==3&&target->instrument==Instrument::Shaker&&match->instrument==Instrument::Shaker;
        const bool tom=slot==10&&target->instrument==Instrument::Tom&&match->instrument==Instrument::Tom;
        if(!hand&&!shaker&&!tom)continue;
        const float minimum=match->instrument==Instrument::HandDrum?.56f:recognitionThreshold(match->instrument);
        if(match->instrumentConfidence<minimum)continue;
        target->acousticSubtype=match->instrument;
        target->instrumentConfidence=std::min(target->instrumentConfidence,match->instrumentConfidence);
        target->confidence=target->instrumentConfidence;
    }
}
static bool selectedForRemoval(const Settings& s,Instrument inst){
    if(inst==Instrument::Kick)return s.removeKick;
    if(inst==Instrument::Clap)return s.removeClap||s.removed[size_t(inst)];
    return s.removed[size_t(inst)]||(instrumentMatches(Instrument::HandDrum,inst)&&s.removed[size_t(Instrument::HandDrum)])||(instrumentMatches(Instrument::TopPerc,inst)&&s.removed[size_t(Instrument::TopPerc)]);
}
static bool shape(const Audio& x,const Audio& a){
    return x.size()==a.size()&&std::equal(x.begin(),x.end(),a.begin(),[](const auto& b,const auto& c){return b.size()==c.size();});
}
static Settings stemSettings(const Settings& s,Instrument inst){
    Settings out=s;
    if(s.independentTiming){
        const auto& custom=s.stemTiming[size_t(inst)];
        const auto& t=custom.enabled?custom:s.globalTiming;
        out.swing=t.swing;out.strength=t.strength;out.humanize=t.humanize;
        out.divisions=t.divisions;out.freeMode=t.freeMode;out.referenceMode=t.referenceMode;out.preset=t.preset;out.applyTo=inst;
    }
    return out;
}
std::vector<int> isolatedTargets(const std::vector<Hit>& hits,const NeuralSeparation& r,int length,double sr,const Settings& s,std::vector<SwingEventDiagnostic>* diagnostics){
    if(diagnostics)diagnostics->clear();
    std::vector<int> out;out.reserve(hits.size());for(auto& h:hits)out.push_back(h.sample);
    if(diagnostics)for(const auto& e:hits){diagnostics->push_back({e.eventId,e.instrument,e.acousticSubtype,0,0,"no_source"});auto reg=eventRegion(e);diagnostics->back().regionBegin=reg.begin;diagnostics->back().regionEnd=reg.end;}
    if(!r.valid||length<=0)return out;
    for(size_t i=0;i<hits.size();++i){
        auto& e=hits[i];if(sourceSlotFor(r,e)<0)continue;
        auto local=stemSettings(s,e.instrument);
        if(e.manualPosition){local.manualEdit=true;local.applyTo=Instrument::All;}
        const double requested=offsetMs(e,i,sr,local);
        auto reason=[&](const char* value){if(diagnostics)(*diagnostics)[i].blockedReason=value;};
        if(diagnostics){(*diagnostics)[i].requestedOffset=requested;reason(e.locked?"manual_lock":local.gridLock&&structuralHit(e,sr,local.bpm)?"grid_lock":requested==0?"zero_offset_or_filter":"none");}
        int t=std::clamp(e.sample+int(std::lround(requested*sr/1000)),0,length-1);
        if(!e.manualPosition&&!local.manualEdit&&t!=e.sample&&e.instrumentConfidence>0&&e.instrumentConfidence<.67f&&s.gridLock){
            bool overlap=std::any_of(hits.begin(),hits.end(),[&](const Hit& q){return q.instrument!=e.instrument&&structuralHit(q,sr,s.bpm)&&std::abs(q.sample-e.sample)<sr*.025;});
            if(overlap){t=e.sample;reason("uncertain_overlap");}
        }
        // Keep automatic groove ordered within the same family. Manual
        // gestures are deliberately free to layer at the same sample.
        if(!e.manualPosition&&!local.manualEdit&&t!=e.sample){
            int lower=0,upper=length-1,sep=std::max(1,int(sr*.004));
            for(size_t j=0;j<hits.size();++j)if(j!=i&&hits[j].instrument==e.instrument&&!hits[j].deleted){
                if(hits[j].sample<e.sample)lower=std::max(lower,std::min(e.sample,hits[j].sample+sep));
                if(hits[j].sample>e.sample)upper=std::min(upper,std::max(e.sample,hits[j].sample-sep));}
            int bounded=std::clamp(t,lower,upper);if(bounded!=t)reason("ordering_limit");t=bounded;
        }
        // Automatic timing must respect original source ownership even after
        // a display reclassification. Manual gestures retain their semantics.
        if(!e.manualPosition&&!local.manualEdit&&!local.freeMode&&t!=e.sample){
            const int slot=sourceSlotFor(r,e);
            auto reg=eventRegion(e);
            if(!reg.valid(length)||e.instrument==Instrument::Unknown||stemInstrument(r,size_t(slot))==Instrument::Unknown){t=e.sample;reason("invalid_or_unknown_region");}
            if(s.gridLock&&!e.manualUnlock){
                for(const auto& original:r.hits[size_t(slot)]){
                    if(original.sample!=e.sample)continue;
                    if(structuralHit(original,sr,s.bpm)){t=e.sample;reason("original_grid_lock");break;}
                }
            }
            // Never wrap a partial acoustic region across the loop boundary.
            if(t!=e.sample&&(reg.begin+t-e.sample<0||reg.end+t-e.sample>length)){t=e.sample;reason("region_boundary");}
        }
        out[i]=t;
    }
    // Start automatic moves at their original positions. Admit the largest
    // safe displacement toward each proposed target, with all other current
    // destinations fixed. Revisit until no further progress is possible.
    // This preserves the original overlap budget and never trims regions.
    const auto proposed=out;
    std::vector<bool> automatic(hits.size(),false);
    for(size_t i=0;i<hits.size();++i){
        const auto& e=hits[i];auto local=stemSettings(s,e.instrument);
        automatic[i]=!e.deleted&&!e.duplicate&&!e.manualPosition&&!local.manualEdit&&!local.freeMode&&proposed[i]!=e.sample;
        if(automatic[i])out[i]=e.sample;
    }
    // Joint candidate: relative displacement constraints preserve the original
    // side of each overlap interval. Tighten only toward the source position.
    // Unlike the incremental pass, equal compatible offsets can move together.
    auto joint=proposed;
    struct RelativeLimit {size_t a,b;int maximum;};
    std::vector<RelativeLimit> limits;
    for(size_t i=0;i<hits.size();++i){
        const auto& e=hits[i];int slot=sourceSlotFor(r,e);auto reg=eventRegion(e);
        if(e.deleted||e.duplicate||slot<0||!reg.valid(length))continue;
        for(size_t j=i+1;j<hits.size();++j){
            const auto& q=hits[j];if(q.deleted||q.duplicate||sourceSlotFor(r,q)!=slot||(!automatic[i]&&!automatic[j]))continue;
            auto other=eventRegion(q);if(!other.valid(length))continue;
            int before=std::max(0,std::min(reg.end,other.end)-std::max(reg.begin,other.begin));
            if(before<std::min(reg.end-reg.begin,other.end-other.begin)){
                int left=other.begin+before-reg.end;
                int right=other.end-before-reg.begin;
                if(left>=0)limits.push_back({i,j,left});
                else if(right<=0)limits.push_back({j,i,-right});
            }
            if(e.sample<q.sample)limits.push_back({i,j,q.sample-e.sample-1});
            else if(q.sample<e.sample)limits.push_back({j,i,e.sample-q.sample-1});
        }
    }
    bool jointValid=true,jointChanged=true;
    while(jointChanged&&jointValid){
        jointChanged=false;
        for(const auto& lim:limits){
            int a=joint[lim.a]-hits[lim.a].sample,b=joint[lim.b]-hits[lim.b].sample;
            int excess=a-b-lim.maximum;if(excess<=0)continue;
            int reduce=automatic[lim.a]?std::min(excess,std::max(0,a)):0;
            joint[lim.a]-=reduce;excess-=reduce;
            int increase=automatic[lim.b]?std::min(excess,std::max(0,-b)):0;
            joint[lim.b]+=increase;excess-=increase;
            if(excess>0){jointValid=false;break;}
            jointChanged=true;
            if(diagnostics){
                auto record=[&](size_t i,size_t j){
                    auto reg=eventRegion(hits[i]),other=eventRegion(hits[j]);
                    int wanted=proposed[i]-hits[i].sample,od=joint[j]-hits[j].sample;
                    auto& d=(*diagnostics)[i];d.collisionPeerOnset=hits[j].sample;d.collisionPeerSlot=sourceSlotFor(r,hits[j]);
                    d.overlapBeforeSamples=std::max(0,std::min(reg.end,other.end)-std::max(reg.begin,other.begin));
                    d.overlapAfterSamples=std::max(0,std::min(reg.end+wanted,other.end+od)-std::max(reg.begin+wanted,other.begin+od));
                };
                if(reduce)record(lim.a,lim.b);
                if(increase)record(lim.b,lim.a);
            }
        }
    }
    if(jointValid)out=std::move(joint);
    bool changed=true;
    while(changed){
        changed=false;
        for(size_t i=0;i<hits.size();++i){
            if(!automatic[i]||out[i]==proposed[i])continue;
            const auto& e=hits[i];int slot=sourceSlotFor(r,e);auto reg=eventRegion(e);
            if(slot<0||!reg.valid(length))continue;
            int current=out[i]-e.sample,wanted=proposed[i]-e.sample;
            int lo=std::min(current,wanted),hi=std::max(current,wanted);
            bool feasible=true;
            for(size_t j=0;j<hits.size();++j){
                const auto& q=hits[j];if(i==j||q.deleted||q.duplicate||sourceSlotFor(r,q)!=slot)continue;
                auto other=eventRegion(q);if(!other.valid(length))continue;
                int before=std::max(0,std::min(reg.end,other.end)-std::max(reg.begin,other.begin));
                int od=out[j]-q.sample;
                int after=std::max(0,std::min(reg.end+wanted,other.end+od)-std::max(reg.begin+wanted,other.begin+od));
                int oldLo=lo,oldHi=hi;
                // Overlap exceeds the budget only inside this open interval.
                // Stay on the current side rather than jumping across a peer.
                if(before<std::min(reg.end-reg.begin,other.end-other.begin)){
                    int left=other.begin+od+before-reg.end;
                    int right=other.end+od-before-reg.begin;
                    if(current<=left)hi=std::min(hi,left);
                    else if(current>=right)lo=std::max(lo,right);
                    else feasible=false;
                }
                if(e.sample<q.sample)hi=std::min(hi,out[j]-e.sample-1);
                else if(e.sample>q.sample)lo=std::max(lo,out[j]-e.sample+1);
                if(diagnostics&&(lo!=oldLo||hi!=oldHi||!feasible)){
                    auto& d=(*diagnostics)[i];d.collisionPeerOnset=q.sample;d.collisionPeerSlot=slot;
                    d.overlapBeforeSamples=before;d.overlapAfterSamples=after;
                }
            }
            if(!feasible||lo>hi||current<lo||current>hi)continue;
            int next=std::clamp(wanted,lo,hi);
            if(next!=current){out[i]=e.sample+next;changed=true;}
        }
    }
    if(diagnostics&&sr>0)for(size_t i=0;i<hits.size();++i){
        auto& d=(*diagnostics)[i];d.appliedOffset=(out[i]-hits[i].sample)*1000./sr;d.safeOffsetMs=d.appliedOffset;
        if(automatic[i]&&out[i]!=proposed[i])d.blockedReason=out[i]==hits[i].sample?"collision":"collision_clamped";
        else {d.collisionPeerOnset=-1;d.collisionPeerSlot=-1;d.overlapBeforeSamples=0;d.overlapAfterSamples=0;}
    }
    return out;
}
static float groupGain(const Settings& s,Instrument inst){
    auto gain=std::clamp(s.stemGain[size_t(inst)],0.f,1.f);
    if(selectedForRemoval(s,inst))gain*=1.f-std::clamp(s.removeAmount,0.f,1.f);
    return gain;
}
static void deepEnvelope(Audio& result,const Audio& original,const NeuralSeparation& r,const std::vector<Hit>& hits,const Settings& s,double sr){
    if(sr<=0||original.empty()||result.empty())return;
    const int n=int(original[0].size());
    std::vector<float> envelope(n,0.f),guard(n,0.f);
    const auto canonical=hits.empty()?isolatedHits(r):hits;
    auto raised=[](double x){return float(.5-.5*std::cos(3.141592653589793*std::clamp(x,0.,1.)));};
    const int quarterSamples=s.quarterNoteSidechain&&std::isfinite(s.bpm)&&s.bpm>0?
        std::max(1,int(std::lround(sr*60./std::clamp(s.bpm,20.,400.)))):0;
    bool active=false;
    for(auto& e:canonical){
        if(e.duplicate)continue;
        bool selected=selectedForRemoval(s,e.instrument)&&s.deepRemove[size_t(e.instrument)];
        if(!selected)continue;
        auto slot=sourceSlotFor(r,e);if(slot<0)continue;
        auto reg=eventRegion(e);if(!reg.valid(n))continue;
        if(e.instrument!=Instrument::Unknown&&e.instrumentConfidence<.5f&&!e.instrumentManual)continue;
        // A broad region is not a broad duck: measure the target estimate's
        // actual body and decay in 4 ms cells. Use strong ducking on the
        // attack, progressively softer recovery in a mixed tail.
        int pre=std::max(1,int(sr*.003)),first=e.sample-pre;
        int cell=std::max(1,int(sr*.004));
        int end=reg.end;
        int attackEnd=std::min(end,e.sample+int(sr*.018));
        double maxTail=e.instrument==Instrument::Clap?.110:e.instrument==Instrument::Kick?.13:e.instrument==Instrument::HandDrum?.085:e.instrument==Instrument::Tom?.105:.055;
        end=std::min(end,e.sample+int(sr*maxTail));
        if(end<=e.sample)continue;
        auto& estimate=r.stems[size_t(slot)];if(estimate.empty())continue;
        std::vector<float> level,dominance;
        float peak=0.f;
        for(int p=e.sample;p<end;p+=cell){
            double t=0,m=0;int ct=0;
            for(size_t c=0;c<estimate.size();++c)for(int j=p;j<std::min(end,p+cell);++j){
                double x=estimate[c][j],y=original[c][j]-x;t+=x*x;m+=y*y;++ct;}
            float l=float(std::sqrt(t/std::max(1,ct)));peak=std::max(peak,l);
            level.push_back(l);dominance.push_back(float(std::sqrt(t/(t+m+1e-20))));
        }
        if(peak<1e-7f)continue;
        // Don't gate a whole sixteenth for a faint tail or residual leakage.
        active=true;
        int release=std::max(1,int(sr*.012));int gainEnd=std::min(n,end+release);
        for(int j=first;j<gainEnd;++j){
            int ix=(j%n+n)%n;
            double u=std::max(0.,double(j-e.sample)/cell);int q=std::min(int(level.size())-1,int(u)),next=std::min(int(level.size())-1,q+1);
            float f=float(std::clamp(u-q,0.,1.));float rel=(level[q]*(1-f)+level[next]*f)/peak;
            float dom=dominance[q]*(1-f)+dominance[next]*f;
            float body=raised((rel-.07)/.30);
            // Strongly suppress the confirmed attack; tail suppression scales
            // with both local energy and dominance of the target estimate.
            float hold=1.f-raised(double(j-attackEnd)/std::max(1,int(sr*.015)));
            float strength=std::max(hold*(.65f+.35f*dom),body*(.18f+.82f*dom*dom));
            float edge=raised(double(j-first)/pre)*raised(double(gainEnd-j)/release);
            envelope[ix]=std::max(envelope[ix],strength*edge);
        }
        if(quarterSamples>0){
            const float depth=.65f+.35f*(*std::max_element(dominance.begin(),dominance.end()));
            const int quarterEnd=std::min(n,e.sample+quarterSamples);
            for(int j=std::max(0,e.sample-pre);j<quarterEnd;++j){
                const float attack=raised(double(j-e.sample+pre)/pre);
                const float release=1.f-raised(double(j-e.sample)/quarterSamples);
                envelope[j]=std::max(envelope[j],attack*release*depth);
            }
        }
    }
    if(!active)return;
    if(!s.protectOthers){
        // Explicit Deep mode prioritises suppressing the target even when
        // neighbouring estimated stems contain bleed. Linked wideband gain.
        for(int j=0;j<n;++j){float g=1.f-envelope[j]*std::clamp(s.removeAmount,0.f,1.f);for(auto& c:result)c[j]*=g;}
        return;
    }
    // Protected Deep: only unassigned content, with nearby attack guards.
    for(auto& e:canonical){
        if(e.deleted||selectedForRemoval(s,e.instrument)||e.instrument==Instrument::Unknown)continue;
        int pre=std::max(1,int(.008*sr)),tail=std::max(1,int(.040*sr));
        for(int j=e.sample-pre;j<e.sample+tail;++j){int ix=(j%n+n)%n;float w=j<e.sample?raised(double(j-e.sample+pre)/pre):raised(double(e.sample+tail-j)/tail);guard[ix]=std::max(guard[ix],w);}
    }
    for(int j=0;j<n;++j){
        float w=envelope[j]*(1.f-.98f*guard[j])*std::clamp(s.removeAmount,0.f,1.f);
        if(w<=0)continue;
        for(size_t c=0;c<result.size();++c){
            float residual=original[c][j];
            for(size_t k=0;k<r.stems.size();++k)if(r.supported[k]&&shape(r.stems[k],original))residual-=r.stems[k][c][j];
            if(r.grouped&&r.supported[residualSlot]&&!selectedForRemoval(s,Instrument::Unknown))residual+=r.stems[residualSlot][c][j]*groupGain(s,Instrument::Unknown);
            result[c][j]-=w*residual;
        }
    }
}
Audio renderIsolated(const Audio& a,const NeuralSeparation& r,const std::vector<Hit>& hits,double sr,const Settings& s){
    Audio result=a;if(!r.valid||a.empty()||a[0].empty())return result;
    const bool soloEvent=s.soloEvent!=0,solo=soloEvent||s.soloInstrument!=Instrument::All;
    if(solo)for(auto& c:result)std::fill(c.begin(),c.end(),0.f);
    int n=int(a[0].size());
    auto dest=isolatedTargets(hits,r,n,sr,s);
    auto coefficient=[&](Instrument inst)->float{
        if(soloEvent||(solo&&!instrumentMatches(s.soloInstrument,inst)))return 0.f;
        return groupGain(s,inst);
    };
    for(size_t k=0;k<r.stems.size();++k){
        auto inst=stemInstrument(r,k);auto& stem=r.stems[k];if(!r.supported[k]||!shape(stem,a))continue;
        float base=coefficient(inst);
        if(solo||base!=1.f)for(size_t c=0;c<a.size();++c)for(int j=0;j<n;++j)result[c][j]+=stem[c][j]*(base-(solo?0.f:1.f));
        // Audio ownership stays in its original estimate even after renaming
        // or reclassification. Subtract the old contribution exactly once.
        std::vector<Hit> fallback;
        for(size_t i=0;i<hits.size();++i){
            auto& e=hits[i];if(sourceSlotFor(r,e)!=int(k))continue;
            int delta=dest[i]-e.sample;float desired=soloEvent?(e.eventId==s.soloEvent?1.f:0.f):coefficient(e.instrument);
            desired*=e.deleted||e.muted?0.f:std::clamp(e.gain,0.f,1.f);
            if(!e.duplicate&&delta==0&&desired==base)continue;
            if(e.duplicate&&desired==0)continue;
            auto reg=eventRegion(e);
            if(!reg.valid(n)){
                if(fallback.empty()){fallback=r.hits[k].empty()?hits:r.hits[k];buildEventRegions(stem,sr,fallback,false);}
                auto it=std::find_if(fallback.begin(),fallback.end(),[&](const Hit& q){return q.sample==e.sample;});if(it==fallback.end())continue;reg=eventRegion(*it);
            }
            if(!reg.valid(n))continue;
            for(int j=reg.begin;j<reg.end;++j){
                float w=eventRegionWeight(reg,j),wo=(delta||e.duplicate||soloEvent)?eventOutputWeight(reg,j,n,sr):w;
                int t=(j+delta)%n;if(t<0)t+=n;
                for(size_t c=0;c<a.size();++c){
                    if(!e.duplicate&&base!=0)result[c][j]-=stem[c][j]*w*base;
                    if(desired!=0)result[c][t]+=stem[c][j]*wo*desired;
                }
            }
        }
    }
    if(!solo)deepEnvelope(result,a,r,hits,s,sr);
    return result;
}
Audio removeNeural(const Audio& a,const NeuralSeparation& r,const Settings& s){
    Settings removal=s;removal.strength=0;removal.freeMode=false;removal.independentTiming=false;removal.applyTo=Instrument::Unknown;
    return renderIsolated(a,r,{},44100.,removal);
}
}
