// Research-only dense CONGA/BONGO onset model. No dependency on next generic
// transient, BPM/grid or subtype. Analysis only; never alters input PCM.
constexpr int HDHop=220,HDB=32,HDF=66;
constexpr std::array<int,8> HDCtx{-5,-3,-1,0,1,2,4,7};
using HDFrame=std::array<float,HDF>;
Audio analysis441096(const Audio& a,double sr){
    if(std::abs(sr-44100.)<.01)return {a[0],a[std::min<size_t>(1,a.size()-1)]};
    const double r=sr/44100.;const int n=int(a[0].size()),len=std::max(1,int(std::ceil(n/r)));
    Audio b(2,std::vector<float>(len));
    for(int c=0;c<2;++c){const auto& x=a[std::min<size_t>(c,a.size()-1)];
        for(int i=0;i<len;++i){double pos=i*r;int j=int(pos);
            if(r>1.1){double sum=0,w=0;constexpr int radius=12;for(int k=j-radius+1;k<=j+radius;++k)if(k>=0&&k<n){double t=(k-pos)/r,z=3.141592653589793*t;double v=(std::abs(z)<1e-10?1.:std::sin(z)/z)*(.5+.5*std::cos(3.141592653589793*(k-pos)/radius));sum+=x[k]*v;w+=v;}b[c][i]=float(sum/std::max(w,.1));}
            else{float f=float(pos-j);b[c][i]=x[std::min(j,n-1)]*(1-f)+x[std::min(j+1,n-1)]*f;}
        }
    }
    return b;
}
template<int Size> void hdSpectrum096(const Audio& a,float peak,std::vector<HDFrame>& frames,int offset){
    static const auto win=[](){std::array<float,Size>w{};for(int j=0;j<Size;++j)w[j]=float(.5-.5*std::cos(6.283185307179586*j/(Size-1)));return w;}();
    static const auto bands=[](){std::array<int,Size/2+1>b{};for(int j=0;j<=Size/2;++j){double hz=j*44100./Size;b[j]=hz<1400?std::min(15,int(hz/1400*16)):16+std::clamp(int(16*std::log(std::max(1400.,hz)/1400)/std::log(22050./1400)),0,15);}return b;}();
    const int n=int(a[0].size());std::array<Complex,Size> f{};
    for(int t=0;t<int(frames.size());++t){
        std::array<double,HDB> p{};double total=0;const int base=t*HDHop-Size/2;
        for(int c=0;c<2;++c){for(int j=0;j<Size;++j){const int k=base+j;f[j]=(k>=0&&k<n?a[c][k]/peak:0.f)*win[j];}fft(f);
            for(int j=0;j<=Size/2;++j){double v=double(std::norm(f[j]))/(2.*Size*Size);p[bands[j]]+=v;total+=v;}
        }
        for(int k=0;k<HDB;++k)frames[t][offset+k]=float(std::log10(std::max(p[k],1e-12)));
        frames[t][offset+HDB]=float(std::log10(std::max(total,1e-12)));
    }
}
std::vector<float> dense096(const Audio& a,double sr){
    namespace m=handdrum096;static_assert(m::D==HDF*HDCtx.size());
    if(!valid(a,sr)||a[0].size()<8||a[0].size()>size_t(sr*60))return {};
    auto x=analysis441096(a,sr);float peak=0;for(auto&c:x)for(float v:c){if(!std::isfinite(v))return {};peak=std::max(peak,std::abs(v));}
    if(peak<1.e-8f)return {};
    int T=(int(x[0].size())+HDHop-1)/HDHop+1;std::vector<HDFrame> fr(T);
    hdSpectrum096<512>(x,peak,fr,0);hdSpectrum096<2048>(x,peak,fr,33);
    std::vector<float> out(T);
    for(int t=0;t<T;++t){
        std::array<float,m::H> h{};std::array<float,m::J> z{};std::copy(m::b1,m::b1+m::H,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());
        int i=0;for(int d:HDCtx){const auto& f=fr[std::clamp(t+d,0,T-1)];for(float value:f){float v=std::clamp((value-m::mean[i])/m::scale[i],-20.f,20.f)*m::s1;for(int j=0;j<m::H;++j)h[j]+=v*m::w1[i*m::H+j];++i;}}
        for(int j=0;j<m::H;++j){float v=std::max(h[j],0.f)*m::s2;for(int k=0;k<m::J;++k)z[k]+=v*m::w2[j*m::J+k];}
        float p=m::b3[0];for(int j=0;j<m::J;++j)p+=std::max(z[j],0.f)*m::s3*m::w3[j];out[t]=sigmoid(p);
    }
    return out;
}
std::vector<Hit> denseHits096(const std::vector<float>& p,int n,double sr){
    namespace m=handdrum096;std::vector<int> idx,keep;
    for(int i=0;i<int(p.size());++i)if(p[i]>=m::threshold&&(i==0||p[i]>=p[i-1])&&(i+1==int(p.size())||p[i]>p[i+1]))idx.push_back(i);
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return p[a]>p[b];});
    for(int i:idx)if(std::none_of(keep.begin(),keep.end(),[&](int j){return std::abs(i-j)<m::gap;}))keep.push_back(i);
    std::sort(keep.begin(),keep.end());std::vector<Hit> out;
    for(int i:keep){int st=int(std::lround(i*HDHop*sr/44100.));if(st<0||st>=n)continue;Hit h{};h.sample=st;h.confidence=p[i];h.instrumentConfidence=p[i];h.instrument=Instrument::HandDrum;out.push_back(h);}
    return out;
}
