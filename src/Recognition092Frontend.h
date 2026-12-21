// Included within OffgridEngine.cpp's internal namespace. Exact counterpart of
// training/recognition092.py. Real-event multiresolution and stereo features.
constexpr int L092=21168,D092=617;
constexpr std::array<int,12> s092{0,256,768,1536,2560,4096,6144,8192,11008,13824,16896,19968};
constexpr std::array<int,3> q092{0,1536,4096};
using Wave092=std::array<std::array<float,L092>,2>;
using Feature092=std::array<float,D092>;
Wave092 waveform092(const Audio& a,double sr,int onset,int end){
    Wave092 wave{};const double ratio=sr/44100.;int n=std::clamp(int(std::ceil((end-onset)/ratio)),0,L092);
    for(int c=0;c<2;++c){auto& ch=a[std::min<size_t>(c,a.size()-1)];
        for(int i=0;i<n;++i){double pos=onset+i*ratio;int j=int(pos);float f=float(pos-j);
            if(ratio>1.1){double sum=0,w=0;constexpr int radius=8;for(int k=j-radius+1;k<=j+radius;++k)if(k>=onset&&k<end){double t=(k-pos)/ratio,z=3.141592653589793*t;double v=(std::abs(z)<1e-10?1.:std::sin(z)/z)*(.5+.5*std::cos(3.141592653589793*(k-pos)/radius));sum+=ch[k]*v;w+=v;}wave[c][i]=float(sum/std::max(w,.1));}
            else wave[c][i]=ch[std::min(j,end-1)]*(1-f)+ch[std::min(j+1,end-1)]*f;
        }
        if(n<L092){int fade=std::min(n,80);for(int i=0;i<fade;++i)wave[c][n-fade+i]*=float(fade-1-i)/std::max(1,fade-1);}
    }
    double en=0;for(auto& x:wave)for(int i=0;i<2205;++i)en+=double(x[i])*x[i];float rms=float(std::sqrt(en/4410));if(rms>1e-6f)for(auto& x:wave)for(auto& v:x)v/=rms;
    return wave;
}
template<int Size,int LowBands,int HighBands,int Cnt,typename Output>
void spectrum092(const std::array<float,L092>& x,const std::array<int,Cnt>& starts,float low,Output& out,int startIdx){
    constexpr int bands=LowBands+HighBands;
    static const auto win=[](){std::array<float,Size> w{};for(int i=0;i<Size;++i)w[i]=float(.5-.5*std::cos(6.283185307179586*i/(Size-1)));return w;}();
    std::array<int,Size/2+1> bm{};for(int i=0;i<=Size/2;++i){double f=i*44100./Size;bm[i]=f<low?std::min(LowBands-1,int(std::floor(f/low*LowBands))):LowBands+std::clamp(int(std::floor(HighBands*std::log(std::max(double(low),f)/low)/std::log(22050./low))),0,HighBands-1);}
    std::array<double,Cnt> totals{};double maxTotal=1.e-10;
    std::array<Complex,Size> f{};
    for(int t=0;t<Cnt;++t){for(int i=0;i<Size;++i)f[i]=x[starts[t]+i]*win[i];fft(f);std::array<double,bands> powers{};double total=0,cent=0,logs=0;
        for(int i=0;i<=Size/2;++i){double p=std::norm(f[i]);total+=p;cent+=p*i*44100./Size;logs+=std::log(p+1e-12);powers[bm[i]]+=p;}
        int off=startIdx+t*(bands+3);totals[t]=total;maxTotal=std::max(maxTotal,total);
        for(int i=0;i<bands;++i)out[off+i]=float(std::log10(std::max(powers[i]/(total+1e-10),1e-7)));
        out[off+bands+1]=float(cent/(total+1e-10)/20000.);out[off+bands+2]=float(std::log10(std::max(std::exp(logs/(Size/2+1))/(total/(Size/2+1)+1e-12),1e-7)));
    }
    for(int t=0;t<Cnt;++t)out[startIdx+t*(bands+3)+bands]=float(std::log10(std::max(totals[t]/maxTotal,1e-7)));
}
Feature092 features092(const Wave092& wave){
    Feature092 out{};double a=0,b=0;for(int i=0;i<L092;++i){a+=double(wave[0][i])*wave[0][i];b+=double(wave[1][i])*wave[1][i];}const auto& x=wave[b>a?1:0];
    spectrum092<1024,8,24,12>(x,s092,500.f,out,0);spectrum092<4096,16,24,3>(x,q092,700.f,out,420);
    std::array<double,32> env{};double peak=0;for(int t=0;t<32;++t){for(int i=0;i<256;++i)env[t]+=double(x[t*256+i])*x[t*256+i]/256.;peak=std::max(peak,env[t]);}for(int t=0;t<32;++t)out[549+t]=float(std::log10(std::max(env[t]/(peak+1e-12),1e-7)));
    for(int t=0;t<12;++t){double a=0,b=0,c=0;for(int i=0;i<1024;++i){float u=wave[0][s092[t]+i],v=wave[1][s092[t]+i];a+=double(u)*u/1024.;b+=double(v)*v/1024.;c+=double(u)*v/1024.;}int j=581+t*3;out[j]=float(std::log10(std::max((a+b-2*c)/(2*(a+b)+1e-10),1e-6)));out[j+1]=float((a-b)/(a+b+1e-10));out[j+2]=float(c/(std::sqrt(a*b)+1e-10));}
    return out;
}
// Signed 8-bit weights with per-layer scaling; calibration chosen on validation.
template<int D,int K,int J,int O>
std::array<float,O> predict092(const Feature092& x,const float* mean,const float* scale,const float* b1,const float* b2,const float* b3,const std::vector<int8_t>& w1,const std::vector<int8_t>& w2,const std::vector<int8_t>& w3,float s1,float s2,float s3){
    static_assert(D==D092);std::array<float,K> h{};std::array<float,J> z{};std::array<float,O> v{};
    std::copy(b1,b1+K,h.begin());std::copy(b2,b2+J,z.begin());std::copy(b3,b3+O,v.begin());
    for(int i=0;i<D;++i){float f=std::clamp((x[i]-mean[i])/scale[i],-30.f,30.f)*s1;for(int j=0;j<K;++j)h[j]+=f*w1[i*K+j];}
    for(auto& f:h)f=std::max(0.f,f)*s2;
    for(int i=0;i<K;++i)for(int j=0;j<J;++j)z[j]+=h[i]*w2[i*J+j];
    for(auto& f:z)f=std::max(0.f,f)*s3;
    for(int i=0;i<J;++i)for(int j=0;j<O;++j)v[j]+=z[i]*w3[i*O+j];
    for(auto& f:v)f=sigmoid(f);return v;
}
Presence blend092(const Feature092& x,const Presence& prior){
    namespace a=recognition092::general;namespace b=recognition092::specialist;namespace m=recognition092;
    auto u=predict092<a::D,a::K,a::J,a::O>(x,a::mean,a::scale,a::b1,a::b2,a::b3,a::w1,a::w2,a::w3,a::s1,a::s2,a::s3);
    auto v=predict092<b::D,b::K,b::J,b::O>(x,b::mean,b::scale,b::b1,b::b2,b::b3,b::w1,b::w2,b::w3,b::s1,b::s2,b::s3);
    Presence p=prior;
    for(size_t k=0;k<p.size();++k)if(m::generalWeight[k]+m::specialistWeight[k]>0){
        float q=std::clamp(m::legacyWeight[k]*prior[k]+m::generalWeight[k]*u[k]+m::specialistWeight[k]*v[k],1.e-6f,1.f-1.e-6f);
        p[k]=sigmoid(std::log(q/(1.f-q))-m::logitThreshold[k]);
    }
    return p;
}
