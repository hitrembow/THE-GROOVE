// Research-only candidate. Default recogniseAt() remains 0.9.2.
using Feature093=std::array<float,807>;
using Result093=std::array<float,17>;
Feature093 features093(const Wave092& wave){
    Feature093 f{};auto base=features092(wave);std::copy(base.begin(),base.end(),f.begin());
    double a=0,b=0;for(int i=0;i<L092;++i){a+=double(wave[0][i])*wave[0][i];b+=double(wave[1][i])*wave[1][i];}
    const auto& x=wave[b>a?1:0];
    constexpr std::array<int,6> s{0,128,256,512,1024,2048};
    constexpr std::array<int,4> q{0,64,128,256};
    spectrum092<512,4,12,6>(x,s,1000.f,f,617);
    spectrum092<256,4,12,4>(x,q,1000.f,f,731);
    return f;
}
template<int D,int K,int J,int O,typename X>
std::array<float,O> quantized093(const X& x,const float*mean,const float*sd,const float*b1,const float*b2,const float*b3,const std::vector<int8_t>&w1,const std::vector<int8_t>&w2,const std::vector<int8_t>&w3,float s1,float s2,float s3){
    std::array<float,K> h{};std::array<float,J> z{};std::array<float,O> p{};
    std::copy(b1,b1+K,h.begin());std::copy(b2,b2+J,z.begin());std::copy(b3,b3+O,p.begin());
    for(int i=0;i<D;++i){float u=std::clamp((x[i]-mean[i])/sd[i],-25.f,25.f)*s1;for(int j=0;j<K;++j)h[j]+=u*w1[i*K+j];}
    for(int i=0;i<K;++i){float u=std::max(h[i],0.f)*s2;for(int j=0;j<J;++j)z[j]+=u*w2[i*J+j];}
    for(int i=0;i<J;++i){float u=std::max(z[i],0.f)*s3;for(int j=0;j<O;++j)p[j]+=u*w3[i*O+j];}
    for(auto&v:p)v=sigmoid(v);return p;
}
// Build exactly the frozen encoder embedding used by transfer093.py.
template<int D,int K,int J,int O>
void embed093(const Feature093& f,std::array<float,413>& e,int offset,const float*mean,const float*sd,const float*b1,const float*b2,const float*b3,const std::vector<int8_t>&w1,const std::vector<int8_t>&w2,const std::vector<int8_t>&w3,float s1,float s2,float s3){
    std::array<float,K> h{};std::array<float,J> z{};std::array<float,O> p{};
    std::copy(b1,b1+K,h.begin());std::copy(b2,b2+J,z.begin());std::copy(b3,b3+O,p.begin());
    for(int i=0;i<D;++i){float u=std::clamp((f[i]-mean[i])/sd[i],-30.f,30.f)*s1;for(int j=0;j<K;++j)h[j]+=u*w1[i*K+j];}
    for(int i=0;i<K;++i){float u=std::max(h[i],0.f)*s2;for(int j=0;j<J;++j)z[j]+=u*w2[i*J+j];}
    for(int i=0;i<J;++i){z[i]=std::max(z[i],0.f);float u=z[i]*s3;for(int j=0;j<O;++j)p[j]+=u*w3[i*O+j];}
    std::copy(z.begin(),z.end(),e.begin()+offset);
    std::copy(p.begin(),p.end(),e.begin()+offset+J);
}
Result093 run093(const Feature093& f,bool transfer){
    if(!transfer){namespace m=recognition093::learned;return quantized093<807,192,96,17>(f,m::mean,m::scale,m::b1,m::b2,m::b3,m::w1,m::w2,m::w3,m::scale_w1,m::scale_w2,m::scale_w3);}
    namespace a=recognition092::general;namespace b=recognition092::specialist;namespace m=recognition093::transfer;
    std::array<float,413> e{};embed093<a::D,a::K,a::J,a::O>(f,e,0,a::mean,a::scale,a::b1,a::b2,a::b3,a::w1,a::w2,a::w3,a::s1,a::s2,a::s3);
    embed093<b::D,b::K,b::J,b::O>(f,e,111,b::mean,b::scale,b::b1,b::b2,b::b3,b::w1,b::w2,b::w3,b::s1,b::s2,b::s3);
    std::copy(f.begin()+617,f.end(),e.begin()+223);Result093 p{};std::copy(m::b,m::b+17,p.begin());
    for(int i=0;i<413;++i){float u=std::clamp((e[i]-m::mean[i])/m::scale[i],-20.f,20.f)*m::scale_w;for(int j=0;j<17;++j)p[j]+=u*m::w[i*17+j];}
    for(auto&v:p)v=sigmoid(v);return p;
}
