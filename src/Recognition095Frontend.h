// Research only. Retain all other 0.9.4 scores exactly; do not alter default 0.9.2.
Result093 run095(const Feature093& f){
    namespace a=recognition092::general;namespace b=recognition092::specialist;namespace m=recognition095;
    auto p=run094(f);
    std::array<float,413> e{};embed093<a::D,a::K,a::J,a::O>(f,e,0,a::mean,a::scale,a::b1,a::b2,a::b3,a::w1,a::w2,a::w3,a::s1,a::s2,a::s3);
    embed093<b::D,b::K,b::J,b::O>(f,e,111,b::mean,b::scale,b::b1,b::b2,b::b3,b::w1,b::w2,b::w3,b::s1,b::s2,b::s3);
    std::copy(f.begin()+617,f.end(),e.begin()+223);
    auto input=[&](int i){return i<413?e[i]:f[i-413];};
    std::array<float,4> q{};
    if constexpr(m::nonlinear){
        std::array<float,m::H> h{};std::array<float,m::J> z{};
        std::copy(m::b1,m::b1+m::H,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());std::copy(m::b3,m::b3+4,q.begin());
        for(int i=0;i<m::D;++i){float u=std::clamp((input(i)-m::mean[i])/m::scale[i],-20.f,20.f)*m::s1;for(int j=0;j<m::H;++j)h[j]+=u*m::w1[i*m::H+j];}
        for(int i=0;i<m::H;++i){float u=std::max(0.f,h[i])*m::s2;for(int j=0;j<m::J;++j)z[j]+=u*m::w2[i*m::J+j];}
        for(int i=0;i<m::J;++i){float u=std::max(0.f,z[i])*m::s3;for(int j=0;j<4;++j)q[j]+=u*m::w3[i*4+j];}
    }else{
        std::copy(m::b1,m::b1+4,q.begin());
        for(int i=0;i<m::D;++i){float u=std::clamp((input(i)-m::mean[i])/m::scale[i],-20.f,20.f)*m::s1;for(int j=0;j<4;++j)q[j]+=u*m::w1[i*4+j];}
    }
    for(int j=0;j<4;++j)p[m::active[j]]=sigmoid(q[j]);
    return p;
}
