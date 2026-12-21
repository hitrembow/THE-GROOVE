// 0.9.4 research only. Reuse 0.9.2 frozen embeddings and identical frontend.
Result093 run094(const Feature093& f){
    namespace a=recognition092::general;namespace b=recognition092::specialist;namespace m=recognition094;
    std::array<float,413> e{};embed093<a::D,a::K,a::J,a::O>(f,e,0,a::mean,a::scale,a::b1,a::b2,a::b3,a::w1,a::w2,a::w3,a::s1,a::s2,a::s3);
    embed093<b::D,b::K,b::J,b::O>(f,e,111,b::mean,b::scale,b::b1,b::b2,b::b3,b::w1,b::w2,b::w3,b::s1,b::s2,b::s3);
    std::copy(f.begin()+617,f.end(),e.begin()+223);Result093 p{};std::copy(m::b,m::b+17,p.begin());
    for(int i=0;i<413;++i){float u=std::clamp((e[i]-m::mean[i])/m::scale[i],-20.f,20.f)*m::scale_w;for(int j=0;j<17;++j)p[j]+=u*m::w[i*17+j];}
    for(auto&v:p)v=sigmoid(v);return p;
}
