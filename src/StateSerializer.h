#pragma once
// TG-0914 wire codec, C++17, no JUCE or processor dependencies.
// Session JSON semantics and WAV decoding remain caller responsibilities.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace tgstate {
using Bytes = std::vector<std::uint8_t>;
constexpr std::size_t MiB = 1024u * 1024u;
constexpr std::size_t MaxState = 256u * MiB, MaxWave = 128u * MiB, MaxSession = MiB;
constexpr std::uint32_t MaxMarkers = 100000, MaxStems = 32, MaxBlocks = 64;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559, "IEEE float required");

inline std::uint32_t crc32(const std::uint8_t* p, std::size_t n) noexcept {
    std::uint32_t c = 0xffffffffu;
    while(n--) {
        c ^= *p++;
        for(int k=0;k<8;++k) c=(c>>1)^((c&1u)?0xedb88320u:0u);
    }
    return c^0xffffffffu;
}
inline bool verifyCRC32(const std::uint8_t* p,std::size_t n,std::uint32_t expected) noexcept {
    return (p || !n) && crc32(p,n)==expected;
}
struct Reader {
    const std::uint8_t* p;
    std::size_t n;
    bool take(std::size_t count,const std::uint8_t*& out) {
        if(count>n || (!p && count)) return false;
        out=p; if(count) p+=count; n-=count; return true;
    }
    bool integer(unsigned width,std::uint64_t& v) {
        const std::uint8_t* q;
        if(width>8 || !take(width,q)) return false;
        v=0; for(unsigned i=0;i<width;++i) v|=std::uint64_t(q[i])<<(8*i);
        return true;
    }
    bool u32(std::uint32_t& v) { std::uint64_t x; if(!integer(4,x)) return false; v=static_cast<std::uint32_t>(x); return true; }
    bool u64(std::uint64_t& v) { return integer(8,v); }
    bool f32(float& v) { std::uint32_t x; if(!u32(x)) return false; std::memcpy(&v,&x,4); return std::isfinite(v); }
};
inline void put(Bytes& b,std::uint64_t v,unsigned width) {
    for(unsigned i=0;i<width;++i) b.push_back(static_cast<std::uint8_t>(v>>(8*i)));
}
inline void putFloat(Bytes& b,float v) { std::uint32_t x; std::memcpy(&x,&v,4); put(b,x,4); }
inline void tag(Bytes& b,const char* s) { for(int i=0;i<4;++i) b.push_back(static_cast<std::uint8_t>(s[i])); }
struct Legacy { std::uint32_t view=0,move=0; bool sync=false; };
inline bool readLegacy(Reader& r,Legacy& out) {
    Reader t=r; Legacy v; std::uint32_t magic; std::uint64_t sync;
    if(!t.u32(magic)||magic!=0x54473131u||!t.u32(v.view)||!t.u32(v.move)||!t.integer(1,sync)) return false;
    // Match old signed preference clamping, without implementation-defined casts.
    v.view=(v.view&0x80000000u)?0u:std::min(v.view,2u);
    v.move=(v.move&0x80000000u)?0u:std::min(v.move,2u);
    v.sync=sync!=0; out=v; r=t; return true;
}
// Stable wire IDs mirror groove::Instrument without importing engine dependencies.
enum class InstrumentId : std::uint32_t {
    All=0, Unknown=1, Kick=2, HiHat=3, Shaker=4, Conga=5, Bongo=6, Timbale=7, HandDrum=8, TopPerc=9, Clap=10, OpenHat=11, ClosedHat=12, Snare=13, Tom=14, Crash=15, Rimshot=16, Clave=17, Cowbell=18, ClapGhost=19, Count=20
};
constexpr std::uint32_t instrumentId(std::uint32_t value) noexcept {
    return value < 20u ? value : 1u;
}
// Count is a sentinel, not a persisted instrument. Slots remain independent IDs.
inline constexpr std::array<std::uint32_t,15> ModelSlotInstrumentIds{{11,12,3,4,10,13,5,6,7,2,14,15,16,17,18}};
struct ModelSlotMapping { std::size_t slot; std::uint32_t instrument; };
constexpr ModelSlotMapping modelSlotMapping(std::size_t slot,bool grouped) noexcept {
    return {slot, slot >= ModelSlotInstrumentIds.size() ? 1u :
        grouped && slot==5 ? 19u : grouped && slot==6 ? 8u :
        grouped && slot==8 ? 1u : ModelSlotInstrumentIds[slot]};
}
// Bit zero is reserved for the mandatory block-header flag; payload flags start at bit one.
namespace StemFlags {
    constexpr std::uint32_t Supported=1u<<1, Grouped=1u<<2, Adaptive=1u<<3;
    constexpr std::uint32_t Mask=Supported|Grouped|Adaptive;
}
namespace MarkerFlags {
    constexpr std::uint32_t Locked=1u<<1, InstrumentManual=1u<<2, GridProtected=1u<<3,
        ManualUnlock=1u<<4, Deleted=1u<<5, Duplicate=1u<<6, IntrinsicGridLock=1u<<7,
        Muted=1u<<8, ManualPosition=1u<<9, IsolatedOrigin=1u<<10;
    constexpr std::uint32_t Mask=Locked|InstrumentManual|GridProtected|ManualUnlock|Deleted|Duplicate|IntrinsicGridLock|Muted|ManualPosition|IsolatedOrigin;
}
static_assert((StemFlags::Mask & 1u)==0 && (MarkerFlags::Mask & 1u)==0, "Reserved block flag");
// IsolatedOrigin identifies the isolated timeline, independent of which timeline is active.
// Unset means original detection (including legacy records). IDs are unique across both timelines.
struct Marker { std::uint64_t id=0,frame=0; std::uint32_t instrument=0; float velocity=0,confidence=0; std::uint32_t flags=0; };
// NeuralSeparation wire contract: Stem::id is the zero-based model slot (0..14),
// never the instrument ID. Stem::instrument stores modelSlotMapping(id, grouped).instrument.
// Legacy wire decoding remains permissive; integration must validate slot identity.
constexpr bool validStemSlot(std::uint64_t id) noexcept { return id < ModelSlotInstrumentIds.size(); }
struct Stem { std::uint64_t id=0,frames=0; std::uint32_t instrument=0,flags=0,channels=0; std::vector<float> planar; };
// waveRef: 0 = embedded WAV, 1 = parent WAV, 2 = preceding saved tab's WAV.
struct SavedTab {
    std::uint32_t index=0, waveRef=0;
    Bytes data;
};
struct State {
    Legacy preferences;
    bool legacyOnly=false;
    Bytes wave;
    std::vector<Marker> markers;
    std::vector<Stem> stems;
    std::string sessionJson;
    std::vector<SavedTab> tabs;
};
inline bool audioSize(std::uint32_t channels,std::uint64_t frames,std::uint64_t& bytes) {
    if(!channels||channels>8||frames>MaxState/(4u*channels)) return false;
    bytes=frames*channels*4u; return true;
}
// Basic RIFF envelope and PCM/float metadata validation. Full audio decoding
// (including extensible formats) is intentionally delegated to the integration.
struct WaveInfo { std::uint32_t rate=0,channels=0; std::uint64_t frames=0; };
inline bool waveInfo(const std::uint8_t* p,std::size_t n,WaveInfo& out) {
    if(n<12||n>MaxWave||std::memcmp(p,"RIFF",4)||std::memcmp(p+8,"WAVE",4)) return false;
    Reader r{p+4,n-4}; std::uint32_t size;
    const std::uint8_t* q;
    if(!r.u32(size)||size!=n-8||!r.take(4,q)) return false;
    WaveInfo w; bool fmt=false,data=false; std::uint32_t align=0,dataSize=0;
    while(r.n) {
        std::uint32_t len; const std::uint8_t* name;
        if(!r.take(4,name)||!r.u32(len)||!r.take(len,q)) return false;
        if(!std::memcmp(name,"fmt ",4)) {
            if(fmt||len<16) return false;
            Reader f{q,len}; std::uint64_t format,ch,block,bits; std::uint32_t byteRate;
            if(!f.integer(2,format)||!f.integer(2,ch)||!f.u32(w.rate)||!f.u32(byteRate)||!f.integer(2,block)||!f.integer(2,bits)) return false;
            if(!ch||ch>8||w.rate<8000||w.rate>384000) return false;
            if(!((format==1&&(bits==8||bits==16||bits==24||bits==32))||(format==3&&(bits==32||bits==64)))) return false;
            if(block!=ch*(bits/8)||byteRate!=w.rate*block) return false;
            w.channels=static_cast<std::uint32_t>(ch); align=static_cast<std::uint32_t>(block); fmt=true;
        } else if(!std::memcmp(name,"data",4)) {
            if(data) return false;
            data=true; dataSize=len;
        }
        if((len&1u)&&!r.take(1,q)) return false;
    }
    if(!fmt||!data||!align||dataSize%align) return false;
    w.frames=dataSize/align; std::uint64_t bytes;
    if(!w.frames||!audioSize(w.channels,w.frames,bytes)) return false;
    out=w; return true;
}
inline bool sessionEnvelope(const std::string& s) {
    // Only the envelope: full UTF-8/JSON grammar, depth, keys and references
    // must be checked by the session adapter before publishing a snapshot.
    if(s.empty()||s.size()>MaxSession) return false;
    auto first=s.find_first_not_of(" \t\r\n"),last=s.find_last_not_of(" \t\r\n");
    return first!=std::string::npos && s[first]=='{' && s[last]=='}';
}
inline bool appendBlock(Bytes& out,const char* name,const Bytes& payload,bool mandatory=true) {
    if(out.size()>MaxState-20||payload.size()>MaxState-20-out.size()) return false;
    tag(out,name); put(out,1,2); put(out,mandatory?1:0,2); put(out,payload.size(),8);
    put(out,crc32(payload.data(),payload.size()),4);
    out.insert(out.end(),payload.begin(),payload.end()); return true;
}
inline bool serialize(const State& s,Bytes& result,bool sharedWave=false) {
    if(s.preferences.view>2||s.preferences.move>2) return false;
    Bytes b; put(b,0x54473131u,4); put(b,s.preferences.view,4); put(b,s.preferences.move,4); put(b,s.preferences.sync,1);
    if(s.legacyOnly) {
        if(!s.wave.empty()||!s.markers.empty()||!s.stems.empty()||!s.sessionJson.empty()||!s.tabs.empty()||sharedWave) return false;
        result.swap(b); return true;
    }
    if(!sessionEnvelope(s.sessionJson)||s.markers.size()>MaxMarkers||s.stems.size()>MaxStems||s.tabs.size()>2||(sharedWave&&(s.wave.empty()||!s.tabs.empty()))) return false;
    const bool empty=s.wave.empty(); WaveInfo w; std::uint64_t decoded=0;
    if(empty) { if(!s.markers.empty()||!s.stems.empty()) return false; }
    else if(!waveInfo(s.wave.data(),s.wave.size(),w)||!audioSize(w.channels,w.frames,decoded)) return false;
    // Preflight all sizes before allocating output or block buffers.
    std::uint64_t total=33+20+4+s.sessionJson.size();
    if(!empty) total+=20+8+(sharedWave?0:s.wave.size())+20+4+32*s.markers.size()+20+4;
    if(!s.tabs.empty()){
        total+=24;
        std::set<std::uint32_t> tabIds;
        for(const auto& tab:s.tabs){
            if(total>MaxState-16||tab.index>1||tab.waveRef>2||!tabIds.insert(tab.index).second||tab.data.empty()||tab.data.size()>MaxState-total-16) return false;
            total+=16+tab.data.size();
        }
    }
    std::set<std::uint64_t> ids;
    for(const auto& m:s.markers)
        if(m.frame>=w.frames||!ids.insert(m.id).second||!std::isfinite(m.velocity)||!std::isfinite(m.confidence)) return false;
    ids.clear();
    for(const auto& st:s.stems) {
        std::uint64_t bytes;
        if(!ids.insert(st.id).second||st.frames!=w.frames||!audioSize(st.channels,st.frames,bytes)||bytes/4!=st.planar.size()||bytes>MaxState-decoded) return false;
        decoded+=bytes; total+=36+bytes;
        if(total>MaxState) return false;
        for(float f:st.planar) if(!std::isfinite(f)) return false;
    }
    if(total>MaxState) return false;
    b.reserve(static_cast<std::size_t>(total));
    tag(b,"TGST"); put(b,1,2); put(b,0,2); put(b,total-33,8); put(b,(empty?1:4)+(s.tabs.empty()?0:1),4);
    if(!empty) {
        { Bytes p; p.reserve(8+(sharedWave?0:s.wave.size())); put(p,sharedWave?0:s.wave.size(),8); if(!sharedWave)p.insert(p.end(),s.wave.begin(),s.wave.end()); if(!appendBlock(b,"WAVE",p)) return false; }
        { Bytes p; put(p,s.markers.size(),4); for(const auto& m:s.markers) { put(p,m.id,8); put(p,m.frame,8); put(p,m.instrument,4); putFloat(p,m.velocity); putFloat(p,m.confidence); put(p,m.flags,4); } if(!appendBlock(b,"MARK",p)) return false; }
        { Bytes p; put(p,s.stems.size(),4); for(const auto& st:s.stems) { put(p,st.id,8); put(p,st.instrument,4); put(p,st.flags,4); put(p,st.channels,4); put(p,st.frames,8); put(p,st.planar.size()*4ull,8); for(float f:st.planar) putFloat(p,f); } if(!appendBlock(b,"STEM",p)) return false; }
    }
    { Bytes p; put(p,s.sessionJson.size(),4); p.insert(p.end(),s.sessionJson.begin(),s.sessionJson.end()); if(!appendBlock(b,"SESS",p)) return false; }
    if(!s.tabs.empty()){
        Bytes p; put(p,s.tabs.size(),4);
        for(const auto& tab:s.tabs){put(p,tab.index,4);put(p,tab.waveRef,4);put(p,tab.data.size(),8);p.insert(p.end(),tab.data.begin(),tab.data.end());}
        if(!appendBlock(b,"TABS",p,false)) return false;
    }
    if(b.size()!=total) return false;
    result.swap(b); return true;
}
inline bool deserialize(const void* data,std::size_t size,State& result,const Bytes* sharedWave=nullptr) {
    if(!data||size<13||size>MaxState) return false;
    Reader r{static_cast<const std::uint8_t*>(data),size}; State s;
    if(!readLegacy(r,s.preferences)) return false;
    if(!r.n) { s.legacyOnly=true; result=std::move(s); return true; }
    const std::uint8_t* q; std::uint64_t major,minor,length; std::uint32_t count;
    if(!r.take(4,q)||std::memcmp(q,"TGST",4)||!r.integer(2,major)||major!=1||!r.integer(2,minor)||!r.u64(length)||!r.u32(count)||length!=r.n||count>MaxBlocks) return false;
    std::array<Reader,5> blocks{{{nullptr,0},{nullptr,0},{nullptr,0},{nullptr,0},{nullptr,0}}};
    std::array<bool,5> seen{},present{};
    const char* names[]={"WAVE","MARK","STEM","SESS","TABS"};
    for(std::uint32_t i=0;i<count;++i) {
        const std::uint8_t* name; std::uint64_t version,flags,len; std::uint32_t crc;
        if(!r.take(4,name)||!r.integer(2,version)||!r.integer(2,flags)||!r.u64(len)||!r.u32(crc)||len>r.n||!r.take(static_cast<std::size_t>(len),q)||!verifyCRC32(q,static_cast<std::size_t>(len),crc)) return false;
        int k=0; while(k<5&&std::memcmp(name,names[k],4)) ++k;
        if(k<5) { if(seen[k]) return false; seen[k]=true; }
        if(k==5||version!=1) { if(flags&1u) return false; continue; }
        if(flags&~1ull) return false;
        present[k]=true; blocks[k]={q,static_cast<std::size_t>(len)};
    }
    if(r.n||!present[3]||present[0]!=present[1]||present[0]!=present[2]) return false;
    auto j=blocks[3]; std::uint32_t jsonLen;
    if(!j.u32(jsonLen)||jsonLen>MaxSession||jsonLen!=j.n||!j.take(jsonLen,q)) return false;
    s.sessionJson.assign(reinterpret_cast<const char*>(q),jsonLen);
    if(!sessionEnvelope(s.sessionJson)) return false;
    if(present[0]) {
        auto a=blocks[0]; std::uint64_t waveLen; WaveInfo w; std::uint64_t decoded;
        if(!a.u64(waveLen)||waveLen>MaxWave||waveLen!=a.n||!a.take(static_cast<std::size_t>(waveLen),q)) return false;
        if(!waveLen&&sharedWave){q=sharedWave->data();waveLen=sharedWave->size();}
        else if(sharedWave) return false;
        if(!waveInfo(q,static_cast<std::size_t>(waveLen),w)||!audioSize(w.channels,w.frames,decoded)) return false;
        const auto* waveData=q;
        auto m=blocks[1]; std::uint32_t nm; std::set<std::uint64_t> ids;
        if(!m.u32(nm)||nm>MaxMarkers||m.n!=32ull*nm) return false;
        s.markers.reserve(nm);
        for(std::uint32_t i=0;i<nm;++i) {
            Marker x;
            if(!m.u64(x.id)||!m.u64(x.frame)||!m.u32(x.instrument)||!m.f32(x.velocity)||!m.f32(x.confidence)||!m.u32(x.flags)||x.frame>=w.frames||!ids.insert(x.id).second) return false;
            s.markers.push_back(x);
        }
        auto t=blocks[2]; std::uint32_t ns; ids.clear();
        if(!t.u32(ns)||ns>MaxStems) return false;
        s.stems.reserve(ns);
        for(std::uint32_t i=0;i<ns;++i) {
            Stem st; std::uint64_t len,expected;
            if(!t.u64(st.id)||!t.u32(st.instrument)||!t.u32(st.flags)||!t.u32(st.channels)||!t.u64(st.frames)||!t.u64(len)||!ids.insert(st.id).second||st.frames!=w.frames||!audioSize(st.channels,st.frames,expected)||len!=expected||len>t.n||len>MaxState-decoded) return false;
            decoded+=len; st.planar.resize(static_cast<std::size_t>(len/4));
            for(auto& f:st.planar) if(!t.f32(f)) return false;
            s.stems.push_back(std::move(st));
        }
        if(t.n) return false;
        s.wave.assign(waveData,waveData+static_cast<std::size_t>(waveLen));
    }
    if(present[4]){
        if(sharedWave) return false;
        auto t=blocks[4];std::uint32_t countTabs;std::set<std::uint32_t> ids;
        if(!t.u32(countTabs)||countTabs==0||countTabs>2) return false;
        for(std::uint32_t i=0;i<countTabs;++i){
            SavedTab tab;std::uint64_t len;
            if(!t.u32(tab.index)||!t.u32(tab.waveRef)||!t.u64(len)||tab.index>1||tab.waveRef>2||
               !ids.insert(tab.index).second||!len||len>t.n||!t.take(static_cast<std::size_t>(len),q)) return false;
            tab.data.assign(q,q+static_cast<std::size_t>(len));s.tabs.push_back(std::move(tab));
        }
        if(t.n) return false;
    }
    result=std::move(s); return true;
}
} // namespace tgstate
