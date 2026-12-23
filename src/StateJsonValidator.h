#pragma once
// TG-0914 standalone C++17 session JSON validator.
// Session controls are optional for backwards compatibility; absent
// quarterNoteSidechain and bassSubMuted mean disabled.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <set>
#include <vector>
#include <limits>
#include <cmath>
#include <sstream>
#include <locale>
#include <optional>
#include <map>
#include "StateSerializer.h"

namespace tgstate {
namespace json_detail {
constexpr std::size_t MaxBytes=1024u*1024u, MaxDepth=32, MaxValues=100000;
struct Parser {
    std::string_view s;
    std::size_t i=0, values=0;
    void ws() { while(i<s.size()&&(s[i]==' '||s[i]=='\t'||s[i]=='\r'||s[i]=='\n')) ++i; }
    bool take(char c) { ws(); if(i==s.size()||s[i]!=c) return false; ++i; return true; }
    bool literal(std::string_view v) { ws(); if(s.substr(i,v.size())!=v) return false; i+=v.size(); return true; }
    static bool digit(char c) { return c>='0'&&c<='9'; }
    bool hex4(std::uint32_t& v) {
        v=0;
        for(int k=0;k<4;++k) {
            if(i==s.size()) return false;
            char c=s[i++]; unsigned n;
            if(c>='0'&&c<='9') n=c-'0';
            else if(c>='a'&&c<='f') n=c-'a'+10;
            else if(c>='A'&&c<='F') n=c-'A'+10;
            else return false;
            v=(v<<4)|n;
        }
        return true;
    }
    static void utf8(std::string& out,std::uint32_t c) {
        if(c<0x80) out.push_back(static_cast<char>(c));
        else if(c<0x800) {
            out.push_back(static_cast<char>(0xc0|(c>>6)));
            out.push_back(static_cast<char>(0x80|(c&63)));
        } else if(c<0x10000) {
            out.push_back(static_cast<char>(0xe0|(c>>12)));
            out.push_back(static_cast<char>(0x80|((c>>6)&63)));
            out.push_back(static_cast<char>(0x80|(c&63)));
        } else {
            out.push_back(static_cast<char>(0xf0|(c>>18)));
            out.push_back(static_cast<char>(0x80|((c>>12)&63)));
            out.push_back(static_cast<char>(0x80|((c>>6)&63)));
            out.push_back(static_cast<char>(0x80|(c&63)));
        }
    }
    bool string(std::string& out) {
        out.clear(); if(!take('"')) return false;
        while(i<s.size()) {
            unsigned c=static_cast<unsigned char>(s[i++]);
            if(c=='"') return true;
            if(c<32) return false;
            if(c=='\\') {
                if(i==s.size()) return false;
                char e=s[i++];
                switch(e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t u;
                        if(!hex4(u)) return false;
                        if(u>=0xd800&&u<=0xdbff) {
                            if(s.substr(i,2)!="\\u") return false;
                            i+=2; std::uint32_t low;
                            if(!hex4(low)||low<0xdc00||low>0xdfff) return false;
                            u=0x10000+((u-0xd800)<<10)+(low-0xdc00);
                        } else if(u>=0xdc00&&u<=0xdfff) return false;
                        utf8(out,u); break;
                    }
                    default: return false;
                }
            } else if(c<128) out.push_back(static_cast<char>(c));
            else {
                unsigned n; std::uint32_t u,min;
                if(c>=0xc2&&c<=0xdf) { n=1; u=c&31; min=0x80; }
                else if(c>=0xe0&&c<=0xef) { n=2; u=c&15; min=0x800; }
                else if(c>=0xf0&&c<=0xf4) { n=3; u=c&7; min=0x10000; }
                else return false;
                while(n--) {
                    if(i==s.size()) return false;
                    unsigned b=static_cast<unsigned char>(s[i++]);
                    if((b&0xc0)!=0x80) return false;
                    u=(u<<6)|(b&63);
                }
                if(u<min||u>0x10ffff||(u>=0xd800&&u<=0xdfff)) return false;
                utf8(out,u);
            }
        }
        return false;
    }
    bool number() {
        ws(); if(i<s.size()&&s[i]=='-') ++i;
        if(i==s.size()||!digit(s[i])) return false;
        if(s[i]=='0') ++i;
        else while(i<s.size()&&digit(s[i])) ++i;
        if(i<s.size()&&s[i]=='.') {
            ++i; auto start=i; while(i<s.size()&&digit(s[i])) ++i;
            if(i==start) return false;
        }
        if(i<s.size()&&(s[i]=='e'||s[i]=='E')) {
            ++i; if(i<s.size()&&(s[i]=='+'||s[i]=='-')) ++i;
            auto start=i; while(i<s.size()&&digit(s[i])) ++i;
            if(i==start) return false;
        }
        return true;
    }
    bool uint(std::uint64_t& v,std::uint64_t max) {
        ws(); if(i==s.size()||!digit(s[i])) return false;
        v=0;
        if(s[i]=='0') { ++i; return true; }
        while(i<s.size()&&digit(s[i])) {
            unsigned d=s[i++]-'0';
            if(d>max||v>(max-d)/10) return false;
            v=v*10+d;
        }
        return true;
    }
    bool boolean(bool& v) {
        if(literal("true")) { v=true; return true; }
        if(literal("false")) { v=false; return true; }
        return false;
    }
    bool finiteNumber(double& v) {
        ws(); const auto start=i;
        if(!number()) return false;
        std::istringstream input{std::string(s.substr(start,i-start))};
        input.imbue(std::locale::classic());
        return bool(input>>v) && input.eof() && std::isfinite(v);
    }
    bool boundedInt(int& v,int min,int max) {
        ws(); bool negative=i<s.size()&&s[i]=='-';
        if(negative) { ++i; if(i==s.size()||!digit(s[i])) return false; }
        std::uint64_t n;
        if(!uint(n,negative?std::uint64_t(-std::int64_t(min)):std::uint64_t(max))) return false;
        const auto signedValue=negative?-std::int64_t(n):std::int64_t(n);
        if(signedValue<min||signedValue>max) return false;
        v=static_cast<int>(signedValue); return true;
    }
    bool value(std::size_t depth) {
        ws(); if(depth>MaxDepth||++values>MaxValues||i==s.size()) return false;
        char c=s[i];
        if(c=='"') { std::string tmp; return string(tmp); }
        if(c=='t') return literal("true");
        if(c=='f') return literal("false");
        if(c=='n') return literal("null");
        if(c=='[') {
            ++i; if(take(']')) return true;
            do { if(!value(depth+1)) return false; } while(take(','));
            return take(']');
        }
        if(c=='{') {
            ++i; if(take('}')) return true;
            std::set<std::string> keys;
            do {
                std::string key;
                if(!string(key)||!keys.insert(key).second||!take(':')||!value(depth+1)) return false;
            } while(take(','));
            return take('}');
        }
        return number();
    }
};
} // namespace json_detail

struct HitJsonFields {
    double manualMs=0, gain=1;
    bool locked=false, deleted=false, muted=false;
    std::string customName;
    int regionBegin=-1, regionEnd=-1, regionFadeIn=0, regionFadeOut=0, sourceSlot=-1;
    // Optional for legacy sessions; when present, equals Marker::id, not array index.
    std::optional<std::uint64_t> id;
    // Optional mirror of MarkerFlags::IsolatedOrigin; binary flag is authoritative.
    std::optional<bool> isolatedOrigin;
};

namespace json_detail {
inline bool hitMetadata(Parser& p,HitJsonFields& h) {
    constexpr int MaxFrames=256*1024*1024/4;
    if(++p.values>MaxValues||!p.take('{')) return false;
    if(p.take('}')) return true;
    std::set<std::string> keys;
    do {
        std::string key;
        if(++p.values>MaxValues||!p.string(key)||!keys.insert(key).second||!p.take(':')) return false;
        if(key=="id") {
            std::uint64_t id;
            if(!p.uint(id,std::numeric_limits<std::uint64_t>::max())) return false;
            h.id=id;
        } else if(key=="isolatedOrigin") {
            bool v;
            if(!p.boolean(v)) return false;
            h.isolatedOrigin=v;
        } else if(key=="manualMs") {
            if(!p.finiteNumber(h.manualMs)||std::abs(h.manualMs)>30000) return false;
        } else if(key=="gain") {
            if(!p.finiteNumber(h.gain)||h.gain<0||h.gain>std::numeric_limits<float>::max()) return false;
        } else if(key=="locked") { if(!p.boolean(h.locked)) return false; }
        else if(key=="deleted") { if(!p.boolean(h.deleted)) return false; }
        else if(key=="muted") { if(!p.boolean(h.muted)) return false; }
        else if(key=="customName") {
            if(!p.string(h.customName)||h.customName.size()>160||h.customName.find('\0')!=std::string::npos) return false;
            std::size_t chars=0;
            for(unsigned char c:h.customName) if((c&0xc0)!=0x80) ++chars;
            if(chars>40) return false;
        } else if(key=="regionBegin") { if(!p.boundedInt(h.regionBegin,-1,MaxFrames)) return false; }
        else if(key=="regionEnd") { if(!p.boundedInt(h.regionEnd,-1,MaxFrames)) return false; }
        else if(key=="regionFadeIn") { if(!p.boundedInt(h.regionFadeIn,0,MaxFrames)) return false; }
        else if(key=="regionFadeOut") { if(!p.boundedInt(h.regionFadeOut,0,MaxFrames)) return false; }
        else if(key=="sourceSlot") { if(!p.boundedInt(h.sourceSlot,-1,14)) return false; }
        else if(!p.value(4)) return false;
    } while(p.take(','));
    return p.take('}');
}
} // namespace json_detail

struct SessionJsonFields {
    bool emptySession=false;
    std::string sourceDisplayName;
    std::uint32_t sourceSampleRate=0;
    std::uint64_t sourceFrameCount=0;
    std::uint64_t editCounter=0;
    std::vector<HitJsonFields> hits;
    std::optional<std::uint32_t> activeTab;
    // True: isolated timeline is active; alternateHits then holds original detection.
    // False or absent: original timeline is active; alternateHits holds isolated detection.
    std::optional<bool> isolationActive;
    std::optional<bool> quarterNoteSidechain;
    std::optional<bool> bassSubMuted;
};

// Output remains unchanged on validation failure. Unknown keys are allowed
// for forward compatibility, but must contain syntactically valid JSON.
// For empty sessions, source metadata may be omitted or must be empty/zero.
inline bool validateSessionJson(std::string_view json,SessionJsonFields& out) {
    using namespace json_detail;
    if(json.empty()||json.size()>MaxBytes) return false;
    Parser p{json}; SessionJsonFields candidate;
    bool empty=false,name=false,rate=false,frames=false;
    std::set<std::string> keys;
    if(!p.take('{')||p.take('}')) return false;
    do {
        std::string key;
        if(++p.values>MaxValues||!p.string(key)||!keys.insert(key).second||!p.take(':')) return false;
        if(key=="emptySession") {
            if(p.literal("true")) candidate.emptySession=true;
            else if(p.literal("false")) candidate.emptySession=false;
            else return false;
            empty=true;
        } else if(key=="sourceDisplayName") {
            if(!p.string(candidate.sourceDisplayName)||candidate.sourceDisplayName.size()>4096||
               candidate.sourceDisplayName.find('\0')!=std::string::npos) return false;
            name=true;
        } else if(key=="sourceSampleRate") {
            std::uint64_t v;
            if(!p.uint(v,384000)) return false;
            candidate.sourceSampleRate=static_cast<std::uint32_t>(v); rate=true;
        } else if(key=="sourceFrameCount") {
            if(!p.uint(candidate.sourceFrameCount,256ull*1024*1024/4)) return false;
            frames=true;
        } else if(key=="isolationActive") {
            bool v;
            if(!p.boolean(v)) return false;
            candidate.isolationActive=v;
        } else if(key=="quarterNoteSidechain") {
            bool v;
            if(!p.boolean(v)) return false;
            candidate.quarterNoteSidechain=v;
        } else if(key=="bassSubMuted") {
            bool v;
            if(!p.boolean(v)) return false;
            candidate.bassSubMuted=v;
        } else if(key=="activeTab") {
            std::uint64_t v;
            if(!p.uint(v,std::numeric_limits<std::uint32_t>::max())) return false;
            candidate.activeTab=static_cast<std::uint32_t>(v);
        } else if(key=="editCounter") {
            if(!p.uint(candidate.editCounter,std::numeric_limits<std::uint64_t>::max())) return false;
        } else if(key=="hits") {
            if(!p.take('[')) return false;
            if(!p.take(']')) {
                do {
                    HitJsonFields hit;
                    if(candidate.hits.size()>=100000||!hitMetadata(p,hit)) return false;
                    candidate.hits.push_back(hit);
                } while(p.take(','));
                if(!p.take(']')) return false;
            }
        } else if(!p.value(2)) return false;
    } while(p.take(','));
    if(!p.take('}')) return false;
    p.ws(); if(p.i!=json.size()||!empty) return false;
    if(candidate.emptySession) {
        if(!candidate.sourceDisplayName.empty()||candidate.sourceSampleRate||candidate.sourceFrameCount) return false;
    } else {
        if(!name||!rate||!frames||candidate.sourceDisplayName.empty()||
           candidate.sourceSampleRate<8000||!candidate.sourceFrameCount) return false;
    }
    if(candidate.emptySession&&!candidate.hits.empty()) return false;
    std::set<std::uint64_t> hitIds;
    for(const auto& h:candidate.hits) {
        if(h.id&&!hitIds.insert(*h.id).second) return false;
        if(h.isolatedOrigin.has_value()&&!h.id.has_value()) return false;
        if(h.regionBegin==-1||h.regionEnd==-1) {
            if(h.regionBegin!=-1||h.regionEnd!=-1||h.regionFadeIn||h.regionFadeOut) return false;
        } else {
            if(h.regionEnd<=h.regionBegin||std::uint64_t(h.regionEnd)>candidate.sourceFrameCount) return false;
            const int length=h.regionEnd-h.regionBegin;
            if(h.regionFadeIn>length||h.regionFadeOut>length) return false;
        }
    }
    out=candidate; return true;
}

// Optional hit IDs must reference existing binary markers when the caller has them.
// Missing IDs remain accepted for legacy sessions; never infer an ID from position.
inline bool validateHitMarkerIds(const SessionJsonFields& fields,const std::set<std::uint64_t>& markerIds) {
    for(const auto& hit:fields.hits) if(hit.id&&markerIds.count(*hit.id)==0) return false;
    return true;
}

// Reconstruction contract: partition persisted markers by IsolatedOrigin, join metadata
// by ID only, and populate neural.hits from the isolated partition using sourceSlot.
// isolatedHits(neural) reconstructs that partition, not a second copy of its events.
// Never append an already persisted ID or replace a persisted edited hit with a
// regenerated hit. In particular, locked or nonzero manualMs always wins; preserve
// the entire persisted hit (including deletion, gain and region metadata).
inline bool preserveHitOnReconstruction(const Marker& marker,const HitJsonFields& hit) noexcept {
    return (marker.flags & (MarkerFlags::Locked|MarkerFlags::ManualPosition))!=0 ||
           hit.locked || hit.manualMs!=0;
}

// Optional origin metadata must agree with the authoritative binary flag.
inline bool validateHitMarkerOrigins(const SessionJsonFields& fields,const std::vector<Marker>& markers) {
    std::map<std::uint64_t,bool> origins;
    for(const auto& marker:markers)
        if(!origins.emplace(marker.id,(marker.flags & MarkerFlags::IsolatedOrigin)!=0).second) return false;
    for(const auto& hit:fields.hits) {
        if(!hit.id) { if(hit.isolatedOrigin.has_value()) return false; continue; }
        const auto it=origins.find(*hit.id);
        if(it==origins.end()||(hit.isolatedOrigin.has_value()&&*hit.isolatedOrigin!=it->second)) return false;
    }
    return true;
}

// Cross-check against already validated binary blocks before publication.
// Caller supplies decoded WAV metadata, not values copied from the JSON.
inline bool validateSessionJson(std::string_view json,bool hasWave,
                                std::uint32_t waveRate,std::uint64_t waveFrames,
                                SessionJsonFields& out) {
    SessionJsonFields candidate;
    if(!validateSessionJson(json,candidate)||candidate.emptySession==hasWave) return false;
    if(hasWave&&(candidate.sourceSampleRate!=waveRate||candidate.sourceFrameCount!=waveFrames)) return false;
    if(!hasWave&&(waveRate||waveFrames)) return false;
    out=candidate; return true;
}
} // namespace tgstate
