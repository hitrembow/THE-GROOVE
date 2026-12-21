#pragma once
#include <vector>
#include <cstdint>
#include <string_view>
namespace groove { namespace recognition092 {
inline std::vector<int8_t> decode(std::string_view input,size_t expected){
    std::vector<int8_t> result;result.reserve(expected);unsigned val=0;int bits=-8;
    for(unsigned char c:input){int n=c>='A'&&c<='Z'?c-'A':c>='a'&&c<='z'?c-'a'+26:c>='0'&&c<='9'?c-'0'+52:c=='+'?62:c=='/'?63:-1;
        if(n<0)break;val=(val<<6)|unsigned(n);bits+=6;if(bits>=0){result.push_back(static_cast<int8_t>((val>>bits)&255u));bits-=8;}
    }if(result.size()!=expected)result.assign(expected,0);return result;
}
#include "Recognition092_00.inc"
#include "Recognition092_01.inc"
#include "Recognition092_02.inc"
#include "Recognition092_03.inc"
#include "Recognition092_04.inc"
#include "Recognition092_05.inc"
#include "Recognition092_06.inc"
#include "Recognition092_07.inc"
}}
