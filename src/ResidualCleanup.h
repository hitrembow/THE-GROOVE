#pragma once

#include "EventRegions.h"
#include <algorithm>
#include <cstdint>

namespace groove {
inline bool residualEventMatchesTarget(const Hit& residual,const Hit& target,int length){
    const auto residualRegion=eventRegion(residual);
    const auto targetRegion=eventRegion(target);
    if(!residualRegion.valid(length)||!targetRegion.valid(length))return false;
    const int overlap=std::min(residualRegion.end,targetRegion.end)-
                      std::max(residualRegion.begin,targetRegion.begin);
    return overlap>0&&std::int64_t(overlap)*2>=residualRegion.end-residualRegion.begin;
}
}
