#include "StatePersistenceBridge.h"
#include <cstring>
#include <new>
#include <stdexcept>

namespace tgstate {
namespace {
State initialState() {
    State state;
    state.legacyOnly = true;
    return state;
}
}

StatePersistenceBridge::StatePersistenceBridge()
    : snapshot_(std::make_shared<const State>(initialState())),
      revision_(std::make_shared<const Revision>()) {}

StatePersistenceBridge::~StatePersistenceBridge() = default;

StatePersistenceBridge::Capture StatePersistenceBridge::capture() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {snapshot_, revision_};
}

StatePersistenceBridge::Status
StatePersistenceBridge::validateCandidate(const State& candidate, std::uint64_t& tabDecoded,
                                          const State* previous, std::uint64_t previousTabDecoded) {
    tabDecoded=0;
    if (candidate.preferences.view > 2 || candidate.preferences.move > 2)
        return Status::invalidState;

    if (candidate.legacyOnly) {
        return candidate.wave.empty() && candidate.markers.empty() &&
               candidate.stems.empty() && candidate.sessionJson.empty() && candidate.tabs.empty()
            ? Status::ok : Status::invalidState;
    }

    if (candidate.wave.size() > MaxWave ||
        candidate.sessionJson.size() > MaxSession ||
        candidate.markers.size() > MaxMarkers ||
        candidate.stems.size() > MaxStems)
        return Status::resourceLimit;

    const bool hasWave = !candidate.wave.empty();
    WaveInfo info;
    std::uint64_t decoded = 0;
    if (hasWave) {
        if (!waveInfo(candidate.wave.data(), candidate.wave.size(), info) ||
            !audioSize(info.channels, info.frames, decoded))
            return Status::invalidState;
    } else if (!candidate.markers.empty() || !candidate.stems.empty()) {
        return Status::invalidState;
    }

    SessionJsonFields fields;
    if (!validateSessionJson(candidate.sessionJson, hasWave,
                             info.rate, info.frames, fields))
        return Status::invalidSession;

    std::uint64_t encoded = 33 + 20 + 4 + candidate.sessionJson.size();
    if (hasWave)
        encoded += 20 + 8 + candidate.wave.size() +
                   20 + 4 + 32ull * candidate.markers.size() + 20 + 4;

    std::set<std::uint64_t> ids;
    for (const auto& marker : candidate.markers) {
        if (marker.frame >= info.frames || !ids.insert(marker.id).second ||
            !std::isfinite(marker.velocity) || !std::isfinite(marker.confidence))
            return Status::invalidState;
    }
    ids.clear();
    std::size_t stemIndex = 0;
    for (const auto& stem : candidate.stems) {
        std::uint64_t bytes = 0;
        if (!ids.insert(stem.id).second || stem.frames != info.frames ||
            !audioSize(stem.channels, stem.frames, bytes) ||
            bytes / 4 != stem.planar.size())
            return Status::invalidState;
        if (bytes > MaxState - decoded)
            return Status::resourceLimit;
        decoded += bytes;
        encoded += 36 + bytes;
        if (encoded > MaxState)
            return Status::resourceLimit;
        // The previous immutable snapshot has already passed this validation.
        const bool sameSamples = previous && stemIndex < previous->stems.size() &&
            stem.planar.size() == previous->stems[stemIndex].planar.size() &&
            (stem.planar.empty() ||
             std::memcmp(stem.planar.data(), previous->stems[stemIndex].planar.data(),
                         stem.planar.size() * sizeof(float)) == 0);
        if (!sameSamples)
            for (float sample : stem.planar)
                if (!std::isfinite(sample)) return Status::invalidState;
        ++stemIndex;
    }
    if (encoded > MaxState) return Status::resourceLimit;

    if (!candidate.tabs.empty()) {
        // Reuse validation only for identical payloads and referenced WAVs.
        bool unchanged=previous && previous->tabs.size()==candidate.tabs.size();
        for (std::size_t i=0; i<candidate.tabs.size(); ++i) {
            const auto& tab=candidate.tabs[i];
            if (tab.index == std::min(fields.activeTab.value_or(0),2u))
                return Status::invalidSession;
            if (encoded > MaxState - (i==0?40:16) ||
                tab.data.size() > MaxState - encoded - (i==0?40:16))
                return Status::resourceLimit;
            encoded += (i==0?40:16) + tab.data.size();
            if (unchanged) {
                const auto& old=previous->tabs[i];
                unchanged=tab.index==old.index && tab.waveRef==old.waveRef &&
                          tab.data==old.data &&
                          (tab.waveRef!=1 || candidate.wave==previous->wave);
            }
        }
        if (unchanged) {
            if (previousTabDecoded > MaxState-decoded) return Status::resourceLimit;
            tabDecoded=previousTabDecoded;
            return Status::ok;
        }
        std::array<State,2> saved;
        std::array<bool,2> present{};
        if (!decodeSavedTabs(candidate, saved, present)) return Status::invalidState;
        for (const auto& tab : candidate.tabs) {
            const auto& child = saved[tab.index];
            std::uint64_t nested=0;
            const auto status = validateCandidate(child,nested);
            if (status != Status::ok) return status;
            WaveInfo childInfo;
            std::uint64_t childBytes = 0;
            if (!waveInfo(child.wave.data(), child.wave.size(), childInfo) ||
                !audioSize(childInfo.channels, childInfo.frames, childBytes))
                return Status::invalidState;
            if (childBytes > MaxState - decoded) return Status::resourceLimit;
            decoded += childBytes;
            tabDecoded += childBytes;
            for (const auto& stem : child.stems) {
                if (!audioSize(stem.channels, stem.frames, childBytes) ||
                    childBytes > MaxState - decoded) return Status::resourceLimit;
                decoded += childBytes;
                tabDecoded += childBytes;
            }
            SessionJsonFields childFields;
            if (!validateSessionJson(child.sessionJson, childFields) ||
                !validateHitMarkerOrigins(childFields, child.markers))
                return Status::invalidSession;
        }
    }

    // The existing validators cover wire structure and minimum JSON fields.
    // Plugin-specific control ranges, instrument mappings, JSON stable-ID
    // references, complete WAV sample decoding and aggregate peak memory
    // across retained snapshots remain integration requirements.
    return Status::ok;
}

StatePersistenceBridge::Status
StatePersistenceBridge::save(Bytes& destination) const {
    try {
        const auto current = capture();
        if (!current.state) return Status::invalidState;
        Bytes encoded;
        if (!serialize(*current.state, encoded)) return Status::invalidState;
        destination.swap(encoded);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::allocationFailure;
    } catch (const std::length_error&) {
        return Status::resourceLimit;
    }
}

StatePersistenceBridge::Status
StatePersistenceBridge::restore(const void* data, std::size_t size) {
    if (size > MaxState) return Status::resourceLimit;
    try {
        State candidate;
        if (!deserialize(data, size, candidate)) return Status::invalidState;
        std::uint64_t tabDecoded=0;
        const auto status = validateCandidate(candidate,tabDecoded);
        if (status != Status::ok) return status;

        Snapshot next = std::make_shared<const State>(std::move(candidate));
        Token nextRevision = std::make_shared<const Revision>();
        // Swaps keep the retired snapshot alive until after unlocking.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            snapshot_.swap(next);
            revision_.swap(nextRevision);
            tabDecoded_=tabDecoded;
        }
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::allocationFailure;
    } catch (const std::length_error&) {
        return Status::resourceLimit;
    }
}

StatePersistenceBridge::Status
StatePersistenceBridge::publish(State candidate, const Token& expectedRevision, Token* publishedRevision) {
    try {
        Snapshot previous;
        std::uint64_t previousTabDecoded=0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!expectedRevision || revision_ != expectedRevision) return Status::staleRevision;
            previous=snapshot_;
            previousTabDecoded=tabDecoded_;
        }
        std::uint64_t tabDecoded=0;
        const auto status = validateCandidate(candidate,tabDecoded,previous.get(),previousTabDecoded);
        if (status != Status::ok) return status;
        Snapshot next = std::make_shared<const State>(std::move(candidate));
        Token nextRevision = std::make_shared<const Revision>();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!expectedRevision || revision_ != expectedRevision)
                return Status::staleRevision;
            snapshot_.swap(next);
            revision_.swap(nextRevision);
            tabDecoded_=tabDecoded;
            if (publishedRevision) *publishedRevision = revision_;
        }
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::allocationFailure;
    } catch (const std::length_error&) {
        return Status::resourceLimit;
    }
}

void StatePersistenceBridge::invalidatePendingWork() {
    // Allocate before locking. On allocation failure this void interface
    // propagates bad_alloc; the previous revision remains intact.
    Token next = std::make_shared<const Revision>();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        revision_.swap(next);
    }
}

bool StatePersistenceBridge::isCurrent(const Token& token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return token && token == revision_;
}

} // namespace tgstate
