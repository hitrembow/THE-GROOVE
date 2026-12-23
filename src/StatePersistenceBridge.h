#pragma once
#include <utility>
#include "StateSerializer.h"
#include "StateJsonValidator.h"
#include <memory>
#include <mutex>
#include <cstdint>
#include <cstddef>

namespace tgstate {

inline bool decodeSavedTabs(const State& state,std::array<State,2>& decoded,
                            std::array<bool,2>& present) {
    std::array<State,2> result;
    std::array<bool,2> found{};
    const Bytes* previousWave=nullptr;
    for(const auto& tab:state.tabs) {
        if(tab.index>1||found[tab.index]||tab.waveRef>2) return false;
        const Bytes* reference=tab.waveRef==1?&state.wave:tab.waveRef==2?previousWave:nullptr;
        if(tab.waveRef&&(!reference||reference->empty())) return false;
        auto& next=result[tab.index];
        if(!deserialize(tab.data.data(),tab.data.size(),next,reference)||
           next.legacyOnly||next.wave.empty()||!next.tabs.empty()) return false;
        found[tab.index]=true;
        previousWave=&next.wave;
    }
    decoded=std::move(result);present=found;
    return true;
}

// Integration contract, declarations only. Implementations belong in a
// subsequent change after auditing Plugin.cpp and its worker lifetimes.
// One bridge per Processor. Never share a bridge between plugin instances.
// None of these methods may be called from processBlock or a realtime thread.
class StatePersistenceBridge final {
public:
    using Snapshot = std::shared_ptr<const State>;
    enum class Status {
        ok, invalidState, invalidSession, resourceLimit,
        unsupportedFormat, staleRevision, allocationFailure
    };

    // Opaque revision identity; pointer identity prevents ABA even if
    // an integer counter would wrap. Tokens are local to a bridge.
    struct Revision final {};
    using Token = std::shared_ptr<const Revision>;
    struct Capture {
        Snapshot state;
        Token revision;
    };

    StatePersistenceBridge();
    ~StatePersistenceBridge();
    StatePersistenceBridge(const StatePersistenceBridge&) = delete;
    StatePersistenceBridge& operator=(const StatePersistenceBridge&) = delete;
    StatePersistenceBridge(StatePersistenceBridge&&) = delete;
    StatePersistenceBridge& operator=(StatePersistenceBridge&&) = delete;

    // Acquire a coherent snapshot and revision under one short lock.
    // The returned immutable snapshot can outlive an Editor or the bridge.
    Capture capture() const;

    // Encode the captured state using tgstate::serialize outside the lock.
    // On failure leave destination unchanged. Legacy-only snapshots may
    // produce the original 13-byte record.
    Status save(Bytes& destination) const;

    // Decode using tgstate::deserialize; validate session JSON, WAV metadata,
    // semantic controls, stable-ID references and resource budgets before
    // publishing. Legacy records restore preferences with an empty session.
    // Failure leaves both current state and revision unchanged.
    // Successful restore replaces the revision, invalidating pending edits
    // and worker results. No Editor is required.
    Status restore(const void* data, std::size_t size);

    // Transfer a private candidate by value; never publish an externally
    // mutable buffer. Validate before taking the publication lock.
    // Publish only if expectedRevision is still current, then replace it.
    // Used by both user edits and completed background jobs.
    Status publish(State candidate, const Token& expectedRevision, Token* publishedRevision=nullptr);

    // Replace the current revision without changing the snapshot, to reject
    // pending jobs when the owner cancels work or changes job selection.
    // Caller owns worker cancellation and joining; never join under lock.
    void invalidatePendingWork();

    // A worker captures a token when it starts. This query is advisory only;
    // publish must repeat the comparison atomically with publication.
    bool isCurrent(const Token& token) const;

private:
    // Full validation must use validateSessionJson and waveInfo, and also
    // enforce the final Plugin.cpp field mappings, decoded audio validity,
    // stable-ID references and peak temporary allocation budget. The two
    // existing codecs alone do not yet provide all these guarantees.
    static Status validateCandidate(const State& candidate, std::uint64_t& tabDecoded,
                                    const State* previous=nullptr, std::uint64_t previousTabDecoded=0);

    mutable std::mutex mutex_;
    Snapshot snapshot_;
    Token revision_;
    std::uint64_t tabDecoded_=0;
};

// Processor owns the bridge for its entire lifetime. Editor hydrates from
// capture(), publishes committed edits, and refreshes on revision changes
// on the message thread. Closing an Editor must not clear the snapshot.
// Workers operate on private data and capture a revision at launch; the
// Processor/Editor integration must arrange cancellation, joining and safe
// lifetime of callbacks before destruction. A token is not a lifetime guard
// for the bridge itself. Do not retain raw bridge pointers in detached jobs.
// Release replaced snapshots outside the publication lock to avoid expensive
// audio-buffer destruction while another thread is acquiring a snapshot.
// This interface does not implement host notifications or DSP changes.

} // namespace tgstate
