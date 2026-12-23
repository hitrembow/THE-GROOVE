#pragma once
#include "StatePersistenceBridge.h"
#include <utility>

namespace tgstate {

// Message-thread adapter, one per Editor. Processor owns the bridge and
// must outlive the adapter. Never call these methods from processBlock.
// Workers must not retain this adapter or a raw Editor/bridge pointer.
class EditorSessionSync final {
public:
    using Capture = StatePersistenceBridge::Capture;
    using Token = StatePersistenceBridge::Token;
    using Status = StatePersistenceBridge::Status;

    explicit EditorSessionSync(StatePersistenceBridge& bridge) noexcept
        : bridge_(bridge) {}

    EditorSessionSync(const EditorSessionSync&) = delete;
    EditorSessionSync& operator=(const EditorSessionSync&) = delete;
    EditorSessionSync(EditorSessionSync&&) = delete;
    EditorSessionSync& operator=(EditorSessionSync&&) = delete;

    // On Editor creation, hydrate controls and audio from this immutable
    // snapshot without firing edit callbacks. Legacy-only means empty session.
    // Retain its revision alongside the hydrated data, not a later revision.
    Capture captureForHydration() const {
        return closed_ ? Capture{} : bridge_.capture();
    }

    // Before applying hydration, check that a host restore has not superseded
    // it. If stale, discard the local result and capture again.
    bool isCurrent(const Token& token) const {
        return !closed_ && bridge_.isCurrent(token);
    }

    // Capture before launching a worker. Its private input must derive from
    // this same snapshot, or from edits already committed against its token.
    Capture captureForWorker() const {
        return captureForHydration();
    }

    // Commit each completed user edit on the message thread, using the
    // revision from which the candidate was derived. On staleRevision,
    // rehydrate rather than blindly retrying with a fresh token.
    Status commitEdit(State candidate, const Token& expected, Token* published=nullptr) {
        if (closed_) return Status::staleRevision;
        return bridge_.publish(std::move(candidate), expected, published);
    }

    // Deliver worker results via a lifetime-safe message-thread callback.
    // Never call through an Editor pointer after its lifetime ends.
    Status acceptWorkerResult(State candidate, const Token& launchedFrom, Token* published=nullptr) {
        return commitEdit(std::move(candidate), launchedFrom, published);
    }

    // Explicit close protocol, before destroying Editor-owned data:
    // 1. Disable new edits and callbacks.
    // 2. Call beginClose to invalidate outstanding revision tokens.
    // 3. Signal cancellation and join workers outside the bridge mutex.
    // 4. Discard queued callbacks via lifetime-safe callback guards.
    // Committed state stays in the Processor. Do not clear the snapshot.
    // If invalidation throws, the caller must still cancel/join workers.
    // This adapter deliberately does not own threads or perform joins.
    void beginClose() {
        if (closed_) return;
        closed_ = true;
        bridge_.invalidatePendingWork();
    }

    bool isClosed() const noexcept { return closed_; }

private:
    StatePersistenceBridge& bridge_;
    bool closed_ = false; // message-thread only
};

// Host restore replaces the bridge revision. A live Editor must observe
// revision changes on the message thread and rehydrate without publishing
// its stale local state. Recreated Editors always capture from the Processor.
// The adapter assumes a single active Editor per Processor; closing one
// invalidates all pending work for that Processor, not other instances.
// Explicit beginClose and worker cancellation are mandatory integration
// steps; destruction of this adapter alone does not invalidate workers.
// No JUCE dependency, DSP changes, or host notifications are introduced.

} // namespace tgstate
