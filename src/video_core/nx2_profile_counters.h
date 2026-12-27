// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>

#include "common/common_types.h"

namespace VideoCommon::Nx2Profile {

/// Categories of DrawChangeDirect / DrawChangeIndirect, the widest change that applies.
enum class DrawChange : u32 {
    Nothing,       ///< Draw parameters at most
    VertexStreams, ///< Vertex stream addresses and limits
    IndexBuffer,   ///< + index buffer start and limit
    Uniforms,      ///< + constant buffer data or binds
    Textures,      ///< + texture and sampler pools
    State,         ///< + any other register (pipeline, fixed function state)
    OtherWork,     ///< Memory written in between (inline, DMA, semaphores), other commands or engines
    Count,
};

/// Amounts counted on the GPU thread, logged per second with the zones.
enum class Counter : u32 {
    DownloadBytes,  ///< Buffer data copied back from the host GPU at fences
    DownloadCopies, ///< Buffer ranges copied back
    DmaReadBytes,   ///< Guest memory the native MME read with DMA
    DownloadBytesOnDmaPages, ///< Of DownloadBytes: on pages the MME has DMA-read
    MethodWrites,   ///< 3D register writes (Maxwell3D::CallMethod below the macro range)
    SameValueWrites, ///< Of MethodWrites: the register already held the value
    AcquireChecks,  ///< Semaphore acquires evaluated
    AcquireWaits,   ///< Of AcquireChecks: not met yet (the channel waits)
    ParameterBlocks, ///< Small macro/inline parameter blocks starting a GP entry
    ParameterFlushChecks, ///< Of ParameterBlocks: on GPU-written pages (the front drains)
    ParameterFlushes, ///< Of ParameterFlushChecks: dirty in the buffer cache (downloaded)
    ParameterDrainWaits, ///< Of ParameterFlushChecks: the drain had to wait for the back
    CommandListChecks, ///< GP entries on GPU-written pages (FlushGpuWrittenCommands drains)
    CommandListFlushes, ///< Of CommandListChecks: dirty in the buffer cache (downloaded)
    CommandListDrainWaits, ///< Of CommandListChecks: the drain had to wait for the back
    HleIndirectDraws, ///< NVN indexed indirect draws whose record the host GPU reads
    IndirectBarriers, ///< Barriers before indirect draws (buffers written since the last one)
    EmptyDraws,       ///< Draws with no indices, vertices or instances
    HleIndirectMerged, ///< Of HleIndirectDraws: joined the previous call's multi-draw
    DescriptorStages, ///< Graphics stages with image descriptors (EDEN_NX2_DESC_REUSE)
    DescriptorStagesReused, ///< Of DescriptorStages: copied from the stage's last draw
    // Of HleIndirectDraws, why one did not join the previous call (EDEN_NX2_INDIRECT_BATCH):
    IndirectNoPrevious,   ///< No earlier call to join
    IndirectRestarted,    ///< The split ring started over since the previous call
    IndirectInterposed,   ///< Other ring entries came after the previous call
    IndirectPublished,    ///< The previous call's entry was already visible to the back
    IndirectTopology,     ///< Another topology than the previous call
    IndirectGroupFull,    ///< The previous call already holds the most records
    IndirectNotAfter,     ///< The record is not after the previous one
    IndirectStepRange,    ///< Step to a single previous record outside 20-256 bytes or unaligned
    IndirectStepMismatch, ///< Step other than the previous group's stride
    // EDEN_NX2_LIGHT_DRAW (split back): what changed since the previous draw, by draw kind, one of
    // the DrawChange categories (vk_rasterizer.cpp).
    DrawChangeDirect,
    DrawChangeIndirect = DrawChangeDirect + static_cast<u32>(DrawChange::Count),
    LightDraws = DrawChangeIndirect + static_cast<u32>(DrawChange::Count), ///< Draws set up the light way
    LightIndirectDraws,  ///< Of LightDraws: indirect draws
    // Draws set up in full, why (the first reason that applies):
    LightNotArmed,       ///< The previous draw was not one a light draw can follow
    LightStateChanged,   ///< Registers other than vertex/index buffers and draw parameters changed
    LightOtherWork,      ///< Other work in between: commands recorded, caches invalidated, memory written
    LightShape,          ///< Another kind of draw (indexed, indirect, topology)
    LightFellBack,       ///< Buffers deleted, uploaded or the render pass ended on the way
    // Draws set up in full that a light draw may not follow, why (the first reason that applies):
    LightRefusedShape,    ///< Instances, inline indices, quads, 8-bit indices, count buffer, byte count
    LightRefusedWrites,   ///< Its pipeline writes memory: only a light draw with uniforms may follow
    LightRefusedFeedback, ///< Transform feedback on
    LightRefusedTargets,  ///< Render targets or sampled images: feedback loop, newer alias, CPU-modified
    LightRefusedCutShort, ///< The setup ended early (no pipeline, configure failed, reset fix)
    LightRefusedHandles,  ///< Texture handles computed per draw from storage buffer words
    // EDEN_NX2_LIGHT_UNIFORM: draws set up the light way with their uniform buffers and descriptors
    LightUniformDraws,
    LightUniformIndirectDraws, ///< Of LightUniformDraws: indirect draws
    // Draws that could only go the uniform way but were set up in full, why:
    LightUniformMemory,      ///< Cached writes other than constant buffer data, or too many ranges
    LightUniformCaches,      ///< A write reached an image or a shader
    LightUniformBinds,       ///< A descriptor word changed in a slot bound elsewhere
    LightUniformHandles,     ///< A texture handle written with another value
    LightUniformStorage,     ///< A storage buffer descriptor (address, size) written with another value
    LightUniformTic,         ///< A texture header pool entry the draw uses was written
    LightUniformTsc,         ///< A sampler pool entry the draw uses was written
    LightUniformFellBack,    ///< Image descriptors not kept, buffers uploaded or the render pass ended
    // Draws that passed the descriptor checks with words written or rebound, same value:
    LightUniformSameHandles,
    LightUniformSameStorage,
    LightUniformVerified,    ///< EDEN_NX2_LIGHT_UNIFORM=2: decided light, set up in full and compared
    LightUniformMismatches,  ///< Of LightUniformVerified: the full setup differed (logged)
    LightUniformSlicesSame,  ///< Uniform buffers the full setup streamed elsewhere, same bytes
    SameWritesSkipped, ///< Constant buffer writes of held bytes not made (EDEN_NX2_SAME_SKIP)
    SameWritesMade,    ///< Counted ones made all the same: across pages, or too many held
    SameWritesInvalidatedLater, ///< Skipped, then invalidated at FlushCaching (work in between)
    SameWritesUntracked, ///< Held bytes not counted: a page written around the caches
    UniformStageReuses,  ///< Uniform binds EDEN_NX2_UBO_STAGE alone reused
    ResetUploads,      ///< Indirect draw reset uploads batched (EDEN_NX2_RESET_BATCH)
    ResetCopyCommands, ///< The copy commands they were recorded in
    // Draws set up in full that only fixed function state kept off the uniform way, for the
    // EDEN_NX2_LIGHT_PIPELINE design (counted only, RasterizerVulkan::NoteLightPipeline); the
    // first of these that applies:
    LightPipelineCandidates,
    LightPipelinePrograms,    ///< The pipeline found has other programs than the previous one
    LightPipelineTargets,     ///< Render targets marked dirty (their registers written)
    LightPipelineDescriptors, ///< A descriptor word the previous pipeline reads changed
    LightPipelineSame,        ///< The previous pipeline: only dynamic state changed
    LightPipelineSamePlain,   ///< Of LightPipelineSame: no uniform data or binds changed either
    LightPipelineSwitch,      ///< Another pipeline with the same programs
    // EDEN_NX2_LIGHT_STORAGE: draws whose storage buffer descriptors (address and size words) the
    // uniform way found written with other values (whether that way took them or not), and of them:
    LightStorageChanged,
    LightStorageBuffers,     ///< Descriptors that changed, summed (per draw: / LightStorageChanged)
    LightStorageAddress,     ///< An address changed (the others changed size words only)
    LightStorageWritten,     ///< One the pipeline writes through changed
    LightStorageWithHandles, ///< A texture handle changed too (set up in full, as "handles")
    LightStorageDraws,       ///< Of LightUniformDraws: bound their storage buffers again
    LightStorageFellBack,    ///< Bound them again, then fell back (uploads, render pass ended)
    // Vertex streams per draw (BindHostVertexBuffers, once a draw), summed:
    VertexDraws,          ///< Draws whose vertex buffers were bound
    VertexEnabled,        ///< Enabled streams
    VertexBuffers,        ///< Different buffers they bind
    VertexDirtyEnabled,   ///< Enabled streams flagged dirty (bound anew)
    VertexSyncSkipped,    ///< Clean streams of plain light draws not synchronized (LIGHT_SYNC_SKIP)
    VertexSyncWouldSkip,  ///< The same at EDEN_NX2_LIGHT_SYNC_SKIP=2 (synchronized and checked)
    VertexSyncGuarded,    ///< Clean ones synchronized as their range may have changed since
    // UpdateVertexBuffers with Dirty::VertexBuffers set, and the streams it resolved again:
    VertexUpdates,
    VertexResolved,
    VertexResolvedDisabled, ///< Of VertexResolved: bound nothing (disabled, empty or unmapped)
    // EDEN_NX2_SYNC_MEMO: synchronizations of a range the memo was asked about, and of them:
    SyncMemoHits,
    SyncMemoMissEmpty,    ///< The slot held no range
    SyncMemoMissOther,    ///< The slot held another range, apart from this one (a collision)
    SyncMemoMissPartial,  ///< The slot held one overlapping or touching it, not covering it
    SyncMemoMissStamped,  ///< The slot covered it, but a 4 MiB region of it was stamped since
    SyncMemoMissUploaded, ///< Of the misses: the walk uploaded something
    SyncMemoMissBytes,    ///< Bytes the misses walked
    SyncMemoUploadBytes,  ///< Bytes they uploaded
    VertexMemoMisses,     ///< Streams resolved through the page table and FindBuffer
    VertexWalks,          ///< Of them: sized with MaxContinuousRange
    VertexMapEpochs,      ///< GPU page table changes UpdateVertexBuffer saw
    // Back stages (EDEN_NX2_BACK_STAGES, nx2_stages.h), where they happen:
    LocalScopes,     ///< A entered the unified cache owner locally, without parking a stage
    JoinsA,          ///< Joins from A (JoinFromA); of them by reason, in JoinReason's order:
    JoinsAEngine,
    JoinsAChannel,
    JoinsAValue,
    JoinsAFlush,
    JoinsACondition,
    JoinsAUpload,
    JoinsATagged,
    JoinsAOther,
    JoinCandidates,        ///< Ring 1 entries with an executable method of an engine but Maxwell3D
    JoinCandidatesCompute, ///< Of JoinCandidates: KeplerCompute's
    RetiredUploads,        ///< Inline writes routed to B after C caught up
    JoinsB,                ///< Joins from B (cut c)
    Parks,                 ///< B parked for C (ParkB, cut c)
    RingBytesB,            ///< Bytes written to ring 2 (A to B)
    RingBytesC,            ///< Bytes written to ring 3 (B to C)
    DeltaWords,            ///< Register delta words sent
    SideStates,            ///< Side states sent
    PassThrough,           ///< =3: ring 1 words run from A's ranges
    StageComputeWords,     ///< EDEN_NX2_STAGE_COMPUTE: compute ring 1 words run on BC
    LightRepairsState,     ///< Light draws C repaired: command state (cut c)
    LightRepairsTexture,   ///< ... textures set up again
    GeometryReplays,       ///< The geometry mirror recorded in full again (cut c)
    // EDEN_NX2_STAGE_CHECK and =2:
    HazardPages,      ///< The page summary said no GPU-written data, the caches said some (D6)
    HazardUntracked,  ///< A write around the caches B did not see yet (S12)
    HazardEpoch,      ///< Work C did that B's light epoch did not count yet (S12)
    StageViolations,  ///< CheckStage reports
    StageUnproxied,   ///< A reached the real rasterizer outside a join (S3)
    VerifyChecks,     ///< =2: replica comparisons
    VerifyMismatches, ///< Of VerifyChecks: differed
    // Diagnostics choosing the cut c classes (T4; counted unstaged too, where draws are set up):
    TextureBufferDraws,    ///< Draws whose pipeline has texture buffers
    ImageBufferDraws,      ///< ... image buffers
    TransformFeedbackDraws,
    ResetFixLists,         ///< Indirect draw reset fix lists set up (RESETFIX)
    ResetFixFlushes,       ///< Of ResetFixLists: with a FlushRegion
    InlineWrites,          ///< Inline-to-memory writes (AccelerateInlineToMemory)
    InlineOnImages,        ///< Of InlineWrites: on a page an image holds
    InlineOnPools,         ///< ... on a texture header or sampler pool page
    DmaWrites,             ///< MaxwellDMA copies and fills writing guest memory
    DmaOnImages,
    DmaOnPools,
    CbDataOnImages,        ///< Constant buffer data writes on a page an image holds
    CbDataOnPools,         ///< ... on a texture header or sampler pool page
    HoldsGpuWrittenQuery,  ///< HoldsGpuWrittenData true for: the query cache
    HoldsGpuWrittenBuffer, ///< ... the buffer cache
    HoldsGpuWrittenTexture, ///< ... the texture cache
    LightRecordedSubmit,   ///< Light candidates after recorded commands, made by: a submit
    LightRecordedTickWork, ///< ... TickWork (presents, CPU requests)
    LightRecordedEvent,    ///< ... another event (clear, query, fence, ...)
    TickWorkRequests,      ///< Requests TickWork ran
    TickWorkFlushes,       ///< Of them: CPU flush requests
    TickWorkComposites,    ///< ... presents
    ComputeDispatches,
    Clears,
    FencesSignaled,
    MemoryDirtyQueries,    ///< MemoryManager::IsMemoryDirty calls
    MemoryDirtyThunks,     ///< Of them: DmaPusher's deferred ones
    MemoryDirtyThunksSkipped, ///< DmaPusher's skipped ones: a macro the front runs
                              ///< (EDEN_NX2_DIRTY_THUNK_SKIP)
    ConditionalRenderings, ///< AccelerateConditionalRendering calls (S1)
    // Cut c, what B's and C's draw paths took the short way for (stage costs):
    RepairsNotFollowable, ///< Of LightRepairsState: C's anchor could not be followed (C's part)
    RepairsPipeline,      ///< ... C's anchor had another pipeline (or none)
    RepairsRecords,       ///< ... commands recorded since C's anchor (a submit, other work)
    PresetsKept,          ///< PreSetTargets of a light draw: the targets' ranges reused
    StreamMarks,          ///< Vertex streams MarkVertexStreamsUsed saw
    StreamMarksStamped,   ///< Of them: tracked before, only stamped (the range and its buffer's
                          ///< usage generation unchanged)
    HleDirectCalls,       ///< Macro calls run by their C++ version (EDEN_NX2_HLE_DIRECT=1)
    HleDirectDeclined,    ///< Calls of those macros it left to the JIT (not a case it covers)
    FastMethods,          ///< Executable 3D writes dispatched directly
    ComputeLayouts,       ///< Launches using precomputed storage masks
    DirectCbWords,        ///< CB data words within runs using the direct register store
    SingleStorageHits,
    ComputeReadHits,
    ComputeIdHits,
    LightVertexDraws,
    GraphicsIdHits,
    UniformAddressHits,
    TextureWriteSkips,
    InactiveTargetsSkipped,
    ReadPageBackupHits,
    CleanBufferLockSkips,
    FastCbWrites,          ///< CB writes through the bound CB cache (TryFastCbWrite)
    FastCbDeclined,        ///< Eligible CB writes it left to the general path
    FastCbLookups,         ///< ... whose buffer the cache did not hold
    CbBindSkips,           ///< CB binds skipped by their token
    CbBufferLocks,         ///< CB-only invalidations that took the buffer cache lock
    CbBufferLockSkips,     ///< CB-only invalidations that did not need it
    WrittenMemoHits,
    WrittenMemoMisses,     ///< Written buffers marked in full, memoizable or not
    WrittenPageHits,       ///< ... only its bytes were added (EDEN_NX2_WRITTEN_PAGES)
    UniformKept,           ///< Streamed uniform binds kept without reading guest memory
    UniformReused,         ///< ... whose bytes matched an earlier slice
    UniformStreamed,       ///< ... copied into a new slice
    Count,
};

using CounterValues = std::array<u64, static_cast<std::size_t>(Counter::Count)>;

} // namespace VideoCommon::Nx2Profile
