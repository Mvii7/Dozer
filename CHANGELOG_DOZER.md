# Dozer changelog

Changes since **PokeDinner-Eglantine 2.0.0** (commit `70ecb39ef0`). The full history is in git
(`git log 70ecb39ef0..`); this file groups it by topic. Most changes are behind `EDEN_NX2_*`
switches (`nx2_switches_DOZER.txt`; in the source `dist/nx2_switches.txt`): the opt-in ones are
off unless a launcher or the menu program's Tuning tab sets them, the per-draw shortcuts are on
and `=0` brings back the 2.0.0 code path.

## Dozer 0.4.4 (`v0.4.4`)

- **Kirby Air Riders: global memory routing, shader, lighting, video and particle fixes** (`#358`):
  routes SPIR-V global memory helpers through a single `OpSwitch` (with an indexed `NonUniform`
  storage buffer descriptor array for NVIDIA compute programs) to avoid driver compile stalls and GPU
  hangs, skips unfinished readback downloads while popping async flushes on the fence thread,
  completes `nx2:vdec` fences for images released after `Stop`, and ends movies with an empty
  end-of-stream frame. Strips bank-17 integer dither bias from native fragment shader float outputs in
  `BlitConstantsPass`, lowers Ampere bindless opcodes `0xf69`, `0x367`, and `0x36a`, adds
  `MergeLeftoverPass` (NVIDIA proprietary driver) and an unbuilt-shader wait for the particle
  emitter reset compute shader, marks texture cache images written by `AccelerateDMA::BufferCopy`,
  follows texture handle indices spilled through shared memory (`LoadSharedU32` -> `SpilledWord`)
  with barrier aliasing guards, raises `ComputedHandles::table` to 512 entries, and ignores
  non-GPU-modified `Remapped` images in `JoinImages`. Defaults `EDEN_NX2_GC_DOWNLOAD_OVERLAPS=1` and
  `EDEN_NX2_RELEASE_PACE=1` for Kirby Air Riders, adds `EDEN_NX2_PIPELINE_NO_OPT` support for
  compute pipelines, and logs stalled pipeline hashes when `VulkanWorker` waits over 5 s.

- **Donkey Kong Bananza: level-switch slowdown fix** (`#386`): avoids draining equal semaphore
  acquires that are already met with no queued release (unless a compute launch is still pending
  with `EDEN_NX2_FRONT_QMD=0`), registers timestamp words of 16-byte releases as unknown while
  queued, and checks recent GPU-written pages in `DmaPusher::IsGpuWrittenRange` so
  `EDEN_NX2_WRITTEN_AGE` is honored.

- **Empty NVN indirect draw skipping (on by default)** (`#320`): enables
  `EDEN_NX2_SKIP_EMPTY_INDIRECT` by default to drop empty NVN indirect draws before setup on stage B
  (~19% fewer draws and ~0.8 ms/frame faster in Mario Kart World heavy races). Learns GPU-written
  indirect record pages and copies them back in one submission, falling back when a pending
  invalidation, query write, or GPU-address alias overlaps a record.

- **Split ZPass query sync and fence-ticket pruning** (`#382`, `#385`, `#387`, `#388`): enables
  `EDEN_NX2_SPLIT_ZPASS_SYNC` by default (`=0` disables) to pre-resolve `ZPassPixelCount64` pages on
  stage B instead of forcing `stage_counters` joins on stage C, clears `stage_query_since_wfi` on
  fence sync, and adds opt-in `EDEN_NX2_STAGE_COUNTER_DIAG=1`. Bounds `stage_query_later` growth by
  skipping `Drop(0)` scans, deduplicating ranges on `JoinB`, and forcing a prune join at 512 entries.
  Routes split ZPass queries into `stage_zpass_later` keyed by `zpass_ticket`, advancing
  `zpass_landed` via `FenceManager::SyncOperation` so every fence caller retires them without
  blocking on `JoinB`.

- **Texture cache: `BadOverlap` eviction and GPU zero clears** (`#381`, `#389`): evicts stale
  `BadOverlap` images without GPU readback/Finish (`EDEN_NX2_TC_EVICT_BAD_OVERLAP=4` by default, `=0`
  disables; skipped when collector write-back is enabled), tracked in an O(1) intrusive
  `bad_overlap_ids` list so `RunGarbageCollector` sweeps them directly without walking the full LRU
  (32/frame below `expected_memory`, 256/frame above). Enables `EDEN_NX2_ZERO_GPU_CLEAR` by default
  (`=0` disables) to clear all-zero uncompressed color/depth images on the GPU instead of uploading a
  zeroed staging buffer, and adds opt-in `EDEN_NX2_TC_DIAG=1`.

- **Shader recompiler and `video_core` overhead reductions** (`#384`, `#390`): speeds up
  `GlobalMemoryToStorageBufferPassTables` (`EDEN_NX2_TABLE_TRACKING`) by pruning failed
  `TrackIndirect` base-pointer searches, replacing per-miss BFS dominance checks with a lazy
  Cooper-Harvey-Kennedy immediate-dominator table, and switching hot containers to
  `Common::unordered_map` / `Common::unordered_set`. Caches `EDEN_NX2_COND_DIAG` /
  `EDEN_NX2_MACRO_DUMP` in `Maxwell3D::FrontState` and `EDEN_NX2_TOUCH_SKIP` in `BufferCache`, gates
  `FindUniformSlice` reuse diagnostics behind `Nx2Profile::Enabled()`, and inlines the
  already-touched `BufferCache::TouchBuffer` fast path.

- **Yoshi and the Mysterious Book: bloom explosion fix** (`#393`): replaces
  `EDEN_NX2_ASYNC_SKIP=0` and `EDEN_NX2_ASYNC_TRANSLATION=0` with `EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1`
  in the per-game defaults (matching The Duskbloods and Fast Fusion).

## Dozer 0.4.3 (`v0.4.3`)

- **Fast Fusion: boot abort, rendering, HDR and upscaler fixes** (`#357`, `#376`): `nx2:vi2` commands
  106 (`GetBufferMaxResolution`) and 103 (`QueryDisplayRefreshRate`) fix the startup abort. Sky depth
  (`G8R24` as `D24_UNORM_S8_UINT` and deferred `Color2DRect` normalization), Pure mode color-only clear
  clipping and `SULD.P`/`SUST.P` bounds are fixed. Race DLSS passes can use NVIDIA DLSS or FSR 3.1 with
  validated TIC component types and isolated output interception, `EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1`
  avoids skipped LUT/lighting draws, and `EDEN_NX2_FORCE_SDR_STATUS` keeps HDR output from looking dark.

- **Mario Tennis Fever: boot crash, startup hang, shadows and resolution fixes** (`#354`): fixes
  `GetBuiltInFontData` layout and plain built-in font shared memory, `CircularBufferSinkInfo::CleanUp`,
  and startup worker thread cleanup. Defaults GPU accuracy/fence behavior to Low/Balanced with
  `EDEN_NX2_COUNTER_READS=1` and `EDEN_NX2_COUNTER_CARRY=1`, adds `ViewportRelativeNV` for register
  `0x11F0` shadow cascades, and implements `nx2:vi2` command 106 so it presents full 2560x1440 instead
  of a 1280x720 crop.

- **Star Fox: boot crash, shader lowering, frame pacing and HLE fixes** (`#356`): reports 4 KiB native
  image alignment in `Nx2CalculateImageLayout`, lowers dual-output `PLOP3.LUT` and `SHF.R.S32.HI`,
  rejects unencodable subword `ULDC` offsets, reports calibrated nanosecond GPU timestamps for Star Fox,
  and adds `chat:u` events/stubs/`GetRoomInfo`, Switch 2 HID vibration commands 213/220, loopback TCP in
  airplane mode and small `GetSockName`/`GetPeerName` buffer handling.

- **dynarmic: x64/IR optimizations and native LSE atomics** (`#366`, `#367`, `#368`, `#370`, `#371`,
  `#372`, `#377`): ports x64 and IR optimizations from Lichii and Eglantine (decoder masks, signed
  32-bit immediates, 32-bit AND, `SETcc` flag reuse, 128-bit fastmem offset folding, `VectorZeroUpper`
  forwarding, `FPRecipEstimate`/`FPRSqrtEstimate` fast paths, inline AVX NaN/min/max/FZ compares, XMM
  vector inserts, FP compare flag reuse/fusion, scalar lane-clear elision and `umonitor`/`umwait`
  re-checks). Removes the redundant spinlock `mfence`, adds TTAS spinning, flattens `IR::Value`
  `Identity` walks, emits native x64 instructions/loops for A64 `LDADD`, `SWP`, `CAS`, `LDCLR`,
  `LDEOR`, `LDSET` and 64-bit `CASP` with `A64GetSetElimination` barriers and bounded fallback retries,
  adds far-region fallback for shared A64 blocks, demand-commits the Windows x64 code cache in 4 MiB
  steps, and narrows A32 conditional block termination checks.

- **Faster game data and VFS reads** (`#361`, `#362`): disables the default 40 MB/s `IStorage` read
  throttle for Switch 2 games (Switch 1 keeps 40 MB/s; `EDEN_NX2_FS_READ_MBPS` overrides) and allows
  concurrent positional reads on read-only host VFS files (`IOFile::ReadAt`) without holding the global
  `list_lock`.

- **HDR presentation, DXGI polling, fullscreen shader indicator and updater** (`#363`, `#365`, `#373`,
  `#378`, `#379`): presents single opaque HDR10 layers in one pass (`HdrConvertPass`) with single-texel
  unscaled conversions, creates a new DXGI factory per HDR state poll to avoid post-stop crashes, adds
  an optional in-frame Vulkan fullscreen shader compilation indicator (disabled by default; enable in
  Emulation > Configure > General > General), and makes "Don't Ask Again" on update prompts skip only
  the dismissed release version.

## Dozer 0.4.2 (`v0.4.2`)

- **Mario Kart World**: the dynamic frame rate now keeps the game at full speed down to 15 fps instead of 30
  (`EDEN_NX2_MKW_DYN_MIN_FPS`: `20` stops at 20, `30` is as before).

- **The Legend of Zelda: Ocarina of Time keeps its speed below 60 fps** instead of running in slow motion: a
  **Dynamic frame rate** box in its Properties > Tuning, on until unticked (`OOT_DYN=1` / `EDEN_NX2_OOT_DYN=1`;
  Dark's routine, from Lichii).

- **Hyrule Warriors: Age of Imprisonment**: the compute shader behind its black gameplay screen is lowered
  (half-precision texture gathers), and so are other shader forms known from the game: uniform registers
  above UR27, shared memory stores with a uniform base, moves to one quad lane and half comparisons with a
  constant. Shaders that gather and sample through two descriptor buffers read the right textures. Saved
  shaders of every game are rebuilt once.

- **The Duskbloods network test: FSR 3.1 and NVIDIA DLSS in place of its DLSS** (`#342`): its DLSS pass is
  now drawn by NVIDIA DLSS when the Graphics Advanced tab enables it, then by FSR 3.1, then by the temporal
  stand-in (`EDEN_NX2_DLSS_REPLACEMENT=temporal`, the game's default). `=fsr` skips DLSS; `=standin` keeps
  the stand-in alone.

- **The Duskbloods network test flashes black less** (`#349`): its semaphore releases are held until the
  work they follow has run, without parking the recording thread for each one (`EDEN_NX2_REPORT_WAIT=3`, its
  default; `=1` waits for every release, which costs frame rate). Orbitals moves from `=1` to `=3` as well.

- **Ocarina of Time boots again** (`#345`): its C++ runtime waits on 64-bit values, which were answered with
  an error that stopped the game during boot. Its AV1 movies play, and more of its shader forms are lowered,
  so draws that were skipped are drawn.

## Dozer 0.4.1 (`v0.4.1`)

- **Donkey Kong Bananza: fix for stretched black geometry and some stutter in 0.4.0** (`#339`): GPU memory
  a game destroys keeps its device addresses again, as before 0.4.0. `EDEN_NX2_RANGE_RUNS` is now on for
  The Duskbloods Network Test only, which needs it for its frame rate.

- **Less CPU use on Windows**: the emulated timers' thread sleeps between events instead of occupying one
  logical processor all the time (`EDEN_NX2_TIMER_SLEEP=0`: as before; the wait margin is ported from Lichii; `#335`).

## Dozer 0.4.0 (`v0.4.0`)

The shader cache format changed: saved shaders are built again on the first start.

- **Orbitals is playable** on Vulkan with GPU Mode Fast (`#217`): see-through scenes, a freeze on load and
  split-screen flicker came from the game reading a GPU counter before it was written
  (`EDEN_NX2_REPORT_WAIT`, on for Orbitals only). The change also adds shader instructions and fixes 3D
  texture copies, vertex and index buffer binds and occlusion queries for every game.

- **The Duskbloods Network Test gets in game** (`#219`): it froze the PC while loading, then showed only
  the UI. Its shaders are now translated, its buffers sized correctly, and a temporal stand-in replaces
  its DLSS pass. What only this game needs is off for other games. The fog may still flicker.

- **Fixed flicker, wrong objects and stretched triangles in Yoshi and the Mysterious Book on NVIDIA**
  (`#311`): the game's memory and the GPU's copies of it got out of step. Four of the fixes are on for
  every game (`EDEN_NX2_MULTI_WATCH`, `_STORE_AFTER`, `_SHARED_PAGE_TRACK`, `_COPYBACK_GUARD`; `=0` turns
  one off). Yoshi also waits for its shaders instead of skipping draws, so it hitches more while they build.

- **Fixed Zelda: Breath of the Wild (Switch 2 Edition) running at twice the speed** (`#326`).

- **Fixed a GPU hang while Donkey Kong Bananza loads a level** (`#327`): a draw could use an old copy of
  its parameters (`EDEN_NX2_RECORD_ORDER`, on for Bananza only).

- **Fixed a low frame rate after some level loads** (`#329`), seen in Donkey Kong Bananza: small uniform
  buffers could get stuck on a much slower path. Switch 2 games now always stream them
  (`EDEN_NX2_UBO_STREAM=0`: as before).

- **Fewer frame time drops from the GPU threads**: the split GPU back now runs on the third CPU core and
  the front on the second, where other programs disturbed the back less (`#323`; `EDEN_NX2_BACK_CORE`,
  `EDEN_NX2_FRONT_CORE`). The GPU now reads the draws its own culling wrote, without the CPU waiting for
  them (`#330`, Mario Kart World; `EDEN_NX2_HLE_MULTI_DRAW=0`: off).

- **The fixes single games need are in one table** (`#324`, `src/core/nx2_game_defaults.h`). A switch you
  set yourself still wins over the game's, and the game's own Tuning tab names the ones it uses.

- New opt-in switch: `EDEN_NX2_EVEN_PRESENT=<ms>` shows frames more evenly, for a few milliseconds of delay.

- **Stopping a game frees its memory** without closing the emulator: the emulated console's RAM (up to
  12 GB) stayed in use until the window was closed, and so did the JIT code of games whose process was
  still referenced at shutdown (`EDEN_NX2_FREE_ON_STOP=0`: keeps the RAM as before).

- **Fewer frame rate drops in Mario Kart World**, both on by default for every Switch 2 game: the back thread
  no longer waits for the recording thread to write a value it sent there itself
  (`EDEN_NX2_COND_KNOWN=0`: off), and the game's presents, which wait for the vblank, no longer hold up its
  other graphics service calls (`EDEN_NX2_PRESENT_THREAD=0`: off).

- **Donkey Kong Bananza's dynamic frame rate now goes below 40 fps**: the game dropped to 30 whenever it could
  not hold 40; it now runs at what it can reach, down to 25 (`EDEN_NX2_DK_DYN_MIN_FPS`; `=40`: as before).
  Setting that switch lower had no such effect before, because the game checks for 40 fps in a second place.

- **Less CPU time for memory copies and scalar float code**, on by default: the SDK's memcpy, memmove and
  memset work on the host memory in one call (`EDEN_NX2_SDK_HLE_DIRECT=0`: off), and scalar floats stay in
  vector registers more often (`EDEN_NX2_JIT_XMM_SCALARS=0`: off).

- New opt-in switches: `EDEN_NX2_JIT_CHECK_FLAGS=1` shortens the host code of CBZ/TBZ (no clear gain measured),
  and `EDEN_NX2_SDK_HLE_TIMER=1` logs how much time the SDK functions take on each guest thread.

## Dozer 0.3.2 (`v0.3.2`)

- **Orbitals** (base game and Deluxe Edition) runs. Its rows of the game table turn on
  `EDEN_NX2_REPORT_WAIT`: query reports are written in order, after the GPU data before them, and the
  game's reads of pending counters wait (see-through scenes, a freeze on load, split-screen flicker). For every game:
  - More Switch 2 shader forms are lowered (from Lichii and Orchid): TXD with a uniform handle, SURED with
    a register handle, IMAD with a negated addend and IADD3.X with a second carry. Texture operands
    that would overlap the registers the lowering reserves are rejected.
  - 2D-engine copies between 3D surfaces copy the addressed slice.
  - Vertex and index buffers are bound again when a submission lands before the draw, and the query sum
    shader keeps its last batch.

- **Fixed a possible freeze when a game creates or destroys GPU memory regions** (Mario Kart World while
  driving): the graphics service could hold a lock the GPU thread needs while it waited for the emulated
  kernel, and the GPU thread waited for the kernel itself when it gave a region memory. Blocks are now
  prepared ahead on the service's helper thread, and the service doesn't hold the lock across kernel calls.

- **Fixed CPU writes the GPU could miss**: a single guest write to memory the GPU uses told the GPU thread
  before its bytes were stored. If the page was uploaded in between, the GPU kept the old bytes until the
  next write there, which could show as misplaced or badly animated models. It is now told again afterwards,
  as block writes already do (`EDEN_NX2_BLOCK_WRITE_AFTER=0`: as before).

- **Fixed an invalid shader that could crash NVIDIA's driver** while Mario Kart World's saved shaders load
  (`nvgpucomp64.dll`): for a storage buffer whose address may come from a table in memory, unrelated data
  from another branch of the shader could be taken for the address, and used where it was never set.

- **Fewer fps drops in Mario Kart World**: when the game's GPU culling decides what to draw, the GPU thread
  no longer waits for the result; the graphics card reads it itself (`EDEN_NX2_HLE_MULTI_DRAW=0`: as before).

- **Fixed Kirby and the Forgotten Land (Switch 2 Edition)** (`#307`): the picture was shown upside down
  (the game's present flag for a flip was ignored), and the video went black after the menu because a
  vertex shader and some compute shaders were rejected, so their draws were skipped.

- **Fixed crashes, garbled graphics, speed and movies in Zelda: Tears of the Kingdom (Switch 2 Edition)**
  (`#309`): hinted textures are read and written in the Switch 1 block order, a texture-sample operand
  that was read wrongly (the 3D block compression shader read one texel 16 times) is fixed, the movie
  network and skipped draws are lowered, and presents are paced by the buffers' release fences. Its
  tensor programs that the driver has not built yet are skipped by default, so the first movie no
  longer stands still. For the driver crash in `nvgpucomp64.dll` while pipelines build, there are new
  diagnostics: `EDEN_NX2_PIPELINE_BUILD_TRACE=<file>` logs each driver build, `EDEN_NX2_PIPELINE_BUILD_SERIAL=1`
  builds them one at a time, and `EDEN_NX2_PIPELINE_NO_OPT=<shader hash>,...` builds chosen pipelines
  unoptimised. The switches are in `dist/nx2_switches.txt`.

- **Fixed low fps that came and went with level loads** (up to 20 fps in Donkey Kong Bananza): shader
  constants could get stuck on a slow path until a later load (`EDEN_NX2_UBO_STREAM=0`: as before).

- All builds, releases included, are made with Clang and link-time optimization (ThinLTO). Windows used
  MSVC and Linux GCC, macOS had no link-time optimization.

- The busiest GPU thread runs on the third CPU core and the next busiest on the second, the other way
  around than before: other programs use the second core more, which slowed it down
  (`EDEN_NX2_BACK_CORE`, `EDEN_NX2_FRONT_CORE`).

- `EDEN_NX2_EVEN_PRESENT=<ms>` (off by default): an image that comes early after a late one is held up to
  that long, so images reach the screen evenly.

- `EDEN_NX2_FRAME_TIMELINE=1` (with `EDEN_NX2_SLOW_FRAME_MS`) logs when the game and the GPU threads waited
  in each slow frame.

## Dozer 0.3.1 (`v0.3.1`)

- **Fixed a regression from 0.3.0's restart-free game switching** (`#285`): the Dynamic FPS flags were
  cleared after NVDRV started, which is after the loader had applied the patches. VI2 then missed
  Donkey Kong Bananza's VRR handler, and frame pacing was off for both games. The flags are now reset
  before the next game's patches are applied (`#297`).
- **Docs**: the README is compact again, and the full manual is in `GUIDE_DOZER.md` (`#295`). The
  experimental `start-reactive-experimental.bat` launcher is removed, and the README and guide cover
  the Linux and macOS builds (`#296`). The uninstaller removes `GUIDE_DOZER.md`.

## Dozer 0.3.0 (`v0.3.0`)

- **Defaults**: the Default preset now enables Reactive Flushing, software read traps, Render target fit
  (`EDEN_NX2_RX_RT_FIT=3`) and Barrier Feedback Loops, in the menu and `start-default.bat`. The
  Experimental preset is gone. Configs move to FormatVersion 3 once: boxes left at their default take
  the new defaults, boxes set by hand are kept. Barrier feedback loops are switched on at the first start only.
- **Reactive Flushing, software read traps** (`EDEN_NX2_READ_TRAPS`): GPU-written pages are tracked in a
  lock-free two-level bitmap, so a CPU read of them needs no `VirtualProtect` call, TLB shootdown or
  hardware fault. Buffer and texture caches arm and disarm it, and memoised arms are invalidated per
  8 MiB bucket, so unrelated buffers stay hot. Batched CPU read-backs serve a frame's reads with one
  async download, and most clean-page checks skip the buffer cache lock.
  - Eager fence copy-backs stay on under the traps (`EDEN_NX2_SW_TRAP_COPYBACK=0` skips them).
    EarlyDownloads stay off under the traps unless `EDEN_NX2_EARLY_DOWNLOADS=1`.
  - The pitch-linear forced flush stays on for Switch 2 with Reactive Flushing (`EDEN_NX2_RX_PITCH_FORCED=0`
    turns it off); it fixes the folded Lakitu lap and countdown sign in Mario Kart World.
- **Block writes notify the GPU after they land**, for any size (`EDEN_NX2_BLOCK_WRITE_AFTER=0` restores
  the old order). A write to a page the GPU was not caching is now checked afterwards, with fences on
  both sides. The Duskbloods' network test no longer shows stuck or exploding vertices.
- **Native Switch 2 task and mesh shaders** are drawn with `VK_EXT_mesh_shader`. Without that extension
  they run as compute and their output is drawn (`#161`). Indirect mesh draws are still skipped.
- **Native draws that cannot be skipped no longer wait for their pipeline** by default. The
  waits come back with `EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1`.
- **Stage B and kernel throughput**: fast paths for small writes, TLB hits, dynamic state and
  single-range flushes; batched same-buffer copies in the fence copy-back; a GPU-modified texture
  page filter, so CPU reads stop taking the texture cache lock; a compute version of the sampled
  texture memo; a lock-free scheduler context guard; a `CoreTiming::RescheduleEvent` used by the
  hardware timer. They aim at the CPU cost of the ~25k/s signal and wait address calls in Switch 2 titles.
- **Yoshi and the Mysterious Book** boots and runs: the Ampere shader forms its shaders use are
  lowered (draws were skipped before), `VSMS_MAPPING` and the engine support bits are reported,
  and the movie decoder's images are mapped for the GPU. Syncpoint waits wake after a mirrored increment.
- **Switch 2 Editions**: a linked NX or NUP archive whose Switch 1 program has a Switch 2 Edition
  boots the Switch 2 program and shares the Switch 1 add-ons (`#243`). Super Mario Bros. Wonder keeps
  its 19.2 MHz guest counter (`EDEN_NX2_CNTFRQ` overrides it). `pl:u` `RequestLoadNxFont` and `prepo:u`
  command 10500 are implemented, so Tears of the Kingdom's Switch 2 Edition no longer aborts.
- **Switch Sports Resort**: the six-axis sensor ranges are reported (the gyro abort), and 64-bit
  integer compares (`ISETP.EX`) are lowered, which brings back its black and missing shaders.
- Switch Sports Resort's crash on a null system archive name is fixed (`#261`).
- **Pokémon Pokopia**: command buffers submitted before their GPU mapping lands read the pushbuffer
  again (`#284`), so the game no longer hangs when it opens channel 3 at start. It replaces Super Mario Bros.
  Wonder in the README's game table; its FPS figure is carried over and not verified.
- **Early switch loading**: `nx2_switches.txt` is read before static initialisation, so the switches
  that were read into globals at startup (`EDEN_NX2_ALIAS_LAZY`, `EDEN_NX2_SSBO_MEMO` and others)
  now take the value the file sets (`#233`).
- Build fixes: the Linux release build (X11 `Success` and `BadValue` macros, `#291`), MSVC (Switch 2
  mesh shader ops and narrowing, `#160`), and lambda captures on Clang and GCC (`#286`, `#288`).
- Upstream fixes ported from Lichii and Orchid: Switch 2 shader lowering (SHFL, IMAD.WIDE, LEA, TLD,
  texture and surface forms, phi and immediate fixes), texture and buffer cache fixes (synchronised
  uploads, sparse segments, blit sources, aliases), kernel and common fixes (page tables, sparse vectors,
  fibers, worker tasks), and HLE fixes (H.264 framing, NV12 copies, CMIF out buffers). The commits are in
  the git history since `v0.2.9`.
- **Shared x64 Dynarmic code cache** (`EDEN_NX2_JIT_SHARED_CACHE`, on on x64 multicore; `=0` off):
  all 6 CPU cores share a single 1 GiB x64 code cache (committed as used) instead of 6 separate
  512 MiB per-core caches, cutting ~72-74% of duplicated JIT code and block metadata.
  - `EDEN_NX2_JIT_IDLE_COMPILE` is skipped automatically while the shared cache is active, as
    blocks compiled by one core are immediately runnable by all other cores.
  - `EDEN_NX2_JIT_BLOCK_LIST` precompilation partitions saved blocks across worker threads into
    the shared cache so each block is compiled once instead of once per core.
- Windows: a low-priority `ZeroTrim` thread in `DeviceMemory` trims all-zero resident guest pages
  out of the process working set (`HostMemory::TrimZeroPages`, ported from Lichii #961 and #1451),
  reducing RAM usage in Donkey Kong Bananza and other titles without disk paging. Only while host
  RAM is short.
- Linux: `HostMemory::ClearBackingRegion` punches holes (`fallocate` `FALLOC_FL_PUNCH_HOLE`) when
  clearing whole dirty granules to zero (`EDEN_PUNCH_HOLE=0` disables it).
- `EDEN_NX2_UPLOAD_AHEAD` (on unless `=0`): a buffer upload to bytes only earlier
  frames used goes ahead of the frame's draws, behind one barrier, instead of ending their render
  pass. A buffer used every frame never lost its marks before, so its uploads all stayed among the
  draws. `EDEN_NX2_SLOW_FRAME_MS` lines now count render passes and uploads of both kinds.
- The split GPU thread now leaves the texture cache, descriptors and render targets to the recording
  thread (`EDEN_NX2_AB_CACHES=1`: the back thread owns every cache). The back thread now works on
  the engine's own 3D registers there and sends only changes, with the direct path's fast constant
  buffer writes (`EDEN_NX2_AB_PRIMARY=0`: on a copy of them), and render target page ranges are kept
  across frames. Longer GPU-written command lists no longer make the front wait there.
  `EDEN_NX2_UBO_KEEP` works there now (it never kept a uniform buffer before), and a draw no longer
  reads the recording thread's position to note its render targets and texture pools.
- State register writes that only set a register are stored in one loop on the back thread
  (`EDEN_NX2_STATE_RUNS=0`: one by one as before). Index buffer size lookups and the check of constant
  buffer writes against the texture pools in flight remember their last answers.
- Fences, semaphore releases and the end of a frame go to the recording thread too
  (`EDEN_NX2_FENCES_TO_C=0`: as before). The back thread stopped for it at each.
- Compute dispatches are sent to the recording thread as well, which was stopped for each group of
  them (`EDEN_NX2_COMPUTE_TO_C=0`: as before).
- Conditional rendering that reads memory no longer waits for everything the recording thread has
  queued (`EDEN_NX2_COND_AHEAD=0`: as before).
- Buffer pages the game rewrites together each frame are opened by its first write to one of them, and
  uploaded together, instead of page by page (`EDEN_NX2_WRITE_RUNS=0`: as before).
- ASTC textures recompressed on the GPU share a few larger temporary images instead of needing one of
  their exact size, which each new size had to make on the GPU thread while a course streamed in
  (`EDEN_NX2_TRANSCODE_REUSE=0`: as before).
- `EDEN_NX2_SLOW_FRAME_MS` logs once a second which other programs use the CPU (Windows). In a Mario
  Kart World race both split GPU threads slowed down with it.
- Switch 2 movies: the next frame is converted before the game gives an image back. Mario Kart World
  could miss it by a fraction of a millisecond, and its race intro then stuttered.
- The storage range cache checks a range against new unmaps when it is next used, not all of its up
  to 65,536 ranges at each unmap, and its entries are about a third of the size.
- Low-RAM cold hints (ported from Lichii #756, #1568, #1581): uploaded texture/buffer guest memory
  and GPU-only/sparse backing are hinted cold (`VirtualUnlock` on Windows, `MADV_COLD` on Linux)
  only while available host RAM is below 25% and below 4 GiB.
- Vulkan multi-range buffer cache retires entries unused for more than 60 frames (ported from
  Lichii #2054).
- `EDEN_NX2_SPARSE_TILES` (on; `=0` off): `nx2:gpu` sub 216 inside a sparse region maps tiles onto
  the game's own memory instead of backing separate 4 MiB blocks (saves ~3 GiB in Mario Kart World).
- `EDEN_NX2_GPU_ONLY_LAZY` (on; `=0` off): non-sparse `nx2:gpu` sub 214 GPU-only regions (such as
  Donkey Kong Bananza's 1.2 GiB of render-target pools) are backed lazily per 4 MiB block on first
  GPU write instead of whole at creation (The Duskbloods keeps whole backing).
- Reduced `Nx2GraphicsServerMemorySize` from 8 GiB to 4 GiB (cutting upfront Switch 2 Windows boot
  commit from 20 GiB to 16 GiB), and ported Lichii #645's Windows `VirtualAlloc` probe and retry on
  `CreateFileMapping2` so Windows expands a system-managed pagefile instead of failing boot or
  dropping fastmem.
- Vulkan: skip `VkPipelineCache` (`vulkan_pipelines.bin`) on NVIDIA, AMD proprietary, RADV (with
  Mesa's shader cache enabled), and MoltenVK, where the driver already caches compiled pipelines on
  disk (avoids duplicating compiled pipeline blobs in RAM and mid-session save stalls).
- **Switch 2 controllers**: Pro Controller 2 and Joy-Con 2 (left, right and as a pair).
  - USB: SDL's Switch 2 HIDAPI driver is enabled explicitly, and Switch 2 Joy-Cons are recognised
    by vendor and product ID, so they pair as dual Joy-Cons and get the SL/SR defaults.
  - Windows Bluetooth LE (`switch2_ble.cpp`, MSVC builds): Pro Controller 2 and Joy-Con 2 L/R
    connect without a cable and appear as SDL virtual gamepads, with motion and rumble.
  - Games: the Switch 2 Joy-Con pair style (`NpadStyleTag` bit 12) is served by the dual Joy-Con
    pad only to games that ask for it by name, and the Joy-Con mouse sensor (`hid` 3110-3113)
    is answered, driven from the sticks (stick click lifts that Joy-Con off the surface).
- Fixed crash when stopping and starting a game in the same emulator session. Removed warning that a
  restart is required.

## Dozer 0.2.9 (`v0.2.9`)

- `DK_DYN`'s present and vblank bypass is no longer skipped while VP9 video plays (0.2.8 did):
  the clips that drifted were not VP9, and the skip changed nothing for them.
- While a VP9 movie plays, the vblank pacing sleeps wholly in the guest kernel (no host tail or
  spin on the core, as Lichii does): Mario Kart World's 1440p movies decoded at 0.75x speed with
  `PACE_GUEST_SLEEP` on. `EDEN_NX2_PACE_GUEST_SLEEP=0` still turns the guest sleep off.
- **NVIDIA Reflex** setting (Graphics, Advanced, per game too; shown with an NVIDIA GPU): Off, On (the default) or
  On + Boost, through `VK_NV_low_latency2`. Each guest frame begins with a sleep where the driver
  asks (the GPU thread, holding the guest back), carries a present id through its queue
  submissions and present, and has its stages marked, so a driver frame cap acts before the frame
  starts.
  `EDEN_NX2_REFLEX=0/1/2` overrides it. Needs a restart.
- **FPS Limit** setting under it (0, no limit, by default; grayed out while Reflex is Off): a
  frame cap held where the Reflex sleep is, on a fixed schedule that lets a slow frame catch up at most one frame, and it can be changed while a game runs.
- A Switch 2 game's vblank rate follows an FPS Limit of 20-60 (the vsync events tick at it, read again
  on every tick; the pacing grid stays at 60 Hz), so a capped cutscene stays with its audio.
  `EDEN_NX2_VSYNC_HZ` sets it instead; above 60 stays at 60 Hz. Both stay on while a VP9 video
  plays (some games play videos during gameplay).

## Dozer 0.2.8 (`v0.2.8`)

- `DK_DYN` also skips the wait in Bananza's vsync function (until 0.99 * interval / 60 s after the
  frame start), the one Mario Kart World's patch skips; found once in Bananza's main module.
  `DK_DYN_NOWAIT=0` keeps it. One play test felt smoother; frame statistics did not differ.
- macOS build fix for the indirect dispatch barrier (the dispatch lambdas captured a constant
  that clang rejects).

- NVDEC emulation now defaults to GPU (it was CPU); the menu marks it "(Default)". Anyone on the old
  default may move to GPU decoding.
- Pacing sleeps run in the guest kernel by default (`PACE_GUEST_SLEEP`, `=0` for host sleeps):
  the vi2 present thread shares emulated core 3 with the game, and a host sleep starved its
  threads, so Bananza stepped to 20 fps after a load hitch and stayed there.
- `MODE_PACE` is no longer set for Bananza (opt-in only), and `DK_DYN`'s vblank bypass is off
  while VP9 video plays, so cutscenes follow the game's interval and the audio clock.
- vi2: 31's events are kept per slot, 261 and 263 to 271 bind them (vsync or change events), 32
  returns the slot's event, and the even commands 262 to 272 unbind.
- A compute dispatch waits for earlier writes at the draw indirect stage on every GPU, not only AMD:
  an indirect dispatch reads its grid there.
- `EDEN_NX2_TEXTURE_MEMO` (on; `=0` off): each pipeline remembers its sampled texture views and
  samplers. A full graphics draw whose texture handles are unchanged skips reading the handles
  and resolving the views again. The entries are checked against the handle addresses, the
  descriptor bytes, the bound ids, and the mapping and sparse backing epochs before reuse.
  No after numbers yet. Safe turns it off.
- The Duskbloods Network Test logs in online again. Three things were missing: `TCP_NODELAY` and
  `SO_REUSEADDR` set on a socket now read back (the game closed any socket whose read-back was
  empty), `bsd` implements `RecvMMsg`, `SendMMsg`, `EventFd` and `Read` (an eventfd used to share
  fd 0 with the first real socket), and `ssl:s` implements `CreateContext`, `CreateContextForSystem`,
  `GetCertificates`, `GetCertificateBufSize` and `SetInterfaceVersion`, keeping the socket after
  `SetSocketDescriptor` so the handshake can run.
- BCAT: delivery cache file names such as `regulation_nt_0_900.bin` are accepted. They were
  rejected because they were checked as directory names.

## Dozer 0.2.7 (`v0.2.7`)

- Mario Kart World's light uniform draws: on the Dandelion Depths peak, 19,573 draws/s fell
  back to full draw setup in `LightUniformOk` and `LightUniformOkB`, more than the 18,263 light
  uniform draws that ran. Two checks were too conservative. The write tracking held 8 ranges
  (now 32, and overlapping or touching writes merge). The coarse sparse-backing hull rejected
  any write inside it; it is now a comparison of the GPU mapping epoch and a new sparse
  backing epoch, since a first backing of a sparse block does not move the GPU page table.
  No after numbers yet.
- `EDEN_NX2_WRITTEN_MEMO` (on; `=0` off): `MarkWrittenBuffer` remembers the last 128 written
  buffers and skips the repeat marks until a CPU write, a rotation of the recent GPU-written
  set, or (for some ranges) a fence flush invalidates the entry. On Mario Kart World's Race 2 compute peak it took
  38 ms/s over 45,417 calls/s.
- `EDEN_NX2_ACQUIRE_SUSPEND_GEQ` (on; `=0` drains as before): a greater-or-equal semaphore
  acquire that is not met suspends without draining Stage B, as equal acquires already did.
  On Dandelion Depths, Stage A spent 190-241 ms/s draining on these acquires, and none of the
  sampled waits were met by Stage B or the fences; they waited on another channel or the guest
  CPU. Stage A resumes on the same 1 ms or 8 ms valve as the equal acquires.
- Both new switches are documented in `dist/nx2_switches.txt`; the Safe preset turns both off.
- With `EDEN_NX2_FRONT_QMD=0`, a known short queued release followed by a compute launch still
  drains, as before.

## Dozer 0.2.6 (`v0.2.6`)

- Native shaders: `I2F.F32.U8` now lowers from any source byte, not only byte 0. Before, the
  program was rejected and every draw using it was skipped; Donkey Kong Bananza's salt goo
  vertex shader converts byte 3 and was not drawn.
- Native shaders: the 64- and 128-bit zero stores (`STG.E.64/128 [URn + Ra], RZ`) no longer
  overwrite their own zeroed data with the computed address. Donkey Kong Bananza's melting goo
  got NaN normals from it.
  The address pair also stays off R253, which a uniform-predicate guard uses to save its
  predicate, so a guarded store no longer restores a wrong predicate.
- Native shaders: 64- and 128-bit `STS` zero stores (0x388) zero scratch registers instead of
  passing RZ, which the translator rejected as an unaligned source register.
- `DMAClear` checks the full byte range when looking for registered buffers. It used a quarter
  of it (the amount is in words), so buffers in the upper three quarters kept stale GPU data.
- The DMA pusher's `dma_increment_once` flag can no longer be clobbered by the fence thread
  writing `synced` (they shared one byte of bitfields; `synced` is now atomic).
- Inline uploads: the word-by-word native upload flush now splits at 4 KiB GPU pages too, as the
  bulk path already did, so an upload crossing into a non-contiguous page no longer misses the
  second page's cache updates.

## Dozer 0.2.5 (`v0.2.5`)

- `EDEN_NX2_FRONT_QMD_UPLOAD` (on with `EDEN_NX2_FRONT_QMD`; `=0` off, `=2` shadow verify):
  the front thread overlays still-queued inline uploads onto QMD reads, so a greater-or-equal
  acquire on a QMD semaphore no longer drains the back thread while the descriptor is
  patched in place. Mario Kart World's compute-heavy stretches were the case it targets.
- Mario Kart World's compute path, aimed at its BC and compute time in the final stretch (no
  before and after numbers yet): native compute inline uploads go in bulk transfers, a duplicate
  QMD descriptor read is skipped, small unmodified compute uniform buffers skip the buffer
  lookup, and repeat compute dispatches reuse a 4-entry pipeline cache and record their binds
  and dispatch in one call.
- `EDEN_NX2_MEMSET_HLE` also recognises Mario Kart World's SDK `memset`, so it runs as host
  code in that title too (`EDEN_NX2_MEMSET_HLE=0` turns it off). Donkey Kong Bananza is
  unchanged.
- Mario Kart World's video decoder, for the rare abort (2162-0001) at the start of a video: the
  submission-ready event stays clear while the decoder is stopped and after the end of a
  stream, and is signalled right after a flush. Start is its own command. Submit with info
  (command 400) reads the frame's position from its information block, and the initialize
  variants (201, 202, 210) answer with success. Ported from Lichii and Orchid; a candidate fix,
  not yet confirmed on the game.
- The decoder logs each session's first 400 calls at info level with the queue state, to help
  find that abort. `EDEN_NX2_VDEC_TRACE=1` still logs every call.
- Switch 2 syncpoints (no switch): nx2:gsv's read-only page now mirrors each guest syncpoint
  increment before a wait armed through nx2:syncpt is answered, so the woken client no longer
  reads an old value from the page. `nn::movie` checks the frame's sync right then, which is the
  likely cause of the rare abort (2162-0001) in Mario Kart World and Donkey Kong Bananza
  mid-movie. Ported from Lichii; a candidate fix, not yet confirmed on the game.
- Recorders for the next abort (2162-0001), on by default and logged when a guest thread breaks:
  - `EDEN_NX2_VDEC_RECORDER` (`=0` off): the video decoder's last 2048 events, with the queue
    state, each reply, and the syncpoint waits on the decoders' syncpoints.
  - `EDEN_NX2_GUEST_RECORDER` (`=0` off): each guest thread's last 64 SVCs and service requests,
    so the breaking thread's last waits and replies show up next to its backtrace.

## Dozer 0.2.4 (`v0.2.4`)

- `EDEN_NX2_SPARSE_FAST` (on; `=0` off): a GPU write into a Switch 2 sparse block that already
  has memory skips the backing locks, which the game's sparse map calls also take. A write
  inside the span but outside every sparse region skips them too. Mario Kart World's last
  stretch, once about 3 GiB of terrain is backed, went from 19.4 to 18.9 ms per frame; Donkey
  Kong Bananza has no sparse regions.
- `EDEN_NX2_FRONT_QMD` (split front, on by default, `=0` off): mirrors native QMD semaphore
  releases on the front thread so later greater-or-equal acquires can be satisfied without
  draining the back thread.
- `EDEN_NX2_STAGE_COMPUTE` and `EDEN_NX2_HLE_RENDER_ENABLE` are now on by default (`=0` off).

## Dozer 0.2.3 (`v0.2.3`)

- Switch 2 task and mesh shaders (`VK_EXT_mesh_shader`). While mesh control is on, the vertex
  slot is the task program (or the mesh program when there is no task) and the tessellation slot
  is the mesh program. Those draws run as `vkCmdDrawMeshTasksEXT`. A device without the extension
  runs the same programs as compute shaders and draws the primitives they write. Indirect mesh
  draws, and mesh pipelines that are not a task plus a mesh plus a fragment shader, are still
  skipped. `EDEN_NX2_NO_MESH_SHADER=1` takes the fallback on a device that has the extension.
- Mario Kart World's heavy stretch: about 12% faster (21.4 to 18.9 ms per frame on one lap),
  and Donkey Kong Bananza no slower. `=0` turns each off:
  - `EDEN_NX2_LIGHT_INDEX`: an index format change, `render_enable.mode` and
    `clear_report_value` no longer end the light chain, as in Lichii's fast draw.
  - `EDEN_NX2_LIGHT_LOOP`: `index_buffer8/16/32` and one-instance `vertex_array_instance_*`
    draws stay light; when their own binds end the render pass, it is begun again.
  - `EDEN_NX2_SUBMIT_DRAWS`: Switch 2 titles submit every 1024 draws instead of 4096 (from 512
    at a render pass boundary, or when the GPU has finished the previous submission). 1024 ran
    both games faster than 512.
- Mario Kart World's texture cache on a 12 GB card (a video memory budget under 13 GiB): the
  collector starts a margin under its critical line, instead of near 7 GB, so costly images are
  no longer evicted and rebuilt with about 4 GB unused. The size is read from the first budget
  check, as a 16 GB card's budget later shrinks to about 13.5 GB.
- Mario Kart World's video decoder: after a movie ends the game acquires a frame for each
  completed fence, so the images it releases are handed back as end-of-stream frames (ported from
  Lichii). Before, an empty ring aborted the game (2162-0001) on an endless loading screen.
  On for that title only; `EDEN_NX2_VDEC_EOS_DRAIN=0` turns it off.

## Dozer 0.2.2 (`v0.2.2`)

- On by default (`=0` turns each off): `EDEN_NX2_LOCK_BOOST`, `EDEN_NX2_JIT_SCALAR_FWD`,
  `EDEN_NX2_MEMSET_HLE` and `EDEN_NX2_MEMCPY_HLE` (the last two with the x64 JIT and multicore;
  `LOCK_BOOST` for Switch 2 titles, `=1` for others, boosting to one level below the game's
  highest-priority thread). They also take `off`/`on`, and startup logs what was read. In Donkey
  Kong Bananza's first boss fight (Windows, CPU accuracy Auto) the late part went from 29.4 ms
  per frame (p95 53.3) without the JIT switch to 25.5 ms (p95 33.9) with it, and the end from
  37.0 ms to 33.5 ms with the memset/memcpy switches; Mario Kart World runs with them too.
- `EDEN_NX2_MEMSET_HLE` (CPU): the SDK's `memset` runs as host code. In Donkey Kong
  Bananza it is the hottest guest code at the end of the first boss fight (about 6% of the main
  thread), and the JIT ran it 32 bytes per loop pass, reloading its registers each time. It is
  found by its instructions; writes go through the emulator's memory functions, so GPU memory
  tracking sees them. `=2` only finds it and logs the calls and sizes every 10 s.
- `EDEN_NX2_MEMCPY_HLE` (CPU): the same for the SDK's `memcpy` and `memmove`, which the
  main thread and the GameUpdater threads call through the fight. A `memcpy` with overlapping
  ranges still runs the guest code. The 10 s line ("SDK functions as host code") covers all three.
- `EDEN_NX2_JIT_FCMP_FLAGS=1` (CPU JIT, off): a float compare (FCMP) that is followed right away
  by an FCSEL, CSEL or conditional branch also loads its result into the host flags, so the
  reader uses them instead of reloading NZCV from the guest state. Startup now logs which JIT
  switches are on ("JIT switches: ...").
- `EDEN_NX2_JIT_SCALAR_FWD` (CPU JIT): a scalar float written to a vector register is
  handed straight to the next instruction that reads it, instead of being stored to the guest
  state and read back, and taking element 0 of a scalar is the scalar itself. Scalar float code
  then stays in host vector registers instead of going through memory and a GPR for every
  instruction. On the 40 hottest blocks of Donkey Kong Bananza's first boss fight the x64 code is
  11.4% smaller with CPU accuracy Auto (12.5% with Unsafe), and up to 36% for float-heavy
  ones (built on Linux; Windows code is larger).
  The results are identical: the off and on code were run from the same random states and
  compared (x64 only).
- `EDEN_NX2_GUEST_PROFILE=1` (diagnostics, off): a guest CPU profiler. Each emulated core is
  stopped at a JIT block boundary about once per `EDEN_NX2_GUEST_PROFILE_US` (default 1000) while
  it runs guest code, and the guest PC and frame-pointer chain are recorded. Every 10 s: the
  threads sampled most, each one's hottest code and the functions it spends most time under (as
  module+offset), and the instruction words of the hottest code with the size of the host code
  compiled for it. Once per run, the host code of up to 40 of the hottest blocks is logged too,
  to see how the JIT translated them. x64 JIT only.
- `EDEN_NX2_LOCK_BOOST`: while a game thread owns a mutex other threads wait on, it
  runs at the game's highest allowed priority (or `EDEN_NX2_LOCK_BOOST_PRIO`) until it unlocks.
  Aimed at the first boss fight's slow part, where `SYNC_DIAG` showed the six pinned
  `VoxelDisplayMeshUpdater` threads holding a shared lock while higher-priority game threads ran
  on their core. This differs from the console's scheduler. `=2` changes nothing and logs every
  10 s how many owners it would have raised, and from which priority.
- `EDEN_NX2_SYNC_DIAG=1` (diagnostics, off): every 10 s, what the game and the GPU threads wait
  on each other for. GPU side: the split front's semaphore acquires (how many went on at once, the
  waits by what met them with their times and the back work queued, the semaphores waited on
  most), the drains acquires made by why, with how much queued work they waited for and how much
  of it came after the release the acquire needed, the front's OS sleeps on suspended channels,
  how long the releases the front sends take to run on the back, and QMD releases until their
  fence lands. Guest side: per game thread its time in SVCs by kind (sleep, yield, wait
  synchronization, locks, condition variables, address waits, IPC) against its run time, the
  lock, condition variable and address waits another thread's signal ended (how long they waited
  for the signal, and from the signal to their return; for lock owners woken over 0.5 ms after
  the unlock and unlocks over 0.1 ms, which other threads used their core meanwhile and at what
  priority against theirs), the other SVCs called most, and nvhost
  event waits. The game's GPU syncpoint waits (`nx2:syncpt` slot events): their times, and for
  the increment that ended each, whether the front had parsed it before the wait began, when its
  command list arrived and how long the back took to run it. For telling a guest CPU limit apart from GPU round-trip latency.
  Address waits: the six addresses waited on longest through svcWaitForAddress, and for the four
  threads that run most the addresses they wait on, with the threads whose svcSignalToAddress
  ended the waits and the waits no signal ended.
  Per emulated core, the time it sat idle with no guest thread to run.
- Orbitals audio: `auddmg:u`/`audsmx:u` are Orchid's implementation, which plays the game's output
  on a host sink stream. With the previous (main's) services Orbitals listed the device again and
  again and never created an audio stream, so the menu had no sound.
- Native QMD releases with a four-word structure (payload and timestamp) are decoded instead of
  failing the launch, and an undecodable release slot is skipped on its own rather than dropping
  the others. Orbitals' first launch failed on one.
- `nx2:vi2` command 53 (GetRecordedTimestamps) is implemented, with a tick recorded per present.
  Without it Orbitals' frame history never saw a frame as shown, froze after the logo and
  aborted on its render fence timeout (2162-0001) about 100 s later.
- Native shader lowering (from Lichii): the bindless 2D gather (`0xf63`, TLD4.B), LEA with a
  uniform operand (`0xc11`) and UPOPC (`0x2bf`). Orbitals' fragment shaders and compute dispatches
  using them were rejected, so their draws were skipped.
- Native shader lowering: the immediate funnel shift (`0x419`) also lowers without the wrap bit
  (the shift clamps at 32), which 32 rejected Orbitals vertex shaders used.
- `EDEN_NX2_AMPERE_REJECT=<hex opcodes>` (diagnostic, none): rejects native programs using those
  opcodes as before, to find which lowering a rendering fault comes from.
- Native program capture: a linked `CALL.REL.NOINC` is a call whose callee returns with RET.REL.NODEC
  (as the lowering already treated it), so the program ends at that RET. Taken as a jump, the
  capture never saw the end of such a program, read on into data and rejected it ("branch outside
  capture bounds"); one of Orbitals' menu draws was skipped for it.
- Native shader lowering: USHF on uniform registers above UR15 (`0x899`) and SUATOM (`0x593`).
  Orbitals' menu background is drawn by the vertex shaders using `0x419`; with those rejected it is
  black, and with its other rejected shaders and dispatches the picture was incomplete.
- Native shader lowering, the rest of Orbitals' rejects: MATCH.ALL on one word (`0x3a1`), 1D and
  buffer surface stores with a partial channel mask and strong stores (`0xb9b`), a shift by a
  constant-buffer amount (`0xa19`) and the bindless gather with a texel offset (`0xf63`).
- `nx2:gpu` 216 (`ExecuteSparseMapRequests`) maps and unmaps GPU ranges to the memory the game
  registered, as 211 and 213 do. It was auto-stubbed, so the one 942 MiB map the Duskbloods network
  test makes into its GPU-only regions never happened and its draws read nothing. Requests inside a
  lazily backed sparse region are left to that region, and an unmap inside a GPU-only region shows
  its own memory again; a request that crosses a region's edge is applied piece by piece. A
  smaller version of Lichii's tile handling.
- Switch 2 `auddmg:u` (virtual audio output devices) and `audsmx:u` (the sound mixer) are served:
  device list, default device, properties, format support (48 kHz PCM16 or float), stream creation,
  attach, engage, gain, events and ring cursors. Without them the Duskbloods network test called
  `GetDefaultVirtualOutputDevice` through a null pointer, then, once the device manager existed,
  retried creating its audio streams every second behind a black screen. There is no host sink
  behind the streams yet: output is consumed at real time and dropped, and input captures
  silence, so the game has no sound. The 5 ms pump runs only while a stream exists. Ported from
  Lichii without its sink changes.
- Native shaders: the TEX forms whose texture handle sits in a uniform register (`0xf60`) or
  right after the coordinates (`0x361`) lower to Maxwell TEX.B. The Duskbloods network test's
  first pixel shader was rejected with "unsupported native opcode", so every draw was skipped and
  the screen stayed black. Ported from Lichii.
- `hwopus` 100 (`GetClientSession`) hands out a Switch 2 hardware audio codec session: its manager
  and instance work buffer sizes, and decoding Opus and multistream Opus on the host. Auto-stubbed
  with zeros, the Duskbloods network test called a null function pointer in
  `nn::codec::hwacod::shim::WorkBufferSizeCalculator` right after its first frame. The shared
  Opus decode objects are left as they were. Ported from Lichii.
- Switch 2 GPU characteristics report `SUPPORT_REMAP` (bit 35) for the Duskbloods network test
  (`EDEN_NX2_SPARSE_REMAP=1` for any title). In a Dozer and a Lichii log of the same title, every
  memory registration (`nx2:gpu` 101) had a different flag word, and the game destroyed its
  GPU-only region and context right after creating it; with the bit it should map memory through
  `nx2:gpu` 216 as it does in Lichii (216 is handled now, see above). Ported from Lichii.
- `nx2:gsv` 115 grants the features the Duskbloods network test asks for instead of replying 0;
  other titles keep the 0 reply. The test asks for feature 0x2; denied, it created its 942 MiB GPU-only region, destroyed it and
  every GPU memory object at once, and aborted with 2162-0001. A request of 0 still gets 0.
  Found by comparing a Dozer log with a Lichii log of the same title. Ported from Lichii.
- Switch 2 GPU characteristics report the 2D, 3D, compute, inline-to-memory and ZBC engine bits,
  and `NVGPU_GPU_IOCTL_VSMS_MAPPING` is answered. Without them the Duskbloods network test's CUDA
  driver found no device, read a null object, closed its GPU address space and aborted with
  2162-0001. Ported from Lichii.
- `/dev/nvhost-prof-gpu` opens as a stub device for Switch 2 callers instead of failing. The
  Duskbloods network test's CUDA driver opens it, and with the open refused the game read a null
  object and aborted with 2162-0001. Switch 1 callers still get the refusal. Ported from Lichii.
- The Duskbloods network test boots: its remote memory (`svcGetInfo` type 31) was 0 and the game
  wrote to a null pointer about 2 s in and exited. Now the game gets 512 MiB, the application pool
  grows by 1152 MiB plus that (dropped with a log line, remote memory included, if the pools do not
  fit), and the memory totals it reads leave the remote memory out. Only for this title. Ported from Lichii.
- Profile: the memory stage's light draws in parts on cut a (`light geometry`, `index bind`,
  `vertex bind`, `light queries`, `light uniform`, `uniform storage/update/binds/record`).
- `EDEN_NX2_STAGE_COMPUTE` (back stages, cut a, on by default, `=0` off): the compute engine's
  methods run on BC, the stage that owns the caches, in the stream's order, instead of on A with
  the stages parked. Donkey Kong Bananza's first boss fight parks them ~1,100-1,400 times a
  second for its culling dispatches; each park waits for everything queued to finish and leaves
  the memory stage idle.
- `EDEN_NX2_COND_POST=1` (back stages, off): a render enable write whose override or mode reads
  no memory (always/never render, or mode True/False: every call of NVN's render enable macro in
  Donkey Kong Bananza's first boss fight, ~1500 a second) no longer parks the stages: A sets the
  result itself and sends the rest (ending host conditional rendering) to the stages in order.
  The other modes still read their counters in a join.
- `EDEN_NX2_HLE_RENDER_ENABLE` (split front, default `=1`, `=0` off): NVN's render enable macro
  without the front waiting for the back. `=1` sends the macro's writes and has the back read the
  two counters and set `render_enable.mode` at the same point of the stream (stages parked, as for
  a conditional render), so the result is the one the macro gets today; `=2` runs the macro as
  before and logs where the back's mode would differ. With `=1` the front's copy of the mode is
  not kept: a macro that reads it waits for the back first, and `EDEN_NX2_COND_DIAG` counts the
  calls on the back (no read times).
- `EDEN_NX2_COND_DIAG=1` (diagnostics, off): every 10 s, NVN's render enable macro on the split
  front, which reads two counters the GPU writes and sets `render_enable.mode` by whether they
  differ (Donkey Kong Bananza: 670-820 calls a second in its first boss fight, each draining the
  back first): its calls, the modes it set, how often its read waited or downloaded and the time,
  and the draws and clears the back skipped for a False mode.
- `EDEN_NX2_HLE_DIRECT=1` (test switch, off): NVN's direct draw macros run in C++ instead of the
  macro JIT: the index buffer and draw macro and the vertex attribute format and vertex stream
  macros, which Donkey Kong Bananza calls ~1,000,000 times a second in its first boss fight. A
  macro is taken when its code hashes to the version written here, at any position; they skip the
  JIT's per-call setup, and a write that changes nothing is dropped by the rule `FrontWrite` drops
  it by. Front diagnostics count them as HLE calls. `=2` checks the C++ against the
  macro on one call in 8 and logs differences. The profile counts the calls.
- `EDEN_NX2_MACRO_DUMP=<n>` (diagnostics, off): logs the code of the macros the split front calls
  most and `<n>` of their calls (parameters, data RAM reads and writes, every register write,
  marked where it changes the register), and per macro how many of its writes change a register.
  Each logged call runs again on a copy of the data RAM; the real call is unchanged.
- Tuning: the global tab has no preset any more. It is the boxes and a **Preset**
  box (Default, Experimental, Safe) that only ticks the boxes. Every game follows the
  boxes unless its Properties changes one, which gets a cross to reset it. Before, a game whose
  preset differed from the global one (Donkey Kong Bananza always did) ran that preset's boxes and
  ignored yours, so turning the RTSS overlay off for all games left it on there. Safe's shortcuts and
  Experimental's `RX_RT_FIT=3` are boxes now. Bananza has a **Graphics preset** (Performance,
  Quality) for its foliage, reflection and shadow levels. An older `qt-config.ini` is carried over:
  a global Safe or Experimental becomes its boxes, and a game's own preset becomes the boxes and
  levels it changed.
- Launchers: `start-performance.bat` is now `start-default.bat`, and `start-quality.bat` is gone (it
  only cleared Bananza's three level lines; set Foliage, Reflection updates and Shadow quality to
  High in Bananza's Properties instead).
- Tuning: the Frame generation box is gone; frame generation is only in the Graphics tab, where
  *Enable Frame Generation* is the only checkbox of its rows now. Safe no longer turns it off.
- Tuning: the FPS overlay in RivaTuner is off until ticked (the Default and the first start no
  longer tick it, and neither do `start-default.bat` and `start-reactive-experimental.bat`). It is
  off after an upgrade too (it was on by default before): tick it again if you want it. The per-game tab no longer labels each box; only the cross shows a change.
- GPU threads, Windows (`EDEN_NX2_BACK_CPU=0` leaves them where Windows puts them): with at least 8
  cores, the split back, and with the back stages the front, each take a physical core, and the
  other threads stay off those cores. They were sharing a core with the game. The Safe launcher
  sets 0. Mario Kart World with the pack ahead was spending the whole frame on the game thread
  while the GPU had already finished.
- Vulkan, NVIDIA: `VK_EXT_vertex_input_dynamic_state` is used with driver 580.119.2 and
  newer (Graphics settings, "Vertex Input Dynamic State", turns it off). The check built
  its limit as a Vulkan version, which overflowed above every NVIDIA driver, so the extension was
  always off and the vertex layout stayed in the graphics pipeline key. Pipelines are built again
  once, since their keys change.
- Cache invalidation: a write that did not start on a 32-byte boundary is recorded through its
  aligned end. The size was measured before the start was pulled down, so the range ended short
  by that offset. Page invalidation still covered the tail, but `EDEN_NX2_UBO_KEEP` compares
  these ranges byte by byte and could bind the previous contents of a uniform buffer whose only
  change was in it.
- Switch 2 video: a movie's compressed frames are accepted only until 24 are waiting; further
  packets get nn::codec's busy result and the game sends them again when the decoder has room
  (the submission-ready event still stops at 8 waiting, as before).
  Taking the whole opening at once left the decoder behind the audio clock for the first moments
  of Mario Kart World's VP9 intro (the picture stuttered, then ran evenly once frames arrived as
  they were shown). End of stream is still taken, and a packet answered busy is kept so a client
  that does not resend it does not lose a VP9 reference.
- Texture cache: textures leave a few per frame instead of thousands at once. Mario Kart World
  climbed to 13 GB of device memory, then one frame deleted 4851 costly images and took 787 ms
  (Lichii stays near 8.6 GB). The expected line now stops at 5/8 of the device budget (about
  9 GB on a 16 GB card), and costly images unused for 150 frames leave a few per frame past it,
  including after the critical line (`EDEN_NX2_TC_STALE_COSTLY`, `=0` keeps them until the
  critical line; `EDEN_NX2_TC_EXPECTED_MIB` overrides the line). A gigabyte past the expected
  line that grace is 90 frames. A gigabyte past the critical line the collector's time limit is
  four times the usual instead of none. A skipped image was also using up one of the few delete
  slots, so old render targets at the front of the list kept the walk from reaching the textures
  behind them, and the first pass, which skips costly images, could use up the looks of the pass
  that deletes them.

## Dozer 0.2.1 (`v0.2.1`)

- GPU thread split: a Switch 2 GPU map, and a new sparse region, is applied before the front
  parses the command lists submitted after it. Before, those lists could be read through the page
  table while the map, or an unmap queued ahead of it, had not run, so the uploaded data stayed
  wrong: terrain broken from a level load on until the level reloads (seen rarely in Donkey Kong
  Bananza after quick level transitions). A burst of maps waits once, before the next command
  list, and that wait counts in the GPU profile as "mapping change".
- CPU JIT idle compile (x64, with the block list; `EDEN_NX2_JIT_IDLE_COMPILE=0` turns it off): a
  block one core compiles for the first time is queued for the other cores, and each compiles
  its queue while it has nothing to run, stopping as soon as it has work. Code reached for the
  first time (no saved list yet, or a new part of a stage) was compiled in game once by each
  core that ran it, up to 6 times; now mostly once. Every 30 s the log says how many blocks idle
  cores compiled.

## Dozer 0.2.0 (`v0.2.0`)

- Range sets: an empty range, or one whose end wraps, no longer reaches boost::icl's searches,
  which need non-empty intervals. Asked about an empty range, they returned every stored range from the first on, cut
  into pieces that end before they start. Donkey Kong Bananza hands the read trap set many empty
  ranges a frame (null written storage buffers): the pieces made "armed" page counts impossible,
  and arming only unarmed pages walked billions of pages. A written range of size 0 now queues
  nothing.
- `EDEN_NX2_TRAP_SET_CHECK=1` (diagnostic): logs changes to the set of armed read trap pages
  made without the buffer cache's lock, odd ranges handed to it, and pieces of it returned outside
  the range asked for. Such a piece no longer counts toward deciding that a range is already
  armed.
- Read traps: a trapped read always flushes through the rasterizer. A read of an armed page that
  fell inside an area cached from an earlier read (an image's) skipped it, so the page was
  disarmed while the buffer cache still counted it as armed: later GPU writes there never trapped
  again and the guest read old data (flickering rocks, foliage and thorns in Donkey Kong Bananza,
  whose culling reads indirect draw arguments the GPU writes).
- Read traps: a guest CPU write to a buffer page drops its read trap (the page stops being cached);
  the buffer cache now forgets it too, so the next GPU write there arms it again. Before, the
  page stayed untrapped while the buffer cache counted it as trapped.
- Read traps: a slow-path read checks a lock-free filter of the trapped pages before taking the
  read trap lock (Mario Kart World takes 5-10 million slow reads per 10 s). With the two fixes
  above its races run as in 0.1.7 (~48-50 fps).
- `EDEN_NX2_READ_TRAP_BUDGET_US=<us>` (test switch, off unless set): with read traps, reads of
  GPU-written buffer memory wait for its data at most `<us>` in each 1/60 s (up to 4x that after
  a quiet stretch), then go on with what memory holds. Not for play: a read that goes on finds
  older data. Mario Kart World could hang in a cutscene with it at 1000, never without it, and
  Bananza lagged at the first hit of a gold vein; with the read trap fixes it saved ~1% of
  Bananza's time.
- `EDEN_NX2_TRAP_CHECK=<1|2|3>` (diagnostic, slow): pages a read disarms stay unreadable, and each
  later read of one before a GPU write arms it again asks whether the GPU holds newer data there.
  "Read trap check" lines name those reads and say whether the newer data is the read's own
  buffer bytes, other buffer bytes on its page, or an image or query there. `=1` flushes every
  such read, `=2` none (reads behave as without the check), `=3` only those that may find older
  data.
- Vulkan: the device memory in use is asked of the driver at most every 50 ms instead of twice a
  frame (`EDEN_NX2_MEMORY_QUERY_MS`, `=0` every call, Safe), and the buffer cache no longer asks
  with Switch 2 titles, which collect by their buffers' own size. With NVIDIA's driver on Windows
  each query goes to the kernel driver and opens registry keys: in Donkey Kong Bananza 0.55 s of
  the GPU thread's 56 s in a recording, about 0.3 ms a frame.
- Texture uploads (`EDEN_NX2_ZERO_UPLOAD=0` turns it off): an image whose guest memory is all
  zeros is uploaded as zeros without the CPU unswizzle. Donkey Kong Bananza's spikes on entering
  new areas unswizzled 230-317 MB on the CPU, nearly all of it new render targets over all-zero
  memory; their uploads took 78-97 ms, now 24-55 ms (most of it checking the memory for zeros).
- `EDEN_NX2_SLOW_FRAME_MS=<ms>` (diagnostic, off unless set): one "nx2 slow frame:" log line
  for each frame longer than `<ms>`, with the images created and deleted, MB uploaded,
  pipelines built, waits for the split's back, read trap flushes, game file reads and CPU JIT
  compiles in it.
- `EDEN_NX2_FS_READ_MBPS=<MB/s>`: the rate game data reads are held to (40 unless set, `=0` no
  limit).
- GPU thread split: it now starts before the game creates its first Switch 2 GPU channel. When the
  channel came first, the split took it over unreliably: the boot hung (the game's first command
  list never ran) or the front ran macros it never saw uploaded and crashed. Donkey Kong Bananza
  hit it about half the time with the JIT block list, which makes its boot faster.
- CPU JIT block list (x64; `EDEN_NX2_JIT_BLOCK_LIST=0` turns it off): the blocks the JIT
  compiles are saved per game and compiled by every core, in parallel, after the game loads and
  before it runs. Donkey Kong Bananza's spikes on entering new parts of a stage were the JIT
  compiling 10,000-55,000 blocks in a frame (up to 0.65 s of compiling), 45-90% of them blocks
  another core had compiled already; with the list only code never reached before is compiled in
  game. Boot takes about 4 s longer (Donkey Kong Bananza, ~400,000 blocks) and loading screens
  are shorter. A list is for one build of the game (a game update starts a new one), and it
  keeps the newest blocks that fit in three quarters of the room a core's code cache has for them
  (its slow-path region, a quarter of the cache, fills first). (Fixed: it stopped after one
  block, because that region is only a quarter of the cache, and then cut the saved list down to
  that session's blocks.)
- Donkey Kong Bananza: the Foliage off box is now a **Foliage** dropdown: Off (as before), Low
  (10% of the foliage and 50% of the thorns, thinned in patches, drawn up to 200 units), Medium
  (50%, thorns 75%, 400 units) and High (the game's own). The thorns have their own density,
  `EDEN_NX2_DK_FOLIAGE_THORN_DENSITY`, as they look odd as thin as grass can be.
  `EDEN_NX2_DK_FOLIAGE_DENSITY` thins each stage's foliage placed ahead of time (its
  ProceduralPlacement files, as they are read) and the foliage placed while playing;
  `EDEN_NX2_DK_FOLIAGE_DISTANCE` brings every model's draw distance down to one line (under 100,
  the code's default for the models without one too). Performance and Experimental choose Low
  instead of Off, Quality and Safe High; the launchers set the same. A game's Foliage off box is
  read as Off.
- Read traps: a copy back at a fence no longer disarms the traps of its pages
  (`EDEN_NX2_TRAP_POP_DISARM=1` brings it back); a page read again faults once instead. The
  fence thread spent 0.15-0.25 s per 10 s on those page protection changes in Mario Kart World
  and Donkey Kong Bananza, and reads waited for copies back behind it. With it gone Bananza's
  destruction waits 0.07-0.17 s per 10 s instead of 0.3-0.4 s. The reactive stats line splits
  the copy back pops by part.
- Shader cache (Vulkan and OpenGL): a cache whose last record was cut off (the emulator crashed
  or was closed while appending a pipeline) keeps the records before it; before, the whole cache
  file was deleted and every pipeline was built again. A zero-filled tail no longer crashes the
  boot load, a record that fails to write is cut back off, and a compute record saved twice is
  built once.
- GPU thread: an equal semaphore acquire that memory does not meet yet suspends its channel at
  once instead of first waiting for the split's back to finish its queue
  (`EDEN_NX2_ACQUIRE_SUSPEND`). The back's release resumes it; other writes are checked after a
  drain, once per 1 ms while the back is idle and at most every 8 ms otherwise. In Donkey Kong
  Bananza this removed 80 to 90% of these waits and the deep dips when smashing gold; Mario Kart
  World is unchanged or slightly smoother. `=0` brings back the drain (Safe).
- Safe now turns off async read-back too (`EDEN_NX2_ASYNC_READBACK=0`), in the launcher and the
  in-app preset.
- `EDEN_NX2_WRITTEN_AGE`: two sets of recently written pages instead of three (2 MiB less). With
  `EDEN_NX2_REACTIVE_STATS=1`, a line every 600 frames counts aged out pages read without a wait
  and how many of them the GPU wrote again right after, the case the old check guarded against.
- GPU thread: a command list or macro parameter block on a page the GPU wrote waits for the
  split's back only if the GPU wrote that page in the last 600 to 1,200 frames
  (`EDEN_NX2_WRITTEN_AGE`); before, any page it ever wrote counted. In Donkey Kong Bananza, coming
  back to a world after others spent half of the GPU thread in these waits. `=0` brings back the
  old check (Safe).
- Fences: copies back of GPU-written buffer memory that alone would make a fence real wait for a
  later fence by default, as many fences as the game tolerates (`EDEN_NX2_RX_COALESCE`, now
  adaptive, every 30 frames): many reads that had to fetch data a fence held back halve the
  number, else it doubles (1 to 64), with read traps or reactive flushing only. Donkey Kong Bananza gained with
  a fixed 32 (2-3x fewer submissions) where Mario Kart World lost (its reads come right after its
  fences); the adaptive number serves both. `=<n>` keeps a fixed number, `=0` turns it off (Safe).
- Presets: **Performance** (the default again, for a first start too) keeps read traps on: with
  Bananza's foliage off they run it faster than off. **Balanced** is now **Quality**: Performance's
  settings with Bananza as the game makes it (foliage, reflections, very high shadows); a stored
  Balanced reads as Quality, a stored Performance gets read traps on. `start-balanced.bat` is now
  `start-quality.bat`, and `start-performance.bat` no longer sets `EDEN_NX2_READ_TRAPS=0`.
- Donkey Kong Bananza: a **Shadow quality** box in its Properties > Tuning, under Foliage off: Low,
  Medium, High and Very high cap the sun shadow's cascades at 1, 2, 3 and the game's own 4
  (`EDEN_NX2_DK_SHADOW_CASCADES=<1-3>`, `core/loader/nx2_dk_shadow.h`). Each cascade draws the
  shadow casters again.
- Donkey Kong Bananza: a **Dynamic reflections off** box (now Static reflections, below) in its
  Properties > Tuning turns the reflection cube map off (`EDEN_NX2_DK_REFLECTIONS_OFF=1`,
  `core/loader/nx2_dk_reflections.h`); each capture
  draws the scene again. `EDEN_NX2_DK_CUBEMAP_INTERVAL=<1-240>` sets the frames between captures
  by hand (the game's 8).
- Donkey Kong Bananza: Dynamic reflections off is now **Static reflections**: it keeps the
  reflection cube map and only stops its captures (one every 65535 frames), so shiny surfaces keep
  the capture they have. Turning the cube map off left it unbuilt while the game's
  drawing code still read it through a null pointer: about 300,000 `Unmapped Read` lines a session
  (`Read64 @ 0xd0`, `Read32 @ 0x18` and `0x1c`), from 40 to 100 s in. Both Bananza patches now log
  their state at load, the game's own included.
- Donkey Kong Bananza: Static reflections is now **Reflection updates**, a choice of how often the
  reflection cube map is captured again: Very low (every 240 frames), Low (32), Medium (16) and
  High (the game's 8), all through `EDEN_NX2_DK_CUBEMAP_INTERVAL`. Very low in Performance and
  Experimental, High in Quality and Safe. Each capture draws the scene again; the interval changes
  how fresh reflections are, not their detail. `EDEN_NX2_DK_REFLECTIONS_OFF` is gone: the interval
  does its job without a second patch path.
- Donkey Kong Bananza's presets: Performance and Experimental turn foliage off, set Very low
  reflection updates and Medium shadows; Quality and Safe leave the game's own. The launchers set the same.
- Buffer cache, `EDEN_NX2_ASYNC_READBACK` (on by default, `=0` turns it off; a port of Lichii's
  read-back): a guest CPU read of GPU-written buffer memory (a read trap, or reactive flushing)
  no longer has the GPU thread wait for the host GPU. It submits the download and goes on; the
  reading thread waits for that submission and writes the bytes to guest memory itself, keeping
  those of guest CPU writes not applied yet. With reactive flushing, pages the guest reads after
  each GPU write get their download recorded right behind the write (early downloads) and are no
  longer copied back at every fence; with read traps the fences' copies back serve them better
  (`EARLY_DOWNLOADS=1` turns them on there). Writes to guest memory from the GPU's side
  (semaphores, reports, engine copies) land the downloads under them first. `READER_LANDING`,
  `EARLY_DOWNLOADS`, `RX_READBACK` and `EARLY_SKIP_COPYBACK=0` turn the parts off; `=2` checks
  every read against the GPU's bytes at its point (slow). Vulkan only; cut c keeps the waiting
  flush. Donkey Kong Bananza with read traps: 30 to 40 fps in its heavy areas.
- Split GPU thread: an equal semaphore acquire goes on without draining the back when the last
  release sent to its word carries its value and the back has not run it yet, as greater-or-equal
  ones already do (`EDEN_NX2_ACQUIRE_NODRAIN`). About 80% of Donkey Kong Bananza's acquires are
  equal ones; an earlier version of this skip gave it 1-2 fps in heavy areas with read traps off.
  A compute launch sent after that release still drains it (its QMD may release the word).
  `EDEN_NX2_ACQUIRE_NODRAIN_EQUAL=0` drains them as before; start-safe.bat sets it.
- Buffer cache: a GPU-written range (each written storage binding, every draw) that the
  GPU-written range set already holds whole, with no subtract reaching it since, is no longer
  added to the set again (about 4% of the memory stage in Donkey Kong Bananza).
  `EDEN_NX2_ADD_MEMO=0` turns it off; start-safe.bat turns it off.
- Buffer cache: the GPU-written range set (about 20000 ranges in Donkey Kong Bananza, added to
  and subtracted from by every draw's written storage bindings and inline writes) is a bitmap by
  4 KiB page instead of a tree, so each change costs its pages instead of a tree walk (about 10%
  of the memory stage went to the tree). `EDEN_NX2_PAGE_RANGES=0` brings back the tree;
  start-safe.bat does.
- Split GPU thread, `EDEN_NX2_DMA_READ_PEEK=1` (with `EDEN_NX2_ACQUIRE_PEEK=1`; off by default):
  an MME DMA read goes on without draining the back when no write the front sent and the back
  has not run reaches its words, no work but draws is queued and the buffer cache holds no newer
  data. In Donkey Kong Bananza 55-84% of them go on without one, but the front then notes the
  methods that write memory or start work other than draws, which costs it about what the
  drains save, and every acquire a latch resumes drains first; neither game ran faster with it.
  `=2` drains and logs the reads the drain changed (none of 55,084 in Donkey Kong Bananza).

## Dozer 0.1.7 (`v0.1.7`)

- Frame generation (LSFG and Optical Flow) now runs while HDR output is active instead of turning off.
  LSFG takes its HDR mode on an scRGB swapchain (as lsfg-vk's); HDR10's PQ frames go through it
  like SDR ones. Not tried on an HDR display yet.
- Frame generation: switching between LSFG and Optical Flow during play rebuilds the chain for
  the new type, a missing Lossless.dll no longer keeps Optical Flow off afterwards, and Optical
  Flow no longer loads the LSFG shaders. From Lichii #1493.
- Status bar: an **FG** button next to the others. Click turns frame generation on and off,
  also during play; right click picks Optical Flow or LSFG. It shows the type and multiplier
  ("FG OPTICAL FLOW 2X", "AUTO" with a target frame rate), and "(IDLE)" while a game runs and
  no frames were generated in the last half second. The frames frame generation presents through
  are made at start for the most it can use and parked until needed, so turning it on during
  play gets the frames it needs instead of the count the game started with. From Lichii #537.
- Renamed to what they do (labels only; settings and configs keep their values): frame
  generation type "FSR 3" is now **Optical Flow Interpolation**, Eglantine's own optical-flow
  interpolation and not AMD's FSR 3; the window filter "AMD FidelityFX Super Resolution 3" is
  now **FSR 1, softer sharpening** (it runs FSR 1's EASU and RCAS at 0.8x sharpness), and the
  plain FSR filter is **FSR 1**. From Lichii.

## Dozer 0.1.6 (`v0.1.6`)

- Donkey Kong Bananza: a **Foliage off** box in its Properties > Tuning, under Dynamic frame rate
  (`EDEN_NX2_DK_FOLIAGE_OFF=1`). Its foliage settings files are changed as the RomFS is read (an
  in-memory mod layer, `core/loader/nx2_dk_foliage.h`): no dynamic placement, no draw distance, draw
  caps of 1. On in the Performance and Experimental presets and launchers, off in Balanced and Safe.
- Draw setup looks up a sampler or image view by index in the descriptor table, instead of hashing
  that index. Deleting an image no longer walks every channel's view ids in a release build.
- An ASTC texture's opacity scan uses a table of the 2048 block modes, instead of decoding each
  block's mode bits on the GPU thread.
- The GPU split's published and consumed counters sit on separate cache lines.
- A macro DMA read copies its words in one read.
- A draw or dispatch keeps room for 160 image views and 96 samplers without a heap allocation.
- Ported from Lichii build 341: fewer shader freezes. Switch 2 draws and compute dispatches no
  longer wait in full for a pipeline that is still compiling. They wait within 8 ms per frame in
  all (`EDEN_NX2_ASYNC_DRAW_WAIT_MS`; translation waits count too), then are skipped and catch up
  once the pipeline is built. A draw is skipped only when it is depth-tested and every color target
  it writes was drawn in an earlier frame (Mario Kart World bakes its terrain once with depth-tested
  draws), a dispatch only when everything it writes already holds GPU writes, images from an
  earlier frame (a skip leaves last frame's results, never garbage); other ones still wait.
  `EDEN_NX2_ASYNC_SKIP=0` waits in full as before, `=1` skips at once. The driver's pipeline cache
  is written to a temporary file and renamed over the old one, so a crash while saving keeps the
  previous cache.

- Switch 2 semaphore acquires that wait for a word to reach a value are checked without draining
  the GPU split first: a release still queued for the back decides them, else the word in memory
  does. A suspended acquire that is not met drains at most once per 1 ms. Equal and mask acquires,
  counter reports, words on GPU-written pages, High GPU accuracy and delayed fences still drain.
  The front also publishes early to a back that ran dry. `EDEN_NX2_ACQUIRE_NODRAIN=0` drains as
  before, `=2` drains anyway and logs where the word disagrees. Ported from Lichii.
- Mario Kart World: the water shader samples a ground-height map that is never bound; where both
  heights read zero its wave stays at zero, and real shallows and dry ground keep the game's own
  amplitudes. The water collision map is downloaded on the next fence instead of idling the GPU.
  From Lichii.
- macOS: `GPUDirtyMemoryManager` builds again (a `std::min` type mismatch).

- Ported from Lichii: CPU-side performance work. A guest core polls for interrupts in hardware for
  up to 100 us before it idles (`EDEN_NX2_IDLE_SPIN_US=0` blocks at once as before); the GPU
  thread is woken for suspended channels instead of polling them (`EDEN_NX2_PENDING_WAKE`) and the
  fencing thread only when it waits for fences. Guest reads and writes skip the texture cache on
  pages no image was registered on (`EDEN_NX2_TEX_PAGE_FILTER`); the buffer cache reuses a page
  table walk for shorter sizes, keeps pages of engine-written data tracked
  (`EDEN_NX2_ENGINE_WRITE_TRACKED`), changes page protection after dropping its lock
  (`EDEN_NX2_DEFER_PROTECT`), and deferred inline writes skip its lock off GPU-written pages
  (`EDEN_NX2_INLINE_NOLOCK`). Collected CPU writes are gathered only when a core collected one
  (`EDEN_NX2_GATHER_SKIP`). Windows `Protect` tries `VirtualProtect` without the placeholder lock
  first (`EDEN_NX2_PROTECT_NOLOCK`). The texture cache keeps images used in the last 150 frames
  until the budget runs short and evicts GPU-modified images only once the heap runs short
  (`EDEN_NX2_TC_KEEP_RECENT`, `EDEN_NX2_TC_MIN_AGE`). KeplerCompute's upload list no longer grows
  forever with native launches.

- Ported from Lichii: dynarmic JIT. RegAlloc tracks slots in bitmasks, which shortens JIT compile
  time; x86-64 code generation improvements for A64 (free registers for spills, folded address
  offsets, a smaller dispatch table, a return stack buffer, shared exit stubs, far code), on for
  every CPU accuracy but Paranoid; plain loads for LDAR, LDAPR and LDAXR and no barrier for DMB
  LD/ST on x86; no perf map lock or name per block without `PERF_BUILDID_DIR`; each processor's
  exclusive reservation has its own cache line. SM4E reads its S-box through a 64-bit address, so
  blocks with SM4E/SM4EKEY no longer fail to emit when the host image is above 4 GiB.

- Vulkan: a draw that samples a color image it also renders into (Donkey Kong Bananza's tutorial
  gamma draw, A2B10G10R10) samples a copy made before the draw, so the panel no longer shows
  garbage. Falls back to sampling the attachment when the copy gets no memory.

- `EDEN_NX2_VDEC_DUMP` also writes the full-size luma and the NV12 chroma plane.

## Dozer 0.1.5 (`v0.1.5`)

- One submission per real fence (EDEN_NX2_RX_ONE_SUBMIT) is now on in every game, not only
  Donkey Kong Bananza; `=0` turns it off, and start-safe.bat turns it off.

- Uniform buffers: a buffer bound to the same stage slot and range as the slot's last bind takes
  that bind's upload again without reading and comparing guest memory, while no write notice
  reached the range and nothing let the guest CPU change it since (a command submission, a
  semaphore or syncpoint, a write around the caches, a memory mapping). After Lichii's uniform
  keeps. `EDEN_NX2_UBO_KEEP=0` turns it off, `=2` compares anyway and logs any range a keep
  would have got wrong. A census line, "nx2 uniform census", counts uniform binds, constant
  buffer and inline writes per draw.

## Dozer 0.1.4 (`v0.1.4`)

- Mario Kart World: software 2D blits (a copy of CPU-written data that the GPU path does not take)
  read and write only the block rows they touch, copy whole GOBs between tiled surfaces of one
  format that differ only in block height, copy same-layout surfaces as they are and skip reading
  a destination they overwrite. Tiled copies of 1 MiB and up go to a worker thread, which queues up
  to 256 MiB of source snapshots; the memory manager makes reads, writes, flushes and unmaps of an
  overlapping GPU range wait for them (`EDEN_NX2_ASYNC_BLIT=0` keeps every copy on the GPU thread).
  Streamed course textures took 10-100 ms each on the GPU thread.

- Network: a joined room can act as the LAN for local wireless games: LDN joins wait for the
  host's reply, room datagrams go through `ProxySocket::Recv`, ZSTD room packets are decompressed
  with a size check, and bsd sockets are closed once and survive a concurrent close. Ported from
  Eglantine-Community/Eglantine#313; not tested here.

- Donkey Kong Bananza: `EDEN_NX2_RX_ONE_SUBMIT=1` is set for it by the Tuning settings and the
  launchers (start-safe.bat clears it). A real fence no longer submits a second, empty command
  buffer after its own: about half the game's submissions, no visible change in play.

- Split GPU thread front: an increasing run of 3D state methods goes to the front in one call
  instead of one call per word (`EDEN_NX2_FRONT_RUNS=0` turns it off).

- Buffer cache: the per-draw uniform, index, vertex and storage paths, buffer lookups and inline
  writes read the GPU fence setting once a frame instead of on every call, and a uniform bind whose stage slot already held the
  range with other bytes compares them once instead of twice.

- Opaque ASTC to BC1 (`EDEN_NX2_ASTC_BC1`) is now on by default only when the driver's memory
  budget is under 12 GiB. Finding the opaque images reads every block of each new ASTC image on the
  GPU thread: in Mario Kart World, ~180 ms of a frame that brought ~1100 new course textures. With
  more memory BC3 for all of them fits; `EDEN_NX2_ASTC_BC1=1` turns it on anyway, `=0` off.

- ASTC re-compressed on the GPU (BC1/BC3 with GPU decoding): the RGBA8 image each texture is
  decoded into, and its view per level, are now kept per shape and reused by the next texture of
  that shape instead of being made for every texture (freed after 300 frames unused). In Mario
  Kart World a burst of ~1100 new course textures took ~200 ms of uploads on the GPU thread in one
  frame, at ~0.18 ms each. Not measured yet.

## Dozer 0.1.3 (`v0.1.3`)

- Per-game tuning: a game's Properties window has a Tuning tab that shows the Tuning tab's preset
  and boxes as that game runs them. A setting changed for the game gets a cross that resets it to
  the global one. Donkey Kong Bananza starts with the Performance preset (read traps off) instead
  of the global one, shown as a changed preset that the cross resets to the global preset; other
  games use the global settings. Only the changes are kept, in `qt-config.ini` (`[AnkaGames]`). A
  game whose settings differ from the session's first game asks to restart, as before. The
  Bananza and Mario Kart World dynamic frame rate boxes move from the global tab to those games'
  own Tuning tabs (on by default, no cross); a game that had its box off keeps it off.

- Tuning: the first start's preset is now Balanced (read traps on, which Mario Kart World needs)
  instead of Performance. A `qt-config.ini` that already has a preset keeps it.

- Read traps: a guest read that hits one no longer takes its instruction off fastmem for good.
  Dynarmic sends that one read down the slow path and keeps the instruction on fastmem, so later
  reads of pages already flushed stay fast. An instruction that faults more than 1000 times in a
  second is still recompiled. `EDEN_NX2_TRAP_FASTMEM=0` brings back the old behaviour. The
  reactive stats line also counts the read fallbacks and the faults kept on fastmem.
  A buffer page's trap is also armed again by the next GPU write after each read
  (`EDEN_NX2_TRAP_REARM=0`: only the first). Before, the instructions that left fastmem flushed
  on their reads; without them, distant terrain in Bananza flickered on data the fences had not
  copied back yet.
  A copy back at a fence now disarms the traps of its pages (`EDEN_NX2_TRAP_POP_DISARM=0`: they
  stay armed until a read), so reads after it no longer fault for nothing, and a trapped read
  whose GPU writes are already in a committed copy back waits for it instead of a sync flush
  (`EDEN_NX2_COPYBACK_WAIT=0`: always the sync flush). Disarming re-protects pages in runs.

- Shader cache: a graphics pipeline key no longer includes the Vulkan driver id or version, so a
  driver update still uses the pipelines in `vulkan.bin` instead of building them all again during
  play. Older caches are read as they are; the driver words are cleared when a record is loaded, and
  a pipeline saved under two driver versions is built once. If the driver rejects the device static
  pipeline cache, that file is dropped and a new one is started.

## Dozer 0.1.2 (`v0.1.2`)

- AMD RDNA2 fixes: shader code the AMD drivers miscompile is avoided (read-before-write registers
  become zero, `EDEN_NX2_UNDEF_ZERO`; CAS loops, 64/128-bit storage accesses, fragment shuffles
  and geometry outputs worked around), large sparse images are backed normally on AMD and RADV so
  Mario Kart World's terrain is no longer dark (`EDEN_NX2_SPARSE_UNBACKED` overrides), and a few
  AMD-only Vulkan driver workarounds (memory overallocation, pipeline cache rebuild, full
  pipeline barriers) apply. Other GPUs keep their paths. Tested on an RX 6700 XT.

- Texture cache thresholds keep at least an eighth of the driver budget in reserve for the
  allocator's unused block space even before any is measured. In an 8-minute Mario Kart World run
  on a 16 GB card the memory peaked 0.4 GB under the budget with the measured value alone; the
  reserve keeps the peak 1.5-2 GB under it.

- Texture cache collector, to cut the hitches when a course changes (Mario Kart World): a
  GPU-modified image is only evicted at the critical line and at most one is downloaded (a full
  GPU wait) per pass; past the expected line, costly (ASTC) images unused for 600 frames
  (`EDEN_NX2_TC_STALE_COSTLY=<frames>`, 0 = off) go a few per frame instead of all at once at the
  critical line. A pass stops after 1.5 ms (`EDEN_NX2_TC_GC_BUDGET_US=<us>`, 0 = no limit; not
  applied once memory is 1 GiB over the critical line), spreading a burst over frames. The views,
  framebuffers and image tables of the deleted images are cleared once at the end of a pass
  instead of once per image, which was most of the time a pass took. Tested on Mario Kart World
  with a 16 GB card only.

## Dozer 0.1.1 (`v0.1.1`)

- Texture cache thresholds follow the allocator's unused block space as well as the driver
  budget, so `EDEN_NX2_TC_EXPECTED_MIB` and `EDEN_NX2_TC_CRITICAL_MIB` are no longer needed on a
  16 GB card to avoid the lag after about 12 minutes of Mario Kart World. The overrides still win.

- One readme: `README.md` is now the full manual (it was `README_DOZER.md`), replacing the upstream
  `README.md` and the shorter `.github/README.md` that GitHub showed as the front page. It names
  Mario Kart World as the second tuned game. The release zip, the launchers and the load-error
  message point to `README.md`.

- ASTC recompression now defaults to BC3 instead of Uncompressed. In Mario Kart World on a 16 GB
  card, uncompressed ASTC kept device memory at the collector's critical line (12.6-13.7 GiB),
  evicting and decoding textures again every few seconds; with BC3 the first race stays near
  9.5 GiB with no evictions (over a full grand prix the cache still fills up to its limit), and
  Donkey Kong Bananza stays at about 4.6 GiB with no evictions and looks the same to the
  maintainer. Only configs without a saved value change; set ASTC Recompression
  Method (advanced graphics settings) to Uncompressed for the best quality.

## Dozer 0.1.0 (`v0.1.0`)

- Mario Kart World dynamic frame rate (`MKW_DYN=1` / `EDEN_NX2_MKW_DYN=1`): its frame mode
  choice is patched in memory so the game picks 1 or 2 vblanks a frame from its real frame time,
  with presents paced to every vblank. After the Lichii fork's patch (zortos293/Lichii#1332),
  which also skips the game's own wait for the second vblank that kept it at 30 fps. Not
  measured on Dozer yet. Off in dozer-cli, on in the launchers and the Tuning tab. The Tuning
  tab's "Bananza only" group is now "Specific Games" (Donkey Kong Bananza and Mario Kart World
  dynamic frame rate): no preset changes them, Safe included, and Bananza's frame pacing box is
  gone (always set for Bananza).
- Native HDR output (Graphics > HDR output: Off, Auto (default), On; Vulkan only), ported from
  Lichii #1326. An HDR10 or scRGB swapchain while it is on; nx2:vi2 104/105 (HDR status, paper
  white) now answer SDR or HDR with the monitor's peak and SDR white instead of an empty success,
  and 10-bit and FP16 present images are shown. Anti-aliasing, post-processing, upscaling filters
  and frame generation are off while HDR is active. Not tried on an HDR display yet. See
  `docs/user/Graphics.md`.
- Tuning: the **Recommended** preset is renamed **Balanced** and **Fast** is renamed
  **Performance**; the launchers are now `start-balanced.bat` and `start-performance.bat`.
  Performance is the first start's preset. A `qt-config.ini` that never left the old default
  moves to Performance; a preset chosen by hand is kept.
- Reads **`.nx`** files (NX archives, the nxformat project of fab918): File > Load File, the game
  list and `dozer-cli.exe`. An archive holds a game with its updates and DLC, either as extracted
  trees (made from a NUP or a dump folder) or as decrypted NCAs (made from an NSP or XCI). The
  newest update in the archive is started, updates can be turned off per game like installed
  ones, and Dump RomFS works on it. From Lichii (zortos293 and Bruno; the reader in
  `externals/nxformat` is fab918's, MIT).
- **Convert to NX...** in the game list's menu (right-click a game): makes an `.nx` from an NSP or
  XCI (decrypted with your keys while it is read; updates and DLC of the same game in the folder
  can go in), from a `.nup`, or from a dump folder. **Manage NX Archive** on an `.nx` adds or
  removes an update or DLC and edits the title, publisher and icon. The original can be moved to
  the Recycle Bin at the end. This part uses the prebuilt nxformat 1.0.3 library, downloaded and
  hash-checked at configure time (`CMakeModules/NxFormat.cmake`); a build without it still reads
  `.nx`. From Lichii.
- Starting a `.nup` for the first time offers to convert it to NX (usually less stutter, the file
  may be slightly larger): Convert, Not Now, or Don't Ask Again (`suggestNxForNup` in
  `qt-config.ini`).
- NUP reading, from Lichii: compressed parts are decoded only as far as the game reads instead
  of whole on first use; DLC inside a `.nup` is found; an update installed in Dozer no longer
  replaces the program of a `.nup` (it carries its own); the name and icon come from the base
  when the update has none, the en-us name is preferred, and a file without a name shows its
  file name; a damaged `.zs` texture (no zstd header) is replaced by a neighbouring one with a
  warning in the log. Still read only.
- Rumble: HID command 214 (the Switch 2 titles' vibration, sent every frame) is forwarded to the
  controller through the existing vibration path; it was accepted and dropped. From the Selevet
  fork (`49e2ed7`); not tried with a controller yet.
- **Dozer** is a fork of Anka (EddizEge). The program, its window titles, dialogs, the About box and
  the build are renamed (`dozer.exe`, `dozer-cli.exe`, the launchers and the documents in
  `dist/dozer/`), with a new logo drawn by `dist/dozer/dozer_logo.py`: a D whose flat edge is a
  bulldozer blade. Anka's copyright and credit are kept in the About box and the readmes; the
  changelog below up to Anka 1.0.1 is Anka's history, which Dozer builds on.
- The settings tab called *Anka* (Emulation > Configure...) is now called *Tuning*, and its
  dialogs no longer carry the name. The settings, presets and the `[Anka]` group of
  `qt-config.ini` are unchanged, so an existing configuration keeps working.
- Tuning: a **Read traps** box at the top of All games (on leaves `EDEN_NX2_READ_TRAPS` unset,
  off sets `0`). Foliage is rendered with it on, at a performance cost, and is not rendered when
  it and Reactive Flushing are off. **Fast** is the fastest settings, with that box and Reactive
  Flushing off (`start-fast.bat`). **Recommended + Reactive Flushing** is renamed **Experimental**:
  Reactive Flushing instead of read traps. Recommended still ticks the box. Unticking it moves
  the preset to Custom. A config saved before this box keeps its preset.

## Anka 1.0.1 (`anka-v1.0.1`)

- Reads **`.nup`** files (NUP, the "Unencrypted (Archival) Package" of the Eglantine nx2 project):
  File > Load File, the game list (name, icon, version) and the launchers' `Games` folder;
  `anka-cli.exe` opens a `.nup` path too. Read only: Anka does not make, edit or extract NUP
  files. Only use NUP files made from your own dumps.
- The NUP code comes from upstream Eglantine nx2 and keeps its authors in git: a55uka (the
  container, the loader, the version in the game list), Sssnowyyy (large zstd parts decompressed
  once, table bounds and directory cycles), Mcm190 (the platform from the update's ExeFS),
  SavageCore (loader review), Dr. Sergio and Frizti (the decompression cache,
  `EDEN_NUP_CACHE_MIB`, LayeredFS mods for NUP titles), 999sian (the program id of a `.nup`
  started directly is known before boot; per-game settings are no longer replaced by the global
  ones when the settings file is read again during the controller setup). Not taken from that
  work: the NUP packer and editor, the extraction, and 999sian's pipeline cache changes.
- A Donkey Kong Bananza `.nup` gets Anka's settings for that game like any other format (the Anka
  tab, the dynamic frame rate, per-game settings).

## Anka 1.0.0 (`anka-v1.0.0`)

Base: PokeDinner-Eglantine 2.0.0. Programs: `anka.exe` (the Qt menu program) and `anka-cli.exe`
(the SDL program without menus), both built with LTO and profile-guided optimization. Measured
in Donkey Kong Bananza on one PC. About 400 commits, made between 31 October and
6 November 2026 (modified by the Anka maintainer; see `NOTICE_ANKA.txt` in the release zips).

### The name

- The emulator is now called **Anka** ("Anka by EddizEge"): a Nintendo Switch 2 emulator for
  Windows, focused on performance. Anka is the Zümrüdüanka of Turkish myth, the phoenix that rises
  from its ashes: an emulator born from the ashes of yuzu.
- Built on Eden, Eglantine (the PokeDinner fork by Franseven), yuzu and Sudachi; their copyrights
  and credits are kept. It is not an official release of those projects and is not affiliated
  with Nintendo. Upstream names, copyrights and licenses are unchanged.
- Repository: https://github.com/EddizEge/Anka (branch `anka`, tag `anka-v1.0.0`).
- A logo of its own: a phoenix rising, with flame wings and a flame crest, gold, orange and red
  on a dark warm tile. `dist/dozer.ico` is the program and window icon (16-256 px),
  `dist/qt_themes/default/icons/256x256/dozer.png` the About image and `dist/dozer.bmp` anka-cli's
  window icon; all three are made by `dist/dozer/dozer_logo.py`.
- Window titles: "Anka by EddizEge" (in a game: "Anka by EddizEge | <game> | <version> |
  <GPU>"; anka-cli: "Anka by EddizEge | <branch>-<desc>"). The About dialog says "Anka is an
  open-source Nintendo Switch 2 emulator for Windows, focused on performance.", links Source
  Code, Report a problem and License to github.com/EddizEge/Anka, has a copyright, no-warranty
  and GPLv3 line and the trademark line, and at the bottom "Built on Eden and Eglantine
  (Franseven). Not an official release of those projects; please report Anka problems on its
  GitHub page, not to them." The log line is "Anka settings for <title id> ...".

### The menu program

- `anka.exe`: 2.0.0's Qt front end built from this tree against Qt 6.8.3 (the version 2.0.0
  ships).
- A standalone install: `Anka-1.0.0-win64.zip` is unzipped into a new, empty folder and runs on
  its own. It holds `anka.exe`, `anka-cli.exe`, the Qt 6.8.3 DLLs and plugins they need, the
  Visual C++ runtime DLLs, the launchers and an empty `user\` folder, so Anka starts in portable
  mode and keeps its settings, keys, firmware, saves, caches and log in that folder (not in
  `%APPDATA%\eden`, not in another install). Coming from PokeDinner-Eglantine 2.0.0: copy your
  user folder next to `anka.exe`. Do not unzip Anka into a 2.0.0 folder: its Qt DLLs would
  replace 2.0.0's.
- An **Anka** tab in Emulation > Configure...: the switches of `start-recommended.bat` as eight
  settings in two groups. All games: split GPU thread, acquire peek, the same-value filter in
  the macro JIT, the lean front macro path, timed frame generation, the FPS overlay in
  RivaTuner. Donkey Kong Bananza only (off in other games): the dynamic frame rate and the
  frame pacing. They are kept in a new `[Anka]` group of `qt-config.ini`.
- A **Preset** box at the top of the tab, with a line under it about the choice:
  - Recommended: all eight on, Reactive Flushing (Graphics > Advanced) off: the measured setup
    (with GPU Mode Fast, the default),
    the same as `start-recommended.bat`. On Anka's first start (no `[Anka]` group yet) it is
    chosen and Reactive Flushing is turned off in `qt-config.ini`. Choosing it later turns
    Reactive Flushing off too.
  - Recommended + Reactive Flushing: all eight on, Reactive Flushing and barrier feedback loops
    on (Graphics > Advanced; Reactive Flushing needs it) and `EDEN_NX2_RX_RT_FIT=3`.
    Experimental: on our PC about 7% slower at the game's opening and about 15% faster in open
    areas. The same as `start-reactive-experimental.bat`.
  - Safe: all eight off, Frame generation off, and the GPU shortcuts Anka keeps on by default
    off too (`EDEN_NX2_LIGHT_DRAW=0` and the rest of `start-safe.bat`'s list of 61), in every
    game. Other graphics settings such as Reactive Flushing stay as they are; Anka's fixes and
    its changes without a switch stay in.
  - Custom: chosen by itself when a box is changed by hand.

  Recommended was measured in Donkey Kong Bananza only. If another game shows image or speed
  problems, try Safe first and report it with the game's name.
- A **Frame generation** box in the tab: Off (the default), 2x, Dynamic. Off turns frame
  generation off. 2x is FSR3 with one generated frame per real frame (fixed); on a 60 Hz screen
  it holds the game at 30 fps. Dynamic is FSR3 with a 120 fps target, capped at the screen's
  refresh rate when it is known; it steps between 1x and 4x only while the screen can show the
  extra frames and the game's own frame rate holds (a step that lowers the game's frame rate by
  more than 8% is undone). Another setup made in the Graphics tab (LSFG, another multiplier or
  target) shows as "Other (Graphics tab)" and is left as it is. Generated frames need a screen
  faster than the game's frame rate; on a 60 Hz screen they only help below 30 fps. The presets
  do not change it, except Safe, which sets it to Off. It writes the Graphics tab's frame
  generation settings (Enable Frame Generation, type FSR3, multiplier / target frame rate).
- Reactive Flushing (changed through a preset) and Frame generation are graphics settings that
  cannot change in a running game: changed while a game runs, Anka keeps them and applies them
  when you press Restart Now, or when the game stops if you chose Later (the tab says so).
- The program sets the switches in its environment before the first game of a session starts;
  the Bananza ones only for Bananza (title id `040074A01BF12000`, the one the dynamic frame rate
  patch checks). A switch set outside the program (the environment, a `.bat` of your own that
  starts `anka.exe`, or `nx2_switches.txt` next to the program or in `%APPDATA%\eden`) wins and
  is never changed. A box whose switches are all set outside is greyed out; one with some of
  them set outside sets the rest; the tooltip names them with their values.
- Automatic restart: the switches are read once per session, and settings take effect at the
  first game started. Changing them with OK or Apply after a game was started asks "Restart
  Anka now to apply?" (Restart Now / Later). Restart Now closes Anka and opens it again with
  the running game (unsaved game progress is lost), or with the same command line when no game
  is running. Before the first game nothing is asked. Starting a game that needs other
  switches than the session's first game (Bananza after another game, or the other way round)
  asks Restart (opens again with that game) / Start Anyway / Cancel.
- Known limits: a game started from the Home Menu applet runs with the session's settings (no
  question); Restart starts the game normally (its per-game settings, its first program). The
  menu program was not measured: every number is from the program without menus.
- The RTSS on-screen display (`OSD`) works in the menu program too (the writer moved from the
  SDL program to `frontend_common`).
- GPU Mode (GPU accuracy) starts at **Fast** (Low), as in newer Eden versions (2.0.0 started at
  Accurate, High, on desktop); our measurements used Fast. If a game shows image errors, set
  Graphics > Advanced > GPU Mode to Accurate for that game (its Properties) or globally.
- Fix: the Graphics tab saved *Enable Frame Generation* as off when the checkbox of one of
  frame generation's sub-settings (Queue Target, for example) was unchecked; now only *Enable
  Frame Generation* decides, in the global and the per-game settings.
- Fix: after Restart Now the new Anka waits for the old one to close, so the new session writes
  its log (`log\eden_log.txt`) again.

### Donkey Kong Bananza terrain and the GPU command stream

- NVN's indexed indirect draw records are drawn on the host GPU (`vkCmdDrawIndexedIndirect`)
  instead of being read back on the CPU each frame (`HLE_INDIRECT`, on).
- Consecutive terrain indirect draws merge into one multi-draw on the split back
  (`INDIRECT_BATCH`, on; `=0` is one host draw per call);
  the indirect draw reset's uploads are batched, sorted and written in
  runs (`RESET_BATCH`, `RESET_SORT`, `RESET_RUNS`, `RESET_LAST`, on).
- GPU-written macro parameters are flushed with the 256 KiB window around them, and no second
  drain follows a flush check (`PBFLUSH_WINDOW_KIB`).
- Macro parameters are executed without a second FIFO copy (snowstormxd, picked from upstream).
- The `max(x, -x)` fold for NVIDIA also covers predicate masks merged by predicated moves
  (ZendNevs): NVIDIA's compiler miscompiles that form into a device loss, which Bananza's shaders
  reached a few minutes into a run. Draw-parameter constant buffer reads outside vertex shaders are
  left alone.
- The software 2D blit untiles and tiles with the Switch 2 GOB order (`BLIT_NATIVE_TILING`, Orchid
  `6a1bd310`, from MFS-code/Eglantine-steamdeck): small mip-chain copies came out as a weave of
  misplaced 4x4 blocks, the cause of the stripes on far, minified terrain.
- A present image is cropped to the rectangle the game sets in the present request (words 6 to
  8), as in the Selevet and ZendNevs forks: Bananza handheld draws into part of a larger image,
  and the whole image showed stale tiles around the frame. Mario Kart World's fixed crop is
  kept for presents without one.

### Split GPU thread

- The back can run as a pipeline of stages (`BACK_STAGES=1`, `BACK_CUTS=a`, off by default): the
  engines on stage A, memory and recording on BC, with register replicas, rings and a join
  protocol. A three-stage cut (`BACK_CUTS=c`) is in as an experiment, not for play.
- Macro writes travel as one ring entry (`WRITE_BATCH`), batch entries run in the engine's own
  loop (`BATCH_DIRECT`), constant buffer data words are written in runs (`CB_RUNS`); the GPU tick
  skips its lock when nothing is pending (`TICK_SKIP`). All on.
- Front: a semaphore acquire that memory already meets no longer drains the back
  (`ACQUIRE_PEEK=1`, opt-in); the macro JIT drops state writes that change nothing and the front
  macro calls are leaner (`JIT_SAME=1`, `FRONT_MACRO_LEAN=1`, opt-in).
- Optional physical cores of their own for the back and the front (`BACK_CPU`, off).

### Per-draw work on the GPU thread (on by default; `=0` turns each off)

- Light draws: draws that change only buffer addresses, uniforms or storage buffers set up only
  what changed (`LIGHT_DRAW`, `LIGHT_UNIFORM`, `LIGHT_UNIFORM_VALUES`, `LIGHT_STORAGE`,
  `UNIFORM_SYNC_SKIP`, `STORAGE_KEEP`, `LIGHT_SYNC_SKIP`).
- Buffers: uniform buffers reused by content and by stage slot (`UBO_REUSE`, `UBO_DIRECT`,
  `UBO_STAGE`, `UBO_BIND_SKIP`), remembered storage buffer bindings (`SSBO_MEMO`, `SSBO_FAST`),
  synchronizations that would find nothing skipped and remembered (`SYNC_SKIP`, `SYNC_EXACT`,
  `SYNC_MEMO`, `SYNC_SETS`), cheaper vertex and index buffer updates (`VERTEX_SKIP`,
  `VERTEX_FAST`, `VERTEX_CLEAN`, `INDEX_SKIP`, `LAYOUT_MEMO`), GPU-written pages marked a word at
  a time and answered from a summary (`MARK_WORDS`, `GPU_WRITTEN_FILTER`).
- Memory and caches: constant buffer writes of bytes memory already holds skipped
  (`SAME_SKIP`), small guest writes through remembered page pointers (`SMALL_WRITE`), cheaper
  invalidations, range sets, slot vectors, LRU touches, usage trackers, query and shader lookups
  (`INVAL_HULL`, `INVAL_SKIP`, `RANGE_SKIP`, `SLOT_SKIP`, `TOUCH_SKIP`, `TEX_TOUCH_SKIP`,
  `ALIAS_LAZY`, `USAGE_SKIP`, `USAGE_RESET_SKIP`, `QUERY_BOUNDS`, `SHADER_BOUNDS`,
  `DIRTY_THUNK_SKIP`, `DESC_XLAT`).
- Descriptors and pipelines: image descriptors reused when a stage draws with the same views
  (`DESC_REUSE`, `DESC_HULL`, `DESC_SECONDARY`), pipeline keys compared hashes first
  (`KEY_CMP`), the Vulkan worker woken less often (`NOTIFY_LAZY`).
- The kernel's priority queue finds the first set priority with one instruction
  (`FAST_PRIORITY_SCAN`). Per-draw switches are read once into atomics.

### Frame pacing (Donkey Kong Bananza; all opt-in)

- vi2 present diagnostics, a present interval taken from the game's request
  (`PRESENT_INTERVAL_WORD=12:16:4`: the game's own 60/30/20 fps choice at the right speed),
  a fixed interval, a 60 Hz vblank grid, presents paced by the request's refresh rate
  (`PRESENT_INTERVAL`, `VBLANK_GRID`, `PRESENT_RATE`).
- A controller that steers the game's 60/30/20 fps mode by holding presents (`MODE_PACE=1`, and
  v2.1 with `MODE_PACE=2`), with tuning knobs, a spin before each wake (`PACE_SPIN_US`) and
  sleeps in the guest kernel (`PACE_GUEST_SLEEP`). An earlier governor through the GPU timer
  (`MODE_GOV`), a busy-time GPU clock and a GPU timer divisor (`GPU_BUSY_CLOCK`,
  `GPU_TICK_DIV`).
- vi2 experiments for the VRR path: reply tables, kind events, notifications, VRR vsync events
  (`VI2_*`, `VRR_VSYNC`).

### Donkey Kong Bananza dynamic frame rate (DK-DYN, opt-in)

- `DK_DYN=1`: a port of the ZendNevs fork's `dk_dynamic_fps` patch (v2.0.5). While the game's
  main module loads, its frame rate controller is patched in memory to run anywhere from 40 to
  60 fps with the clock stepped by the real frame time. vi2 then reports VRR support and paces
  presents to every vblank (`PACE_ONE`). The check words are read inside the text segment only.
- `DK_DYN_MIN_FPS=<1-60>` moves the controller's 40 fps limit.

### Frame generation

- The built-in optical flow frame is interpolated between two real frames; its motion image
  stays in `GENERAL` layout and its center term is blended forward.
- `FG_TIMED=1`: FSR3 generated frames are blended for the time they are shown (the display
  refresh asked from Windows, or `FG_REFRESH_HZ`); `FG_DIAG` logs the timing.
- float16 stays on for Ampere and newer when frame generation starts with LSFG.
- The frame counters count the images sent to the screen, generated ones included.

### Reactive flushing (all off by default)

For `use_reactive_flushing=true`; none of these was measured with frame generation (README,
"Reactive flushing").

- `RX_RT_FIT=1`: a render target lookup takes the narrower image with the target's memory when
  the guest's surface clip is exactly that image (Bananza's opening renders into a 2112x1179
  target and samples the same memory as a 2095x1179 texture: one image instead of a whole copy
  per draw); a color feedback loop ends the render pass first (`barrier_feedback_loops=true`).
  `=2` (diagnostic) leaves the barrier out.
- `RX_RT_FIT=3` (experimental; the reactive launcher's setting): as `=1`, but the feedback barrier
  is recorded inside the render pass (color attachment writes before fragment shader reads, by
  region), so the render pass and the light draw path go on; a depth feedback loop still ends
  it, and render targets are looked up again only when the surface clip changes. Measured on 5
  November: +16% at Bananza's opening against `=1`, the same in the open area. Its image has not
  been checked by eye yet.
- Experiments without a measured gain: `FLUSH_FIRST_READ` (a buffer page the GPU wrote is
  flushed at the guest's first CPU read), `READ_LATCH_AGE` (what CPU reads latched is dropped
  after that many frames unread), `RX_ONE_SUBMIT` (no empty second submission after a fence's
  own), `RX_COALESCE` (buffer copy backs ride along with fences made anyway), `RX_PITCH_FORCED`
  (pitch linear images stay downloaded at every bind).
- `RX_MASKED_TARGETS`: a draw marks only the targets its masks let it write. Known defect (a
  texture blit ignores the mask): do not turn it on.
- Diagnostics: `REACTIVE_STATS` (counters and a log line about every 10 s; with `RX_RT_FIT=3`
  also draws and in-pass barriers), `RX_NO_COPYBACK`, `RX_NO_RT_LATCH`, `RX_COALESCE_LOOSE`
  (with `RX_COALESCE`, copy backs skip fences made only for queued work; it weakens reactive
  flushing's ordering and only measures what the extra submissions cost).

### On-screen display

- `OSD=1` (anka-cli and the menu program, on Windows): game FPS, display FPS with frame
  generation's multiplier, and the game's speed in RivaTuner Statistics Server's on-screen
  display every 0.5 s; the slot is emptied on every exit.

### Shaders and accuracy

- Ampere: a BRA whose offset field has flag value 1 is lowered as a plain branch (`BRA_FLAG`):
  Bananza's fragment effect shaders had one, which got the program rejected and its draws
  skipped; HSETP2 with a register operand is lowered (`HSETP2_REG`); TXD with any channel mask;
  FRND with a constant buffer source (Takoroka); Bananza's shifted QMD layout accepted.
- HMMA: emulated by default instead of rejecting the program, f32 accumulation rounded every
  eight products, FP16 texture results packed with c0 in the low half (Franseven, picked from
  2.5.0); programs that use R240-R245 stay rejected, and a stand-in keeps a program whose
  pipeline fails to build; pipeline cache versions bumped for the new lowering.
- A stand-in for Bananza's tensor-core upscalers, found by size (`UPSCALE_*`).
- Register write history is opt-in in release builds (snowstormxd; `3D_HISTORY`).
- The core index of rasterizer downloads is clamped; invalid sampler and image view indices are
  logged at trace level; a failed GPU wait is logged before it ends the process.
- Video decoder: end of stream is marked only on a picture of the last input; post-stream
  release fences stay pending (Javier; `VDEC_EOS_RELEASE_NOW` releases them at once).

### Picked from upstream and other forks (authors kept)

| Commit | Author | Change |
|---|---|---|
| `4f9a1ab394` | gabrielskaminski | shader_recompiler: include all components in IsGeneric upper bound |
| `9e3d502eb3` | Dee1 | audio_core: unregister audio in/out managers before they are destroyed |
| `e2ca5fa32a` | Dee1 | audio_core: keep audio in/out managers alive while their sessions are open |
| `f298aa60e0` | Franseven | shader: pack FP16 texture results with c0 in the low half |
| `1ebe930a83` | Franseven | ampere: emulate HMMA by default instead of rejecting the program |
| `85baca0639` | Franseven | shader: accumulate HMMA.1688/.16816 in f32, round every eight products |
| `ee1299f1f9` | snowstormxd | gpu: make register-write history opt-in in release builds |
| `c1d93d0599` | snowstormxd | macro: execute native parameters without a second FIFO copy |
| `97f91db69d` | Takoroka | nx2: lower FRND with a constant buffer source |
| `d662cb3eae` | Franz | Prevent Memory Block ID Overflow and Validate Page Contiguity |
| `b0b61d1ef2` | Duck912 | video_core: read the framebuffer before recording the upscaled-output blit |
| `ac206cde3c` | rdenno | vk_texture_cache: give framebuffers the fewest layers of their attachments |
| `bfad43bba1` | rdenno | texture_cache: look up X8Z24 with UNORM, UINT, UNORM, UNORM components |
| `0285c681f6` | ZnOw01 | video_core: bound-check macro position writes |
| `02dc13a51c` | Javier (Xenon-Hacks) | nx2: video decoder: keep post-stream release fences pending |
| `3be4fca0e0` | Zoe L. | fix: avoid variable shadowing |

Ideas ported from other forks, credited in the code: Selevet (`SLOT_SKIP`, `USAGE_RESET_SKIP`,
`ASYNC_SKIP`), elBart0 (`UBO_BIND_SKIP`, `KEY_CMP`), Duck912 / moceure's eden-nx2-android
(`INLINE_FIX` and others), ZendNevs (`DK_DYN`, `PACE_ONE`).

### Diagnostics and tools (logging only)

- `EDEN_NX2_GPU_PROFILE` zones and counters for the split thread, its front and the back
  stages; `MODE_DIAG`, `PRESENT_DIAG`, `VI2_DIAG`, `HID_DIAG`, `INDIRECT_DIAG`, `FG_DIAG`,
  `VDEC_TRACE`, `EDEN_NX2_IPC_TRACE` (service request backtraces), root table diagnostics.
- anka-cli: a timed key script on a virtual gamepad and an automatic exit for unattended
  measuring (`AUTO_INPUT_FILE`, `AUTO_EXIT`).
- Unit tests for the new logic, the settings tab's presets included (`src/tests/`).

### Build

- `/QIntel-jcc-erratum` is a build option (`YUZU_MSVC_JCC_ERRATUM`).
- Release programs built with link-time code generation and profile-guided optimization, the
  menu program with anka-cli's profile (`BUILDING_DOZER.md`); the menu program against Qt 6.8.3,
  whose DLLs and plugins the program zip carries.

### Not in this release

- Measurements of the menu program (`anka.exe`): every number is from the program without
  menus (then called eden-cli, now `anka-cli.exe`).
- A reactive flushing launcher that is checked: `start-reactive-experimental.bat`
  (`RX_RT_FIT=3`) is the second choice next to the recommended one, experimental until it is
  measured with frame generation and its image is checked.
- The "M" stage of the split GPU thread work.
- Zelda support and per-game presets: planned for the next release (no date). From now on every
  update goes into one emulator, Anka.

### Documentation

- `NX2_NOTES.md` and `NX2_GPU_THREAD_SPLIT.md`: what was tried, measured and why.
- `nx2_switches_DOZER.txt` (in the source `dist/nx2_switches.txt`): every switch with its default.
- `README_DOZER.md`, this file, `BUILDING_DOZER.md`, the launchers in `dist/dozer/`. The release
  texts are in English only.
- Launchers (`start-recommended.bat`, `start-reactive-experimental.bat`, `start-safe.bat`;
  their messages start with `[Anka]`): they find the game in the `Games` folder next to them
  (asking which one when there are several), and on the first start make
  `user\config\sdl2-config.ini` as a copy of `anka.exe`'s `qt-config.ini` (the recommended one
  turns reactive flushing off in that copy; the reactive one makes its own
  `sdl2-config-reactive.ini`). An existing `sdl2-config.ini` is never changed. The edits are made
  by `anka-config.ps1`, a small, readable PowerShell script next to them.
