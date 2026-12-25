# Building Dozer

Dozer has two programs, built from the same build folder: the menu program `dozer` (CMake target
`yuzu`, Qt) and the program without menus `dozer-cli` (target `yuzu-cmd`, SDL).

Releases are built by GitHub Actions
([`release-binaries.yml`](.github/workflows/release-binaries.yml)), on every platform with Clang and
link-time optimization (ThinLTO). That workflow is the reference: if this file and the workflow
differ, the workflow is right. Eden's general build documentation is in `docs/`; it describes Eden,
not Dozer's releases.

You can also let GitHub build for you. In this repository and in a fork with Actions enabled, every
push builds Windows. A push to `main`, or a manual run with "all_platforms" ticked, also builds Linux
and macOS. The programs are in the run's artifacts for 7 days.

## Third-party libraries

This source tree does not contain all of its dependencies. At configure time CMake's CPM
(`CMakeModules/`, `cpmfile.json`) downloads them from the repositories and versions pinned in
`cpmfile.json`. Source packages are checked against the hashes pinned in `cpmfile.json`; the
CI prebuilts (ffmpeg, openssl, sdl3, sirit; `"ci": true`) have no pinned hash, CPM checks
them against the `.sha512sum` file published next to each archive. `-DCPM_SOURCE_CACHE=<dir>` keeps
the downloads in one folder. The Windows build uses these (name: version; `cpmfile.json` is
the current list):

boost 1.92.0, cubeb fa02160712, enet v1.3.18, ffmpeg (prebuilt, crueter-ci
9.0.2-1790726865-946fcce07b), fmt 12.1.0, frozen 61dce5ae18, gamemode ce6fe122f3 (Linux only, not linked on Windows), httplib
v0.46.0, libusb v1.0.29, lz4 ebb370ca83, nlohmann_json v3.12.0, nx_tzdb, openssl (prebuilt,
crueter-ci 4.0.1-1788234794-b64f68a94e: a development snapshot, the library reports
`OpenSSL 4.1.0-dev`), opus a3f0ec02b3, reshade v6.8.0, sdl3 (prebuilt,
crueter-ci 3.4.14-1788231389-147a8ee32d), simpleini v4.25, sirit (prebuilt, v1.0.7),
spirv-headers vulkan-sdk-1.4.341.0, Vulkan-Headers v1.4.345, VulkanMemoryAllocator v3.3.0,
Vulkan-Utility-Libraries v1.4.345, xbyak v7.40.1, zbic 11b08f2712, zlib v1.3.2, zstd 33618c8,
and for the menu program QuaZip 2e95c9001b (`quazip-qt6`, built from source, LGPL-2.1 with a
static linking exception).

### Qt (menu program)

The menu program is built against the official shared **Qt 6.8.3** with the `qtcharts` module: on
Windows `win64_msvc2022_64`, on Linux `linux_gcc_64`, on macOS `clang_64`. Get it from the Qt online
installer or with [aqtinstall](https://github.com/miurahr/aqtinstall), and point CMake at it with
`-DYUZU_USE_BUNDLED_QT=OFF -DCMAKE_PREFIX_PATH=<Qt>`. When you switch an existing build folder from
one Qt to another, configure with `-U 'Qt6*' -U 'QT_*'` and delete the `*_autogen` folders, so moc
runs again.

### Prebuilt packages

The prebuilt packages come from the CI repositories named in `cpmfile.json` (`crueter-ci/...`,
`eden-emulator/sirit`), which build them from the upstream sources of those projects (the commit is
the last part of the ffmpeg, openssl and sdl3 versions above). Other components are in the tree:
`externals/` and `src/dynarmic`. Their licenses are in `LICENSES/` and in their own folders.

On Windows FFmpeg (LGPL-2.1-or-later) is linked statically. The prebuilt package is FFmpeg 9.0.2,
commit 946fcce07b6dcd0331c8cc609192aeff5e1924f8, with Eden's `0001-steamdeck.patch` applied (it
comments out the use of `VK_KHR_internally_synchronized_queues` in `libavutil/hwcontext_vulkan.c`
and `libavutil/vulkan.c`), configured and built by `tools/configure.sh` / `tools/package.sh` of
`crueter-ci/FFmpeg` at adbaa353e2 (release tag `9.0.2-1790726865-946fcce07b`). `configure.sh`
downloads and applies the patch itself. To link the program with a modified FFmpeg, build it the same
way, put its `include/` and `lib/` in place of the prebuilt package's in the CPM cache
(`<CPM_SOURCE_CACHE>/ffmpeg/9.0.2-1790726865-946fcce07b-windows-amd64/`), and build as below. (Not
tried; `-DYUZU_USE_BUNDLED_FFMPEG=OFF` is the build system's own path for another FFmpeg.)

### glslang

The shaders need `glslangValidator` (Khronos glslang) on the `PATH`, or its path in
`-DGLSLANGVALIDATOR=`. On Windows the workflow takes it from the Vulkan SDK
(`tools/windows/install-vulkan-sdk.ps1`), on Linux and macOS from the package manager.

## Configure and build

CMake 3.31 or later and Ninja are needed. The commands below are the workflow's, without its compiler
cache (sccache).

### Windows (x86-64)

You need the Visual Studio 2022 Build Tools (headers, libraries and Windows SDK) and LLVM 22.1.8
(compiler, linker and archiver). From Git Bash started inside a Visual Studio 2022 x64 Developer
shell:

```sh
export MSYS_NO_PATHCONV=1   # keeps Git Bash from rewriting the /OPT flags as paths
llvm="<LLVM>/bin"
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_C_COMPILER=$llvm/clang-cl.exe" \
  "-DCMAKE_CXX_COMPILER=$llvm/clang-cl.exe" \
  "-DCMAKE_LINKER=$llvm/lld-link.exe" \
  "-DCMAKE_AR=$llvm/llvm-lib.exe" \
  "-DCMAKE_C_FLAGS=-DWIN32 -D_WINDOWS -DNOMINMAX -w" \
  "-DCMAKE_CXX_FLAGS=-EHsc -DWIN32 -D_WINDOWS -DNOMINMAX -w" \
  "-DCMAKE_EXE_LINKER_FLAGS=/DEBUG /OPT:REF /OPT:ICF" \
  "-DDOZER_SRC_COMPILE_OPTIONS=-flto=thin -GS- -gline-tables-only" \
  -DBUILD_TESTING=OFF -DYUZU_TESTS=OFF -DYUZU_CMD=ON \
  -DYUZU_ROOM=OFF -DYUZU_ROOM_STANDALONE=OFF \
  -DYUZU_USE_BUNDLED_QT=OFF "-DCMAKE_PREFIX_PATH=<Qt>" -DYUZU_USE_BUNDLED_SDL3=ON \
  -DENABLE_UPDATE_CHECKER=ON -DUSE_DISCORD_PRESENCE=OFF
cmake --build build/release --target yuzu yuzu-cmd --parallel
```

This gives `build/release/bin/dozer.exe` and `dozer-cli.exe`. `DOZER_SRC_COMPILE_OPTIONS` applies to
`src/` only, so the third-party libraries are not built for link-time optimization. A full build uses
every core and a lot of memory: put a number after `--parallel` to limit it.

### Linux (x86-64)

The workflow builds on Ubuntu 24.04 with LLVM 22 from apt.llvm.org. The packages it installs are in
its "Install Linux dependencies" step.

```sh
LLVM_BIN=/usr/lib/llvm-22/bin
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$LLVM_BIN/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++" \
  -DCMAKE_AR="$LLVM_BIN/llvm-ar" \
  -DCMAKE_RANLIB="$LLVM_BIN/llvm-ranlib" \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld -flto=thin" \
  -DDOZER_SRC_COMPILE_OPTIONS=-flto=thin \
  -DBUILD_TESTING=OFF -DYUZU_TESTS=OFF -DYUZU_CMD=ON \
  -DYUZU_ROOM=OFF -DYUZU_ROOM_STANDALONE=OFF \
  -DYUZU_USE_BUNDLED_QT=OFF -DCMAKE_PREFIX_PATH=<Qt> -DYUZU_USE_BUNDLED_SDL3=ON \
  -DVulkanHeaders_FORCE_BUNDLED=ON -DVulkanUtilityLibraries_FORCE_BUNDLED=ON \
  -DENABLE_UPDATE_CHECKER=ON -DUSE_DISCORD_PRESENCE=OFF
cmake --build build/release --target yuzu yuzu-cmd --parallel
```

The programs are `build/release/bin/dozer` and `dozer-cli`. The workflow packs both into one AppImage
with linuxdeploy; it needs glibc 2.39 or later.

### macOS (Apple Silicon, experimental)

The workflow only checks that this builds and that `dozer-cli` starts; no game was tried. It uses
Apple's Clang and Homebrew packages (its "Install macOS dependencies" step).

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS=-flto=thin -DDOZER_SRC_COMPILE_OPTIONS=-flto=thin \
  -DBUILD_TESTING=OFF -DYUZU_TESTS=OFF -DYUZU_CMD=ON \
  -DYUZU_ROOM=OFF -DYUZU_ROOM_STANDALONE=OFF \
  -DYUZU_USE_BUNDLED_QT=OFF -DCMAKE_PREFIX_PATH=<Qt> \
  -DVulkanHeaders_FORCE_BUNDLED=ON -DVulkanUtilityLibraries_FORCE_BUNDLED=ON \
  -DENABLE_UPDATE_CHECKER=ON -DUSE_DISCORD_PRESENCE=OFF -Dzstd_FORCE_BUNDLED=ON
cmake --build build/release --target yuzu yuzu-cmd --parallel
```

### Tests

The logic of the Dozer settings tab has unit tests, the preset tests included: configure another
folder without `-flto=thin` and with `-DYUZU_TESTS=ON`, build `tests` and run `bin/tests "[core]"`.
The `nx2-stage-tests` workflow runs a small set of GPU thread tests when their files change.

## Logo

`python dist/dozer/dozer_logo.py` draws the logo again and writes `dist/dozer.ico` (the program
and window icon, 16-256 px), `dist/qt_themes/default/icons/256x256/dozer.png` (the About image)
and `dist/dozer.bmp` (dozer-cli's window icon). It needs Pillow (`pip install pillow`). All three
files are in the tree, so a build does not need Python.

## Profile-guided optimization

Dozer's releases do not use it. `dist/dozer/build/pgo_link.sh` is left over from Anka's MSVC releases:
it expects MSVC's linker and the old program names (`eden-cli.exe`, `eglantine.exe`), so it does not
work with this build.

## Release package

Releases are made by hand from an earlier successful run that built all three platforms: a manual run
of `release-binaries.yml` with "publish_release" ticked, that run's id and a version builds nothing
and packages that run's artifacts into a draft GitHub release. Nothing is public until the draft is
published.

- **Windows** zip: the `bin` folder of the build (the two programs, the Qt 6.8.3 DLLs and plugins,
  `vc_redist.x64.exe`, `nx2_switches.txt`), the launchers from `dist/dozer/` (`start-default.bat`,
  `start-safe.bat`) with `dozer-config.ps1`, the `Games` folder with its note, a `user` folder (so the
  programs start in portable mode), `README.md`, `LICENSE.txt` and `LICENSES/`. The guide, the
  changelog and this file are not in it.
- **Windows symbols** zip: `dozer.pdb` and `dozer-cli.pdb`, for reading crash addresses.
- **Linux** AppImage and **macOS** zip, as the build made them.
- `SHA256SUMS.txt`.

Dozer does not publish zips of the third-party sources the programs link; "Third-party libraries"
says where they come from.
