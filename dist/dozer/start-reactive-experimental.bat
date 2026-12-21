@echo off
setlocal DisableDelayedExpansion
rem Dozer - EXPERIMENTAL: the default settings with Reactive Flushing instead of read traps.
rem Dozer launcher for dozer-cli.exe (Dozer's program without menus).
rem Put this file next to dozer-cli.exe.
rem Start: put your game (.nsp .xci .nsz .xcz .nup .nx) in the Games folder next to this file and double-click
rem this file; or drag a game file onto it; or write the game's path in GAME below.
rem First start: when the user folder has no config\sdl2-config.ini yet, it is made as a copy of
rem config\qt-config.ini (the controller and settings of the menu program, dozer.exe). An existing
rem sdl2-config.ini is never changed. The .ini edits are made by dozer-config.ps1 next to this file
rem (a small, readable PowerShell script). Quit the game with Alt+F4.
rem The second choice next to start-default.bat. Reactive flushing copies GPU-written data
rem back to the game. On our PC (5 Nov, DK_DYN on, frame generation off) it traded the opening
rem for open areas: with RX_RT_FIT=3, -7 percent FPS at the game's opening and +15 percent in
rem the open area against the same build with it off. Not checked yet: together with frame
rem generation, and the image with RX_RT_FIT=3. If you see wrong
rem images, set RX_RT_FIT=1 below or use start-default.bat. Reactive flushing is a config
rem setting, not a switch: with CONFIG empty this launcher uses config\sdl2-config-reactive.ini,
rem made once as a copy of sdl2-config.ini with use_reactive_flushing=true and
rem barrier_feedback_loops=true.
rem ---- your settings -------------------------------------------------------------------
rem GAME: the game to start (a drag-and-drop file wins over this line, this line over Games).
set "GAME="
rem CONFIG: a separate sdl2-config .ini to use; empty = automatic (above, GUIDE_DOZER.md).
set "CONFIG="
rem FULLSCREEN: -f starts in full screen; empty = window.
set "FULLSCREEN=-f"
rem DK_DYN: 1 = Bananza dynamic frame rate patch (in memory, GUIDE_DOZER.md), 0 = off.
set "DK_DYN=1"
rem MKW_DYN: 1 = Mario Kart World dynamic frame rate patch (in memory, GUIDE_DOZER.md), 0 = off.
set "MKW_DYN=1"
rem OSD: 1 = FPS / speed overlay through RivaTuner Statistics Server (if running); off by default.
set "OSD=0"
rem ---------------------------------------------------------------------------------------
set "HERE=%~dp0"
if not exist "%HERE%dozer-cli.exe" goto noexe
if not "%~1"=="" set "GAME=%~f1"
cd /d "%HERE%"
if defined GAME goto havegame
call :findgames
if "%NGAMES%"=="0" goto nogame
if "%NGAMES%"=="1" goto havegame
goto choose
:havegame
if not exist "%GAME%" goto gamemissing
if defined CONFIG goto userconfig
call :prepconfig
if errorlevel 1 exit /b 1
goto configdone
:userconfig
if not exist "%CONFIG%" goto noconfig
:configdone
rem Opt-in switches this launcher does not use: cleared.
set EDEN_NX2_PRESENT_INTERVAL=
set EDEN_NX2_MODE_GOV=
set EDEN_NX2_DK_DYN_MIN_FPS=
set EDEN_NX2_BACK_CPU=
set EDEN_NX2_SEMEXEC_DEFER=
set EDEN_NX2_SKIP_EMPTY_DRAWS=
set EDEN_NX2_ASYNC_SKIP=
set EDEN_NX2_VBLANK_GRID=
set EDEN_NX2_VRR_VSYNC=
set EDEN_NX2_GPU_BUSY_CLOCK=
set EDEN_NX2_GPU_TICK_DIV=
set EDEN_NX2_PACE_GUEST_SLEEP=
set EDEN_NX2_PRESENT_RATE=
set EDEN_NX2_PRESENT_DIAG=
set EDEN_NX2_MODE_DIAG=
set EDEN_NX2_MODE_DIAG_MAX=
set EDEN_NX2_PACE_ONE=
set EDEN_NX2_MEMBAR=
set EDEN_NX2_BACK_CORE=
set EDEN_NX2_FRONT_CORE=
set EDEN_NX2_FG_DIAG=
set EDEN_NX2_FLUSH_FIRST_READ=
set EDEN_NX2_READ_LATCH_AGE=
set EDEN_NX2_RX_ONE_SUBMIT=
set EDEN_NX2_RX_COALESCE=
set EDEN_NX2_WRITTEN_AGE=
set EDEN_NX2_ASYNC_READBACK=
set EDEN_NX2_ACQUIRE_SUSPEND=
set EDEN_NX2_MEMORY_QUERY_MS=
set EDEN_NX2_RX_PITCH_FORCED=
set EDEN_NX2_RX_MASKED_TARGETS=
set EDEN_NX2_REACTIVE_STATS=
set EDEN_NX2_RX_NO_COPYBACK=
set EDEN_NX2_RX_NO_RT_LATCH=
set EDEN_NX2_RX_COALESCE_LOOSE=
rem The main switches (GUIDE_DOZER.md, "Launchers").
rem Split GPU thread: the back as stages (cut a), acquire peek, leaner front macro path.
set EDEN_NX2_BACK_STAGES=1
set EDEN_NX2_BACK_CUTS=a
set EDEN_NX2_ACQUIRE_PEEK=1
set EDEN_NX2_JIT_SAME=1
set EDEN_NX2_FRONT_MACRO_LEAN=1
rem Donkey Kong Bananza: follow the game's own 60/30/20 fps choice at the right speed.
set EDEN_NX2_PRESENT_INTERVAL_WORD=12:16:4
set EDEN_NX2_PACE_SPIN_US=1500
rem Donkey Kong Bananza dynamic frame rate (DK_DYN above; 0 = the game's own 60/30 rule).
set EDEN_NX2_DK_DYN=%DK_DYN%
rem Donkey Kong Bananza foliage low: 10% of its grass, flowers and plants (50% of the thorns), in patches, drawn up to 200 units (GUIDE_DOZER.md).
set EDEN_NX2_DK_FOLIAGE_OFF=
set EDEN_NX2_DK_FOLIAGE_DENSITY=10
set EDEN_NX2_DK_FOLIAGE_THORN_DENSITY=50
set EDEN_NX2_DK_FOLIAGE_DISTANCE=200
rem Donkey Kong Bananza: medium shadows (the sun shadow in 2 cascades) and very low reflection
rem updates (the reflection cube map captured every 240 frames instead of 8, GUIDE_DOZER.md).
set EDEN_NX2_DK_SHADOW_CASCADES=2
set EDEN_NX2_DK_CUBEMAP_INTERVAL=240
rem Mario Kart World dynamic frame rate (MKW_DYN above).
set EDEN_NX2_MKW_DYN=%MKW_DYN%
rem Optical Flow frame generation: generated frames blended for the time they are shown (only
rem does something when frame generation is on in the config, GUIDE_DOZER.md).
set EDEN_NX2_FG_TIMED=1
rem Game FPS, display FPS and speed in RivaTuner Statistics Server's overlay (OSD above).
set EDEN_NX2_OSD=%OSD%
rem Read traps off (with reactive flushing on they already do nothing).
set EDEN_NX2_READ_TRAPS=0
set EDEN_NX2_READ_TRAP_BUDGET_US=
rem Reactive flushing: Bananza's opening renders into one image instead of a copy per draw
rem (needs barrier_feedback_loops=true in the config); 3 keeps the render pass going with a
rem barrier inside it, 1 ends it (slower). Do not add RX_MASKED_TARGETS (known defect) or
rem RX_COALESCE_LOOSE (diagnostic only).
set EDEN_NX2_RX_RT_FIT=3
if defined CONFIG goto withconfig
"%HERE%dozer-cli.exe" %FULLSCREEN% -g "%GAME%"
goto ran
:withconfig
"%HERE%dozer-cli.exe" -c "%CONFIG%" %FULLSCREEN% -g "%GAME%"
:ran
rem Keep the window open when the emulator stopped with an error (any non-zero code, a crash's
rem is negative), so it can be read.
if not "%errorlevel%"=="0" pause
goto end
:nogame
echo.
echo  No game found. Put your game file (.nsp .xci .nsz .xcz .nup .nx) in the Games folder next to
echo  this file, or drag it onto this .bat.
echo.
pause
exit /b 1
:gamemissing
echo.
echo  The game file was not found:
echo  "%GAME%"
echo.
pause
exit /b 1
:noconfig
echo.
echo  The CONFIG file in this .bat was not found:
echo  "%CONFIG%"
echo  dozer-cli would make a new one with default settings. Fix the CONFIG line
echo  (right click, Edit) or empty it.
echo.
pause
exit /b 1
:noexe
echo.
echo  dozer-cli.exe is not next to this .bat. Put both in the Dozer folder (README.md).
echo.
pause
exit /b 1

rem ---- the game list: the Games folder next to this file, subfolders too ----------------
:findgames
set "NGAMES=0"
if not exist "%HERE%Games\" exit /b 0
for /r "%HERE%Games" %%F in (*.nsp *.xci *.nsz *.xcz *.nup *.nx) do (
  set "F=%%~fF"
  call :addgame
)
exit /b 0
:addgame
set /a NGAMES+=1
if "%NGAMES%"=="1" set "GAME=%F%"
exit /b 0
:choose
echo.
echo  Games in the Games folder:
set "I=0"
for /r "%HERE%Games" %%F in (*.nsp *.xci *.nsz *.xcz *.nup *.nx) do (
  set "F=%%~nxF"
  call :showgame
)
echo.
:ask
set "SEL="
set /p "SEL= Number (1-%NGAMES%; Enter = quit): "
if not defined SEL goto end
set "SEL=%SEL:"=%"
set "PICK="
for /l %%I in (1,1,%NGAMES%) do if "%SEL%"=="%%I" set "PICK=%%I"
if not defined PICK goto ask
set "I=0"
for /r "%HERE%Games" %%F in (*.nsp *.xci *.nsz *.xcz *.nup *.nx) do (
  set "F=%%~fF"
  call :pickgame
)
goto havegame
:showgame
set /a I+=1
setlocal EnableDelayedExpansion
echo   !I!. !F!
endlocal
exit /b 0
:pickgame
set /a I+=1
if "%I%"=="%PICK%" set "GAME=%F%"
exit /b 0

rem ---- the config: the user folder as dozer-cli finds it (user\ next to the program, else
rem %APPDATA%\eden); an existing sdl2-config.ini is only read, never written ---------------
:prepconfig
if exist "%HERE%dozer-config.ps1" goto prepstart
echo  [Dozer] dozer-config.ps1 is not next to this .bat: the settings step is skipped.
exit /b 0
:prepstart
set "UDIR=%APPDATA%\eden"
if exist "%HERE%user\" set "UDIR=%HERE%user"
set "CDIR=%UDIR%\config"
set "SDL=%CDIR%\sdl2-config.ini"
set "FRESH="
if exist "%SDL%" goto sdlready
if not exist "%CDIR%\qt-config.ini" goto noini
copy /y "%CDIR%\qt-config.ini" "%SDL%" >nul
if errorlevel 1 goto noini
set "FRESH=1"
echo  [Dozer] config\sdl2-config.ini was made from qt-config.ini: the controller and settings of
echo            the menu program (dozer.exe) are used.
:sdlready
if not defined FRESH goto rxcopy
set "NX2_INI=%SDL%"
set "NX2_SET=use_reactive_flushing\default=false|use_reactive_flushing=false"
call :psset
:rxcopy
set "RXI=%CDIR%\sdl2-config-reactive.ini"
if exist "%RXI%" goto rxuse
copy /y "%SDL%" "%RXI%" >nul
if errorlevel 1 goto rxfail
set "NX2_INI=%RXI%"
set "NX2_SET=use_reactive_flushing\default=false|use_reactive_flushing=true|barrier_feedback_loops\default=false|barrier_feedback_loops=true"
call :psset
if errorlevel 1 goto rxfail
echo  [Dozer] config\sdl2-config-reactive.ini made (reactive flushing on).
:rxuse
set "CONFIG=%RXI%"
exit /b 0
:rxfail
rem the half-made copy is this launcher's own (it did not exist above): remove it, try again next time
if exist "%RXI%" del /f /q "%RXI%" >nul 2>&1
echo  [Dozer] config\sdl2-config-reactive.ini could not be made: this start uses sdl2-config.ini
echo            as it is (reactive flushing as set there).
pause
exit /b 0
:noini
echo.
echo  [Dozer] No settings yet: neither config\sdl2-config.ini nor config\qt-config.ini in
echo            "%CDIR%".
echo            Start dozer.exe once and set up your controller there, then start this again.
echo.
pause
exit /b 1
:psset
set "NX2_MODE=set"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%HERE%dozer-config.ps1"
if errorlevel 1 goto psfail
exit /b 0
:psfail
echo  [Dozer] Could not edit "%NX2_INI%".
exit /b 1
:end
endlocal
