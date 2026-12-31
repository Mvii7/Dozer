<h1 align="center">
  <br>
  <img src="dist/qt_themes/default/icons/256x256/dozer.png" width="150" alt="Dozer">
  <br>
  <b>Dozer</b>
  <br>
</h1>

<h4 align="center">High-performance Nintendo Switch 1 &amp; 2 emulator for Windows, Linux and macOS</h4>

<p align="center">Not affiliated with Nintendo or the Eglantine project; please report problems in this
repository's Issues, not to them.</p>

## Supported Nintendo Switch 2 games

<table align="center">
<thead>
<tr>
<th align="left" width="340">Game</th>
<th align="left" width="80" nowrap>FPS</th>
<th align="left" width="100%">Notes</th>
</tr>
</thead>
<tbody>
<tr>
<td>Donkey Kong Bananza</td>
<td>60</td>
<td>Performance preset. May dip to 40 or lower in heavier scenes such as the Void Kong battle in The Junction.</td>
</tr>
<tr>
<td>Mario Kart World</td>
<td>60</td>
<td>Multiplayer via rooms is working.<br>Maintains full speed down to 15 FPS.</td>
</tr>
<tr>
<td>The Legend of Zelda: Ocarina of Time</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Hyrule Warriors: Age of Imprisonment</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Splatoon Raiders</td>
<td>60</td>
<td>Multiplayer via rooms is working.</td>
</tr>
<tr>
<td>Pokémon Pokopia</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Yoshi and the Mysterious Book</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Nintendo Switch Sports Resort</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Orbitals</td>
<td>30-60</td>
<td></td>
</tr>
<tr>
<td>The Duskbloods Network Test</td>
<td>60</td>
<td>May dip to 40.<br>Launch with <a href="https://github.com/sikoGD/playDB-CNT">sikoGD/playDB-CNT</a>.</td>
</tr>
<tr>
<td>Fast Fusion</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Mario Tennis Fever</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Star Fox</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Kirby Air Riders</td>
<td>60</td>
<td>Stutters until shaders are built.</td>
</tr>
</tbody>
</table>

<table align="center">
<thead>
<tr>
<th align="left" width="340">Nintendo Switch 2 Edition</th>
<th align="left" width="80" nowrap>FPS</th>
<th align="left" width="100%">Notes</th>
</tr>
</thead>
<tbody>
<tr>
<td>Super Mario Bros. Wonder</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>Kirby and the Forgotten Land</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>The Legend of Zelda: Breath of the Wild</td>
<td>60</td>
<td></td>
</tr>
<tr>
<td>The Legend of Zelda: Tears of the Kingdom</td>
<td>60</td>
<td></td>
</tr>
</tbody>
</table>

FPS is based on a Ryzen 7 5700X3D, 32 GB RAM, and an RTX 5070 Ti. More games may be
added later.

**Switch 1 games** can be played as well, but Dozer's work and testing go into Switch 2 games - some may
not run or may have problems.

## Quick start

Releases (https://github.com/Mvii7/Dozer/releases) include **Windows** (10 or 11, 64-bit; the
main build), **Linux** (x86-64 AppImage) and **macOS** (arm64, experimental: it has never been
run). You need a GPU with a current Vulkan driver (only NVIDIA was tried) and your own **keys,
firmware and game dumps**; Dozer provides none. The steps below are for Windows; the guide and the
launchers (`start-*.bat`) are Windows-only.

1. Download the latest release and unzip it into a new, empty folder. If it has no `user` folder,
   make an empty one next to `dozer.exe` (portable mode). The build is not signed, so SmartScreen
   may warn. On Linux, make the AppImage executable and run it.
2. Run **`dozer.exe`**, install your keys and firmware, add your game folder ("Add New Game
   Directory") and start a game.
3. Settings are in **Emulation > Configure... > Tuning**. The performance settings (**Default**)
   are on from the first start, with Reactive Flushing and Barrier Feedback Loops on.

To uninstall, delete the folder (keep your `Games` and `user` folders first).

Tips:

- Convert `.nup` games to **`.nx`** (right-click a game > **Convert to NX...**): it usually
  stutters less.
- Keep asynchronous presentation and shader compilation on, ASTC Recompression on BC3 and VRAM
  Usage Mode on Conservative (all defaults).
- If a game shows image errors, set Graphics > Advanced > GPU Mode to Accurate for it.

## More

The full guide is [`GUIDE_DOZER.md`](GUIDE_DOZER.md): requirements, install details, game files,
the Tuning tab, `dozer-cli.exe` and the launchers, the main switches, the Bananza and Mario Kart
World options, and frame generation.

- Changes: [`CHANGELOG_DOZER.md`](CHANGELOG_DOZER.md). Every switch: `dist/nx2_switches.txt`.
- Building from source: [`BUILDING_DOZER.md`](BUILDING_DOZER.md). Contributing:
  [`CONTRIBUTING.md`](CONTRIBUTING.md).
- This is an experimental preview release (0.4.4) with no warranty. The commit is in the window
  title and the log.

## AI disclosure

Much of this fork's code, its commit messages and these documents were written with AI coding
assistants (Claude, by Anthropic) working under the direction of the human maintainer, who decided
what to try, played and tested the builds, and is responsible for them. Commits made with an
assistant say so in their trailers, as the Eden project's AI policy asks (`docs/policies/AI.md`).
This fork is published on its own and is not submitted upstream.

## Credits

Dozer is a fork of Anka (EddizEge) and builds on Eden, Eglantine (the PokeDinner fork by
Franseven), yuzu and Sudachi; their copyrights and credits are kept. It is not an official release
of those projects. The full credits and base commit are in `GUIDE_DOZER.md`.

## License

Dozer is licensed under the **GNU General Public License v3.0 or later** (`LICENSE.txt`). The
source of every build is this repository at the build's commit: https://github.com/Mvii7/Dozer.
Third-party components keep their own licenses (`LICENSES\`); the Qt, FFmpeg and other notices
are in `GUIDE_DOZER.md`.

Nintendo Switch is a trademark of Nintendo. This project has no affiliation with Nintendo. Use it only with games you own.
