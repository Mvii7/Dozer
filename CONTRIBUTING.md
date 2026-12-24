# Contributing to Dozer

You can help without writing code:

- **Report a bug** in [Issues](https://github.com/Mvii7/Dozer/issues). Say which game and Dozer
  version, your CPU, GPU and driver, and attach the log (`user/log/eden_log.txt` in the Dozer folder).
  It helps to know whether the problem is still there with the **Safe** preset (**Emulation >
  Configure... > Tuning**).
- **Tell us how a game runs**, above all on hardware the maintainer does not have: AMD and Intel GPUs,
  Linux and macOS.
- **Suggest a feature** in Issues, or ask a question in
  [Discussions](https://github.com/Mvii7/Dozer/discussions).
- **Improve the documentation.**

Please report Dozer's problems here, not to Eden, Eglantine or the other projects it builds on. Do not
ask for or share games, keys or firmware.

## Code contributions

Dozer is licensed under the [GPLv3 or later](LICENSE.txt), and so is what you contribute. Code taken
from another project must have a compatible license, and the commit must name where it came from.

1. For a larger feature or refactor, open an issue first, so nobody does the work twice.
2. Fork the repository and make a branch from `main`.
3. Make your change. [`BUILDING_DOZER.md`](BUILDING_DOZER.md) has the build commands. With Actions
   enabled in your fork, every push also builds Windows there.
4. Play at least one game the change can affect. For a performance change, give frame times or FPS
   from before and after, with your hardware and the scene.
5. Open a pull request against `main`. Start the title with the area it changes, for example
   `shader_recompiler: ...`, `vulkan: ...` or `docs: ...`. Say what was wrong, what you changed, what
   you tested and what you did not test.

### Guidelines

- Follow the style of the code around your change, and the
  [coding guidelines](docs/policies/Coding.md). Keep unrelated changes out.
- Using AI is allowed if you follow the [AI policy](docs/policies/AI.md): say so in the commit
  message and the pull request, and understand and test what you submit.
- Dozer's switches are environment variables named `EDEN_NX2_*`. Describe a new one in
  `dist/nx2_switches.txt`.
- A switch that a single Switch 2 game needs is a row in `src/core/nx2_game_defaults.h`, not a title
  check elsewhere in the code.
- Add changes users will notice to [`CHANGELOG_DOZER.md`](CHANGELOG_DOZER.md).
- Be respectful to other contributors.

The maintainer may edit or decline a pull request.

## Fixes for Eden

Dozer is published on its own and does not submit its changes upstream. A fix for something that is
also broken in [Eden](https://git.eden-emu.dev/eden-emu/eden) is welcome here, but to get it into Eden
you need to submit it there yourself, under that project's rules.
