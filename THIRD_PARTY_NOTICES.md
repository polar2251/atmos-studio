# Third-Party Notices & Dependency Licenses

**ATMOS (`atmos-studio`)** depends on and interoperates with the following open-source software packages and scientific reference datasets.

## 1. Runtime Python Dependencies

- **ASE (Atomic Simulation Environment)** — GNU LGPL-2.1-or-later  
  Used at runtime for parsing crystallographic/trajectory file formats (`POSCAR`, `.cif`, `.xyz`/`.extxyz`, LAMMPS `.data`) and building supercells.  
  Repository: https://gitlab.com/ase/ase

- **PySide6 / Qt for Python (Qt6)** — GNU LGPL-3.0-only  
  Used dynamically via `QtCore`, `QtGui`, `QtWidgets`, and `QtOpenGLWidgets` (`--onedir` layout keeps `PySide6` and `Qt6*.dll` shared libraries user-replaceable). Users modifying `PySide6` or `ASE` can rebuild the standalone Windows bundle directly from source with:  
  `atmos install-desktop --build-exe`  
  Source: https://code.qt.io/cgit/pyside/pyside-setup.git/

- **NumPy** — BSD-3-Clause (`https://numpy.org`)
- **Pillow** — MIT-CMU (`https://python-pillow.org`)
- **PyOpenGL** — BSD-3-Clause (`https://pyopengl.sourceforge.net`)
- **imageio-ffmpeg** — BSD-2-Clause (`https://github.com/imageio/imageio-ffmpeg`)  
  Its wheels contain an unmodified **FFmpeg** executable (GNU GPL-3.0-or-later build with `libx264`), which ATMOS runs as a separate process for MP4 export. The standalone desktop bundles include the same executable and the GPL-3.0 text (`atmos_studio/assets/FFMPEG_LICENSE_GPL-3.0.txt`). FFmpeg source: https://ffmpeg.org/download.html (Windows builds: https://www.gyan.dev/ffmpeg/builds/; macOS builds: https://www.osxexperts.net and https://evermeet.cx/ffmpeg/; `ffmpeg -version` prints the exact version and options); x264 source: https://code.videolan.org/videolan/x264

## 2. Optional External Raytracer & Blender Modules

- **Blender (`bpy` / Cycles)** — GNU GPL-3.0-or-later (`https://www.blender.org`)  
  ATMOS invokes an external user-installed Blender binary via subprocess + JSON IPC (`atmos_studio/core/preview_worker.py`, `atmos_studio/cli.py`). The module that runs inside Blender's interpreter (`atmos_studio/scene_builder.py`) is dual-licensed under **`MIT OR GPL-3.0-or-later`**.  
  *Trademark notice:* "Blender" is a registered trademark of Stichting Blender Foundation. ATMOS is an independent open-source project and is not affiliated with, sponsored by, or endorsed by the Blender Foundation.

## 3. Built-in Elemental Reference Tables (`atmos_studio/elements.py`)

- **Jmol CPK Colors (`JMOL_COLORS`)**: Jmol (LGPL-2.1-or-later), Hanson, R. M. *J. Appl. Crystallogr.* **2010**, *43*, 1250–1260.
- **Covalent Radii (`COVALENT_RADII`)**: Cordero, B. et al. *Dalton Trans.* **2008**, 2832–2838 (`10.1039/B801115J`).
- **Van der Waals Radii (`VDW_RADII`)**: Bondi, A. *J. Phys. Chem.* **1964**, *68*, 441–451; Mantina, M. et al. *J. Phys. Chem. A* **2009**, *113*, 5806–5812; Alvarez, S. *Dalton Trans.* **2013**, *42*, 8617–8636 (`10.1039/C3DT50599E`), with `r_cov + 0.80 Å` fallback for short-lived elements (`Pm`, `Z = 100..109`).
