# croparray
Authors: Tim Stasevich and Luis Aguilera 2020. 

## Description
This module is intended for creating and manipulating an array of crops (or regions of interest) that were generated from a multicolor TIF video obtained from single-molecule microscopy and a tracking file.

<img src="https://github.com/Colorado-State-University-Stasevich-Lab/croparray/raw/main/docs/images/Fig1-CropArrayConceptV4.png" alt="drawing" width="600"/>

## Documentation
* Documentation is accessible via [croparray.readthedocs](https://croparray.readthedocs.io)
---

## Installation

croparray is installed from this GitHub repository into its own conda environment (`croparray_env`), which includes Napari, Jupyter, and all other dependencies.

### Quick start (for experienced conda users)
```bash
git clone https://github.com/Colorado-State-University-Stasevich-Lab/croparray.git
cd croparray
conda env create -f environment.yml
conda activate croparray_env
python -m pip install -e . --no-deps
python -m ipykernel install --user --name croparray_env --display-name "Python (croparray_env)"
```
If any step fails or you are new to conda, follow the step-by-step instructions below.

---

### Step-by-step installation (recommended)

#### 0. Prerequisites
You need two programs installed:
- **Conda**: install [Miniforge](https://github.com/conda-forge/miniforge) (lightweight, recommended) or [Anaconda](https://www.anaconda.com/download).
- **Git**: install from https://git-scm.com/downloads (on macOS and Linux it is usually already installed).

> **Which terminal should I use?**
> - **Windows:** open **Anaconda Prompt** (or **Miniforge Prompt**) from the Start menu. A regular PowerShell, Command Prompt, or Git Bash window often won't recognize the `conda` command.
> - **macOS / Linux / WSL:** use a regular terminal.
>
> Type `conda --version` to check. If it prints a version number, you're ready.

#### 1. Download (clone) the repository
Go to the folder where you keep code and clone the repository:
```bash
git clone https://github.com/Colorado-State-University-Stasevich-Lab/croparray.git
cd croparray
```
**Run all the remaining commands from inside this `croparray` folder.**

#### 2. (Older conda only) Switch to the fast solver
Conda 23.10 and later already use the fast `libmamba` solver, so you can skip this step. On older versions, run this once to keep environment creation from stalling:
```bash
conda install -n base conda-libmamba-solver
conda config --set solver libmamba
```

#### 3. Create the conda environment
```bash
conda env create -f environment.yml
```
This creates an environment named `croparray_env` with Python 3.10 and all dependencies. It can take 5–15 minutes. If it seems stuck on "Solving environment" for more than about 20 minutes, see [Alternative installation](#alternative-installation-pip-based) below.

#### 4. Activate the environment
```bash
conda activate croparray_env
```
Your prompt should now start with `(croparray_env)`. **Activate this environment every time you open a new terminal to use croparray.**

#### 5. Install croparray itself
```bash
python -m pip install -e . --no-deps
```
- `-e` (editable) links the installed package to this folder, so changes you make to the code, or updates you get with `git pull`, take effect immediately without reinstalling.
- `--no-deps` tells pip not to touch the dependencies, because conda already installed them in step 3.

#### 6. Register the Jupyter kernel (for notebooks and VS Code)
```bash
python -m ipykernel install --user --name croparray_env --display-name "Python (croparray_env)"
```

#### 7. Verify the installation
```bash
python -c "import croparray, bigfish, napari, netCDF4; print('croparray OK from', croparray.__file__); print('napari', napari.__version__)"
```
The path printed should point to the `croparray` folder you cloned. If you get an error, see [Troubleshooting](#troubleshooting).

---

### Using croparray in Jupyter or VS Code
- **VS Code:** open a notebook (for example, from the `notebooks/` folder), click **Select Kernel** in the top-right, and choose **Python (croparray_env)**. If it isn't listed, run step 6 and then reload VS Code (*Ctrl+Shift+P* → "Developer: Reload Window").
- **JupyterLab:** with the environment activated, run `jupyter lab` and choose the **Python (croparray_env)** kernel.

---

### Updating croparray
To get the latest code and any new dependencies:
```bash
cd path/to/croparray
git pull
conda activate croparray_env
conda env update -f environment.yml --prune
```
Because croparray is installed in editable mode, you don't need to reinstall it after `git pull`. Restart any running Jupyter kernels to pick up the changes.

---

### Troubleshooting

| Problem | Fix |
|---|---|
| `conda: command not found` / `'conda' is not recognized` | On Windows, use **Anaconda Prompt** (see step 0). Or run `conda init` once in your shell and then open a new terminal. |
| `conda env create` stuck on "Solving environment" | Make sure you're using the libmamba solver (step 2), or use the [pip-based alternative](#alternative-installation-pip-based). |
| `CondaValueError: prefix already exists` | The environment already exists. Update it with `conda env update -f environment.yml --prune`, or remove it first with `conda env remove -n croparray_env`. |
| `ModuleNotFoundError: No module named 'croparray'` | Activate the environment (`conda activate croparray_env`), or select the **Python (croparray_env)** kernel in your notebook. Then re-run step 5 from inside the cloned folder. |
| `ModuleNotFoundError: No module named 'bigfish'` | Run `pip install big-fish`. The package is named `big-fish` on PyPI but imported as `bigfish`, so `pip install bigfish` will not work. |
| Napari window doesn't open, or Qt / "platform plugin" errors | Check that Napari 0.6.x is installed (`python -c "import napari; print(napari.__version__)"`). On WSL, Napari requires Windows 11 (WSLg) for windows to appear. |
| Jupyter kernel crashes whenever you make a plot (Windows) | numpy is using a broken MKL build. Close your notebooks, then run `conda install -n croparray_env -c conda-forge "libblas=*=*openblas"`. Test it with `python -c "import numpy as np; np.linalg.inv(np.eye(3)); print('OK')"`. |
| Kernel missing in VS Code | Run step 6 with the environment activated, then reload VS Code. Make sure the VS Code **Python** and **Jupyter** extensions are installed. |

---

### Alternative installation (pip-based)
Use this if `conda env create` won't finish. Run the commands from inside the cloned `croparray` folder:
```bash
conda create -n croparray_env python=3.10 -y
conda activate croparray_env
python -m pip install -e .                       # installs croparray + requirements.txt
python -m pip install "napari[all]>=0.6,<0.7"    # Napari is not in requirements.txt
python -m pip install ipykernel jupyterlab
python -m ipykernel install --user --name croparray_env --display-name "Python (croparray_env)"
```
Then verify as in step 7.

---

## Usage

* Organizes crops and measurements of spots of interest from tif images in a convenient xarray format for reduced file size and more open and reproducible analyses.
* Visualizes crops of detected spots from super-resolution microscope images.
* Calculates the best maximum projection for each crop containing a detected spot.
* Measures intensity of detected spots within crops.
* Calculates the correlation between two equal-length, 1D signals.
* Saves the crop array as a NetCDF file at `output_directory/output_filename`.
* Integrates with Napari for fast and convenient review of crops of detected spots.

---

## Deactivating and removing the environment

* Deactivate the environment:
```bash
conda deactivate
```

* Remove the environment:
```bash
conda env remove -n croparray_env
```

* Uninstall only the croparray package (keeping the environment):
```bash
pip uninstall croparray
```

Removing the environment does not delete the cloned `croparray` folder. You can delete that folder manually.

---

## Licenses for dependencies

- License for [Napari](https://github.com/napari/napari): BSD-3-Clause License.  
  Copyright (c) 2018, Napari.

- License for [xarray](https://github.com/pydata/xarray): Apache License 2.0.  
  Copyright 2014–2019, xarray Developers.

