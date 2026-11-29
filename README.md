# EyeDentify3D: A Python package for gaze behavior classification of mobile eye-tracking data

<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-success" alt="License"/></a>
[![Build status](https://github.com/EveCharbie/EyeDentify3d/actions/workflows/run_tests.yml/badge.svg)](https://github.com/EveCharbie/EyeDentify3d/actions)
[![codecov](https://codecov.io/gh/EveCharbie/EyeDentify3d/graph/badge.svg?token=BP4B2TCZXI)](https://codecov.io/gh/EveCharbie/EyeDentify3d)

![Animation](docs/figures/animation.gif)

## Installation
The easiest way to install `EyeDentify3D` is to use pip:
```bash
pip install eyedentify3d
```

To use `GazeBehaviorIdentifier.animate()`, you will also need:
```bash
pip install --no-deps git+https://github.com/EveCharbie/pyorerun.git
```

If you prefer to install from source, you can clone the repository and create a conda environment with the required dependencies:
```bash
git clone --recurse-submodules https://github.com/EveCharbie/EyeDentify3d.git
cd EyeDentify3d
conda env create -f environment.yml
conda activate eyedentify3d
```

To use `GazeBehaviorIdentifier.animate()`, also install the pyorerun submodule (its dependencies come from the conda environment):
```bash
pip install --no-deps -e external/pyorerun
```
On Linux, rerun may also need some system libraries; see `external/pyorerun/README.md` ("On Linux").

## Documentation
You can find the paper accompanying our JOSS submission [here](paper/paper.pdf) and a deeper documentation of the 
package features and underlying mathematical choices [here](https://evecharbie.github.io/EyeDentify3d).

## Examples
Examples of usage can be found in the [examples](examples/) directory.

## Citation
If you use `EyeDentify3D` in your research, please cite the following paper:
```bibtex
@article{Charbonneau2025EyeDentify3D,
  title={EyeDentify3D: A Python package for gaze behavior classification of mobile eye-tracking data},
  author={Charbonneau, Eve and Romeas, Thomas and Trempe, Maxime},
  journal={Submitted to Journal of Open Source Software},
}
```

