# Continuum Model

A continuum model for twisted bilayer **MoTe₂** and **WSe₂**, facilitating the construction, diagonalization, and visualization of band structures with configurable parameters.

<!-- ## Table of Contents
- [Features](#features)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
  - [Running the Jupyter Notebook](#running-the-jupyter-notebook)
  - [Examples](#examples)
- [Contact](#contact) -->

## Usage

To use the continuum model, simply open and run the provided Jupyter Notebook (continuum_model.ipynb). The notebook contains everything you need to get started and provides four examples for different configurations:
- **Example 1**: Full model of twisted bilayer MoTe₂.
- **Example 2**: Reduced model of twisted bilayer MoTe₂.
- **Example 3**: Full model of twisted bilayer WSe₂.
- **Example 4**: Reduced model of twisted bilayer WSe₂.

### MoTe₂ crystal orientation

The 2.88° and 3.48° models now use the same crystal orientation and K-valley convention as the other five angles. The Quick and Standard files for both Full and Reduced models are ready to use with `model_builder.py`. No extra conjugation or valley swap is needed.

We started from the [coefficients used for the original band plots](https://github.com/zhangyan31415/continuum-model-twist-tmds/tree/0450da5bec4f76acf2bc9d567c16d3f99186efea). Complex conjugation of the Hamiltonian at fixed momentum reverses the Berry curvature while preserving the energies. We then used Hermiticity and $C_{2y}\mathcal{T}$ to re-express the couplings in the original basis. Each model retains its original kinetic coefficients, Q grid and list of momentum powers for each harmonic.

For the Quick Full models at both angles and the Standard Full model at 3.48°, some higher-order terms lie outside the original basis. We projected those harmonic blocks onto the retained basis using the trace inner product summed over a $7\times7$ momentum mesh. Along the 61-point Γ–M–K–Γ path, the maximum change in the top four valence bands relative to the original spectra is 0.0029 meV for Quick and 0.0520 meV for Standard, with each spectrum referenced to its valence-band maximum. At 2.88°, the top three valence bands have Chern numbers $(+1,-1,0)$ for Quick and $(+1,+1,-2)$ for Standard, in descending order of energy.

### WSe₂ Full model

At 2.45°, 2.65° and 2.88°, the fourth intralayer harmonic now uses the coefficients extracted at $2\mathbf{b}_{M1}+\mathbf{b}_{M2}$, as defined in Appendix F and implemented in `model_builder.py`. The earlier files used coefficients extracted at $3\mathbf{b}_{M1}$. The corrected block includes the momentum powers $(1,3)$ and $(3,2)$.

## Getting Started
### Prerequisites

- **Python 3.6+**
- **Required Libraries**: Ensure the following libraries are installed:
  - `numpy`
  - `scipy`
  - `matplotlib`
  - `joblib`
  - `tqdm` (for optional progress bars)

You can install the required libraries using:
```bash
pip install numpy scipy matplotlib joblib tqdm
```

## Citation

If you use our code for your research, please consider citing our paper:
```bibtex
@misc{zhang_Universal_2024,
  title = {Universal Moiré-Model-Building Method without Fitting: Application to Twisted MoTe₂ and WSe₂,
  author = {Zhang, Yan and Pi, Hanqi and Liu, Jiaxuan and Miao, Wangqian and Qi, Ziyue and Regnault, Nicolas and Weng, Hongming and Dai, Xi and Bernevig, B. Andrei and Wu, Quansheng and Yu, Jiabin},
  year = {2024},
  month = nov,
  eprint = {2411.08108},
  publisher = {arXiv},
  doi = {10.48550/arXiv.2411.08108},
  url = {https://arxiv.org/abs/2411.08108}
}

