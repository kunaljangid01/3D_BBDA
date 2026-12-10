# 3D-BBDA: Backpropagation-Free Black-Box Domain Adaptation for Robust 3D Point Cloud Recognition

**WACV 2027**

[Shivangi Rai]([[mailto:shivangir23@iiserb.ac.in](https://shivangiraii.github.io/)](https://shivangiraii.github.io/))\*, [Kunal Jangid](mailto:kunal24@iiserb.ac.in)\*, [Vaibhav Kumar](mailto:vaibhav@iiserb.ac.in)†, and [Vinod K Kurmi](mailto:vinodkk@iiserb.ac.in)

Department of Data Science and Engineering, Indian Institute of Science Education and Research Bhopal, India

\* Equal contribution. † Corresponding author.

[Project Page](https://visdomlab.github.io/3D_BBDA) | [Method](#method) | [Installation](#installation) | [Evaluation](#evaluation) | [Results](#results) | [Citation](#citation)

## Overview

This repository contains the PyTorch implementation of **3D-BBDA**, a backpropagation-free black-box domain adaptation framework for robust 3D point cloud classification under domain shifts. In practical deployments, source training data and source-model internals may be inaccessible, and gradient-based adaptation may be computationally infeasible. 3D-BBDA addresses these constraints by adapting predictions using only unlabeled target point clouds and black-box source-model outputs.

Our framework combines pseudo-label-guided target prototype construction, Gaussian-perturbed prototype completion, shared-subspace alignment, and weighted prediction fusion to improve robustness against common point cloud corruptions.

### Key features

- **Source-free:** no access to source training data during adaptation.
- **Black-box:** only source prediction outputs are used by the adaptation algorithm.
- **Backpropagation-free:** no gradient-based parameter updates or target-side retraining.
- **Non-parametric feature extraction:** uses PointNN to extract target-domain geometric features.
- **Gaussian-perturbed prototype prior:** provides fallback prototypes for classes missing from target pseudo-labels.
- **Weighted prediction:** integrates source and alignment logits to mitigate pseudo-label noise.

## Method

```mermaid
flowchart TD
    A[Unlabeled target point clouds] --> B[Frozen source predictor]
    A --> C[Non-parametric PointNN encoder]
    B --> D[Source logits and pseudo-labels]
    C --> E[Target features]
    D --> F[Class-wise target prototypes]
    E --> F
    G[Gaussian-perturbed target stream] --> H[Gaussian prototype prior]
    H --> I[Completed prototype memory]
    F --> I
    I --> J[Shared-subspace alignment]
    E --> J
    J --> K[Alignment logits]
    D --> L[Weighted prediction fusion]
    K --> L
    L --> M[Final predictions]
```

1. **Feature extraction and pseudo-labeling:** Obtain target features using the frozen non-parametric PointNN encoder and pseudo-labels from the black-box source predictor.
2. **Prototype generation:** Aggregate target features by pseudo-label and compute class-wise mean prototypes over the target buffer.
3. **Gaussian-perturbed prototype prior:** Construct prototypes from an unlabeled Gaussian-corrupted target stream. Complete missing classes using the Gaussian prior, with a global mean fallback if a class is absent even in that stream.
4. **Shared-subspace alignment:** Project target features and prototype memory into a common latent space using Transfer Component Analysis (TCA), followed by similarity-based classification.
5. **Weighted prediction module:** Combine source logits with alignment logits using a fixed fusion weight.

The final prediction is obtained as

$$
\ell_{\mathrm{final}} = \lambda \ell_s + (1-\lambda)\ell_{\mathrm{am}},
$$

where $\ell_s$ denotes source logits, $\ell_{\mathrm{am}}$ denotes alignment logits, and $\lambda$ controls the contribution of the source predictor.

3D-BBDA assumes a closed-set adaptation setting in which the source and target domains share the same class label space. The evaluation scripts load frozen source checkpoints locally to emulate a black-box predictor; source-model weights and features are not required by the adaptation algorithm itself. Ground-truth target labels are used to calculate evaluation metrics, not to construct the target prototypes or alignment.

## Installation

### 1. Environment

The experiments in the paper were conducted with PyTorch on an NVIDIA A100 GPU (80 GB). The supplied environment snapshot, `requirements_tt3d_env.txt`, records PyTorch 1.8.2 with CUDA 11.1, NumPy 1.24.4, SciPy 1.10.1, scikit-learn 1.3.2, and Open3D 0.13.0.

From the repository root, create an isolated environment (Python 3.8 is a suggested starting point):

```bash
conda create -n 3d-bbda python=3.8 -y
conda activate 3d-bbda
```

Install a CUDA-enabled PyTorch build compatible with your GPU, CUDA toolkit and compiler. For the original PyTorch version, refer to the [PyTorch previous versions instructions](https://pytorch.org/get-started/previous-versions/). A CUDA toolkit with `nvcc` is needed if compiling the PointNet++ extension.

After installing PyTorch, install the main Python dependencies:

```bash
python -m pip install numpy==1.24.4 scipy==1.10.1 scikit-learn==1.3.2 \
    h5py==3.11.0 open3d==0.13.0 opencv-python==4.10.0.84 \
    tqdm==4.66.5 PyYAML easydict
```

### 2. PointNet++ CUDA operators

PointNN uses the `pointnet2_ops` package. If it is not already installed, build the extension from the included implementation:

```bash
python -m pip install --no-build-isolation ./models/utils/Pointnet2_PyTorch/pointnet2_ops_lib
```

Verify the environment:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "from pointnet2_ops import pointnet2_utils; print('PointNet++ operators loaded')"
```

> The dependency commands are a starting point derived from the imports and environment snapshot, not a tested lockfile. The full `requirements_tt3d_env.txt` contains additional experimental dependencies and legacy pins. The included PointNet++ build configuration may require adjustment for newer CUDA architectures. Use the nested PointNet++ setup rather than the root `setup.py`, whose referenced extension source directory is not included in the supplied archive.

## Datasets

3D-BBDA is evaluated on the following four corruption benchmarks at severity level 5:

| Dataset | Classes | Corruptions | Source backbones reported in the paper |
| :--- | ---: | ---: | :--- |
| ModelNet-40C | 40 | 15 | PointNet, GDANet |
| ScanObjectNN-C | 15 | 15 | PointNet, GDANet |
| ShapeNet-C | 55 | 13 | PointNet, GDANet |
| SydneyUrban-C | 14 | 13 | PointNet |

Download or prepare the corrupted target datasets separately using the benchmark protocols described in the paper. The dataset files are not bundled with the supplied code.

The ScanObjectNN-C, ShapeNet-C and SydneyUrban-C loaders read NumPy arrays named `data_<corruption>_<severity>.npy` and `label.npy`. The following is a suggested local layout (use the corresponding benchmark files for each directory):

```text
 data/
 ├── modelnet40_c/
 ├── scanobjectnn_c/
 │   ├── data_gaussian_5.npy
 │   ├── data_uniform_5.npy
 │   ├── ...
 │   └── label.npy
 ├── shapenet_corruption/
 │   ├── data_gaussian_5.npy
 │   ├── ...
 │   └── label.npy
 └── SydneyUrban_corruption/
     ├── data_gaussian_5.npy
     ├── ...
     └── label.npy
```

The point cloud arrays should contain XYZ coordinates in sample-major order, with corresponding class indices in `label.npy`. Use 1024 points per sample for the reported setting. ShapeNet-C and SydneyUrban-C loaders truncate clouds to 1024 points by default; ensure the other datasets have the expected point count. Keep the point clouds and labels in the same sample order.

Update the `test_data_path` defaults or pass the corresponding local directory to the dataset constructor in each evaluation script:

| Dataset | Loader file | Dataset class | Suggested local directory |
| :--- | :--- | :--- | :--- |
| ModelNet-40C | `datasets/data_mn40.py` (required, missing from archive) | `ModelNet40C` | `./data/modelnet40_c/` |
| ScanObjectNN-C | `datasets/data_scan.py` | `ScanObjectNNC` | `./data/scanobjectnn_c/` |
| ShapeNet-C | `datasets/data_shapenetv2.py` | `ShapeNetC` | `./data/shapenet_corruption/` |
| SydneyUrban-C | `datasets/data_SydneyUrban.py` | `SydneyUrbanC` | `./data/SydneyUrban_corruption/` |

For example, in `3D_BBDA_scan.py`, replace the dataset construction with:

```python
ScanObjectNNC(split='test', test_data_path='./data/scanobjectnn_c/',
              corruption=i, severity=5)
```

The corruption order starts with `gaussian` to initialize the Gaussian prototype prior. Preserve this order when running the benchmark scripts.

## Pre-trained Source Models

The evaluation scripts expect the following checkpoint names relative to the repository root. Use the source checkpoints corresponding to each dataset and backbone; the directories in the supplied archive are empty.

| Dataset | PointNet checkpoint | GDANet checkpoint |
| :--- | :--- | :--- |
| ModelNet-40C | `checkpoint/pointnet.pth` | `checkpoint/GDANet.t7` |
| ScanObjectNN-C | `checkpoint_scan/pointnet.pth` | `checkpoint_scan/GDANet.t7` |
| ShapeNet-C | `checkpoint_shapenet/pointnet_trained.pth` | `checkpoint_shapenet/GDANet.t7` |
| SydneyUrban-C | `checkpoint_SydneyUrban/pointnet_trained_199.pth` | `checkpoint_SydneyUrban/GDANet.t7` |

Use checkpoints with state-dictionary formats compatible with the respective source model loaders. Source model training is separate from the proposed adaptation procedure. No source training data or retraining is needed for 3D-BBDA once source predictions are available.

## Evaluation

After installing the dependencies, restoring the missing ModelNet-40C loader, configuring the dataset paths and placing the checkpoints, run the following commands from the repository root.

Set the Python search path to resolve the bundled GDANet utility module (alternatively, replace the machine-specific imports in `models/GDANet_cls*.py` with package-relative imports):

```bash
export PYTHONPATH="$PWD/models${PYTHONPATH:+:$PYTHONPATH}"
```

### ModelNet-40C

```bash
python 3D_BBDA_mn40.py --pth pointnet
python 3D_BBDA_mn40.py --pth GDANet
```

### ScanObjectNN-C

```bash
python 3D_BBDA_scan.py --pth pointnet
python 3D_BBDA_scan.py --pth GDANet
```

### ShapeNet-C

```bash
python 3D_BBDA_shapenet.py --pth pointnet
python 3D_BBDA_shapenet.py --pth GDANet
```

### SydneyUrban-C

```bash
python 3D_BBDA_SydneyUrban.py --pth pointnet --lambda_V 0.05
```

An additional GDANet evaluation configuration is provided in `run.sh`, but is not part of the SydneyUrban-C results reported in Table 5:

```bash
python 3D_BBDA_SydneyUrban.py --pth GDANet --lambda_V 0.3
```

### Run all configurations

```bash
bash run.sh
```

### Configuration

| Argument / setting | Default | Description |
| :--- | ---: | :--- |
| `--pth` | `pointnet` | Source backbone (`pointnet` or `GDANet` for the reported experiments) |
| `--load_bz` | 24 | Data-loading mini-batch size |
| `--points` | 1024 | PointNN input point count |
| `--stages` | 3 | Number of PointNN stages |
| `--dim` | 72 | Initial embedding dimension |
| `--k` | 120 | Number of nearest neighbors |
| `--alpha` | 1000 | PointNN positional encoding parameter |
| `--beta` | 100 | PointNN positional encoding parameter |
| `--gamma` | 205 | Scaling factor for similarity-based alignment logits |
| Alignment block size | 128 | Number of target samples per subspace alignment block (set in code) |
| Corruption severity | 5 | Set in dataset loaders |

The target prototype memory is constructed after accumulating features and pseudo-labels across the target buffer, rather than separately for each loading mini-batch. Shared-subspace alignment is subsequently performed in blocks of 128 samples.

Fusion weights used by the provided scripts:

| Dataset | PointNet ($\lambda$) | GDANet ($\lambda$) |
| :--- | ---: | ---: |
| ModelNet-40C | 0.10 | 0.10 |
| ScanObjectNN-C | 0.20 | 0.20 |
| ShapeNet-C | 0.05 | 0.30 |
| SydneyUrban-C | 0.05 | 0.30 (additional configuration) |

The effective weight is hard-coded as `p` in the ModelNet-40C, ScanObjectNN-C and ShapeNet-C scripts. Although the ModelNet-40C parser accepts `--lambda_V`, its current fusion implementation uses `p = 0.1`. SydneyUrban-C uses the `--lambda_V` argument directly. The values above are fixed during adaptation.

The scripts print source-only and adapted classification errors for each corruption, followed by their mean errors. In the current scripts, the adapted per-corruption output still uses the legacy label `BFTT3D's ... classification error`; the `Mean classification error mixed` line reports the 3D-BBDA fused prediction error.

## Results

**Mean classification error (%) at corruption severity 5; lower is better.** The numbers below are taken from Tables 2–5 of the paper (source backbones trained from scratch on their corresponding clean source training sets), not from a new execution of the released scripts.

| Dataset | Backbone | Source-only | BFTT3D | 3D-BBDA (Ours) | Error reduction vs. Source-only (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ModelNet-40C | PointNet | 35.88 | 33.78 | **32.08** | 3.80 |
| ModelNet-40C | GDANet | 34.03 | 32.36 | **29.62** | 4.41 |
| ScanObjectNN-C | PointNet | 60.30 | 59.98 | **59.48** | 0.82 |
| ScanObjectNN-C | GDANet | 66.16 | 66.12 | **65.64** | 0.52 |
| ShapeNet-C | PointNet | 35.86 | 33.40 | **32.74** | 3.12 |
| ShapeNet-C | GDANet | 23.74 | 40.12 | **22.85** | 0.89 |
| SydneyUrban-C | PointNet | 73.40 | 73.33 | **72.42** | 0.98 |

3D-BBDA achieves lower mean classification error than Source-only and BFTT3D across all seven reported dataset–backbone configurations, while avoiding source-data access and gradient-based adaptation.

For per-corruption results, ablation studies, calibration analysis and additional experiments, refer to the paper and [project page](https://visdomlab.github.io/3D_BBDA).

## Repository Structure

```text
3D_BBDA/
├── 3D_BBDA_mn40.py                # ModelNet-40C evaluation
├── 3D_BBDA_scan.py                # ScanObjectNN-C evaluation
├── 3D_BBDA_shapenet.py            # ShapeNet-C evaluation
├── 3D_BBDA_SydneyUrban.py         # SydneyUrban-C evaluation
├── source_run_BFTT3D_*.py          # BFTT3D baseline scripts
├── datasets/                     # Dataset loaders
├── models/                       # PointNN, source backbones and CUDA operators
├── utils/
│   ├── TCA.py                    # Shared-subspace alignment
│   └── setup.py                  # Model setup utilities
├── utils_nn.py                   # Evaluation and utility functions
├── pc_utils.py                   # Point cloud utilities
├── checkpoint/                   # ModelNet-40C source checkpoints
├── checkpoint_scan/              # ScanObjectNN-C source checkpoints
├── checkpoint_shapenet/          # ShapeNet-C source checkpoints
├── checkpoint_SydneyUrban/       # SydneyUrban-C source checkpoints
├── requirements_tt3d_env.txt     # Original environment snapshot
├── run.sh                        # Benchmark evaluation commands
└── README.md
```

The `source_run_BFTT3D_*.py` files are provided for comparison with the source-data-dependent BFTT3D baseline. They are not required for the 3D-BBDA adaptation pipeline.

## Reproducibility Notes

- Dataset downloads and pretrained checkpoint files must be supplied separately. The current archive also needs the missing `datasets/data_mn40.py` module restored before ModelNet-40C evaluation.
- The current evaluation scripts use `drop_last=True` during data loading. Consequently, incomplete final loading mini-batches are excluded; changing this setting may alter the reported errors.
- The current scripts separately call PointNN for feature memory and test features. The source predictor is queried once per loading batch; the implementation does not literally reuse a single PointNN forward pass.
- The current ModelNet-40C script appends all Gaussian prototypes in addition to its missing-class completion; some other scripts append missing-class prototypes in more than one branch. Check these implementation details against the exact experimental version before claiming numerical reproduction of the paper's missing-class-only protocol.
- The commands above have been documented by inspecting the supplied source files; full end-to-end evaluation has not been verified on the supplied archive.

## Citation

If you find our work useful in your research, please cite:

```bibtex
@inproceedings{rai2027_3dbbda,
  title     = {3D-BBDA: Backpropagation-Free Black-Box Domain Adaptation for Robust 3D Point Cloud Recognition},
  author    = {Rai, Shivangi and Jangid, Kunal and Kumar, Vaibhav and Kurmi, Vinod K},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements

Our implementation builds upon the non-parametric point cloud feature extraction of PointNN and the backpropagation-free test-time adaptation framework BFTT3D. We thank the authors of these methods, the source backbone implementations (PointNet and GDANet), and the benchmark dataset providers for making their research resources available.

## Contact

For questions regarding the paper or implementation, please open a GitHub issue or contact:

- Shivangi Rai — [shivangir23@iiserb.ac.in](mailto:shivangir23@iiserb.ac.in)
- Kunal Jangid — [kunal24@iiserb.ac.in](mailto:kunal24@iiserb.ac.in)
- Vaibhav Kumar (corresponding author) — [vaibhav@iiserb.ac.in](mailto:vaibhav@iiserb.ac.in)
