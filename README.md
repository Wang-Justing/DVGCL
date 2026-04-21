# DVGCL: Dual Variational Graph Contrastive Learning for Social Recommendation

This repository provides the official PyTorch implementation of our paper:
**[Dual variational graph contrastive learning for social recommendation](https://doi.org/10.1016/j.knosys.2025.114132)** (Knowledge-Based Systems, 2025).

The implementation is built upon the highly-extensible self-supervised recommendation framework [SELFRec](https://github.com/Coder-Yu/SELFRec).

## 📝 Introduction

DVGCL (Dual Variational Graph Contrastive Learning) focuses on enhancing social recommendation systems by synergizing dual variational graph auto-encoders with contrastive learning. By effectively distinguishing and utilizing user-item interactions and social networks, the model is designed to alleviate data sparsity and cold-start problems in traditional recommendation systems.

## ⚙️ Environment Requirement

The code has been tested running under Python 3.x. The required packages are as follows:

- `torch >= 1.7.0`
- `numba == 0.53.1`
- `numpy == 1.20.3`
- `scipy == 1.6.2`
- `tensorflow == 1.14.0`

To install the dependencies, simply run:

```bash
pip install -r requirements.txt
```

## 🚀 Usage

### 1. Data Preparation

Make sure your social recommendation datasets (e.g., Ciao, Yelp, LastFM) are appropriately formatted and placed in the `dataset/` directory.

### 2. Model Configuration

Hyperparameters for DVGCL are configured in the `conf/DVGCL.conf` file. You can adjust the dataset path and model hyperparameters there. Key settings include:

```text
DVGCL=-n_layer 2 -lambda 0.01 -temperature 0.1
```

### 3. Run the Model

You can start training and testing the model by running the `main.py` entry point:

```bash
python main.py
```

When prompted with `Please enter the model you want to run:`, simply type:

```text
DVGCL
```

*(Note: The repository also includes baseline and other self-supervised models available in the SELFRec framework, which can be run similarly.)*

## 📚 Citation

If you find this work helpful to your research, please consider citing our paper:

```bibtex
@article{wang2025dual,
  title={Dual variational graph contrastive learning for social recommendation},
  author={Wang, Yifan and Xiong, F. and Zhang, Z. and others},
  journal={Knowledge-Based Systems},
  pages={114132},
  year={2025},
  publisher={Elsevier}
}
```

## 🙏 Acknowledgements

This project is deeply indebted to the wonderful framework [SELFRec](https://github.com/Coder-Yu/SELFRec). We express our sincere gratitude to the original authors for their open-source contributions.
