# Regression Refinement

## 🎯 Overview

Regression Refinement is a Python implementation of [**RankRefine**](https://arxiv.org/abs/2508.16495) (**NeurIPS 2025**) and [**RankRefine++**](https://openreview.net/forum?id=b2tBRLic4V) (**ICLR 2026**). Regression Refinement improves regression predictions by incorporating pairwise ranking information obtained from an external ranker.

Both RankRefine and RankRefine++ work when we have:
1. A regression model with predictions and uncertainties
2. A small reference set with known values
3. Access to pairwise ranking information (e.g., "molecule A has higher solubility than molecule B"). This pairwise ranking information can be obtained from domain experts or a general-purpose LLM.

## 📦 Installation

### From Source
```bash
conda create -n regref python=3.10
conda activate regref
git clone https://github.com/ktirta/regref.git
cd regref
pip install . 
```

## 🧪 Running Experiments

### Full Benchmark Experiment
```
python experiment.py
```

or

```python
from experiment import RankRefineExperiment
from config import DEFAULT_CONFIG

# Initialize experiment
experiment = RankRefineExperiment(config=DEFAULT_CONFIG)

# Run comparison across all methods and datasets
results = experiment.run_method_comparison_experiment()
```

### Custom Configuration
```python
from config import ExperimentConfig

# Create custom configuration
config = ExperimentConfig(
    dataset_names=['Clearance_Hepatocyte_AZ', 'Solubility_AqSolDB', 'PPBR_AZ', 'Caco2_Wang'],
    ranker_accuracies=[0.6, 0.7, 0.8, 0.9],
    random_seeds=[0, 1, 2],
    k_values=[5, 10, 15]
)

experiment = RankRefineExperiment(config=config)
results = experiment.run_method_comparison_experiment()
```


## 📝 Citation

If you use RankRefine or RankRefine++ in your research, please cite:

```bibtex
@inproceedings{
wijaya2025post,
title={Post Hoc Regression Refinement via Pairwise Rankings},
author={Kevin Tirta Wijaya and Michael Sun and Minghao Guo and Hans-peter Seidel and Wojciech Matusik and Vahid Babaei},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year={2025},
url={https://openreview.net/forum?id=CmKar1zptJ}
}
```

```bibtex
@inproceedings{
wijaya2026bayesian,
title={Bayesian Post Training Enhancement of Regression Models with Calibrated Rankings},
author={Kevin Tirta Wijaya and Bing Xu Hu and Hans-peter Seidel and Wojciech Matusik and Vahid Babaei},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=b2tBRLic4V}
}
```
