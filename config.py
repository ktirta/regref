from typing import List, Dict, Any
from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    """Configuration class for RankRefine experiments."""
    
    # Random seeds for reproducibility
    # random_seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4]) # dataclass can't have mutable defaults in declaration, so use a lambda
    random_seeds: List[int] = field(default_factory=lambda: [0, 1, 2]) # dataclass can't have mutable defaults in declaration, so use a lambda
    
    # TDC ADME datasets to evaluate
    dataset_names: List[str] = field(default_factory=lambda: [
        'PPBR_AZ', 
        'Clearance_Hepatocyte_AZ', 
        'Clearance_Microsome_AZ', 
        'Caco2_Wang', 
        'VDss_Lombardo', 
        'Half_Life_Obach', 
        'HydrationFreeEnergy_FreeSolv', 
        'Lipophilicity_AstraZeneca', 
        'Solubility_AqSolDB'
    ])

    ranker_accuracies: List[float] = field(default_factory=lambda: [
        0.5, 0.6, 0.7, 0.80, 0.90, 1.0
    ]) 
    
    # Number of reference samples for comparison
    k_values: List[int] = field(default_factory=lambda: [3, 7, 10, 20, 30, 40, 50, 80, 100]) 

    # Number of test samples at maximum
    max_test_size: int = 100  # Limit test set size for faster experiments
    
    
    # Model configuration
    n_train_samples: int = 50  # Number of samples to use for training

    rf_n_estimators: int = 100  # Random Forest estimators
    fingerprint_radius: int = 4  # Morgan fingerprint radius
    fingerprint_bits: int = 2048  # Number of bits in fingerprint
    
    # RankRefine algorithm parameters
    c_scale: float = 3.0  # Confidence scaling factor
    
    # Output configuration
    results_dir: str = "./results/rankrefine"
    plot_figsize: tuple = (10, 6)
    plot_dpi: int = 300
    


# Default configuration instance
DEFAULT_CONFIG = ExperimentConfig()
