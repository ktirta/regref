import os
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

from config import ExperimentConfig, DEFAULT_CONFIG
from regref.data_utils import MolecularDataProcessor
from regref.refiner import RankRefine, RankRefinePP, ProjectionRefiner
from regref.sampler import ReferenceSampler
from regref.predictive_model import OracleRanker, RegressionModel
from regref.visualization import ResultVisualizer

def create_method_config(refiner_type, sampling_method, **params):
    return {
        'refiner': refiner_type,
        'sampling': sampling_method,
        'params': params
    }

# Core method configurations
CORE_METHODS = {
    'RankRefinePP': create_method_config('RankRefinePP', 'random', use_soft_gating=True, prior_type='flat'),
    'RankRefine': create_method_config('RankRefine', 'random', confidence_scale=3.0),
    'Projection': create_method_config('Projection', 'random'),
}

CONFIG = ExperimentConfig(
    dataset_names=[
        'PPBR_AZ', 
        'Clearance_Hepatocyte_AZ', 
        'Clearance_Microsome_AZ', 
        'Caco2_Wang', 
        'VDss_Lombardo', 
        'Half_Life_Obach', 
        'HydrationFreeEnergy_FreeSolv', 
        'Lipophilicity_AstraZeneca', 
        'Solubility_AqSolDB'
    ],
    random_seeds=[0, 1, 2, 3, 4], # Multiple random seeds for n cross validation  
    ranker_accuracies=[0.5,  0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0], 
    k_values=[10, 20, 30, 40, 50],
    max_test_size=100,  
    n_train_samples=50, 
    results_dir="./results/rankrefinePP"
)

# Default methods for quick testing
EVALUATED_METHODS = CORE_METHODS

class RankRefineExperiment:
    
    def __init__(self, config: ExperimentConfig = None, methods: Dict[str, Dict] = None, experiment_tag: str = None):
        """Initialize experiment with configuration and method selection."""
        self.config = config or DEFAULT_CONFIG
        self.results_dir = os.path.join(self.config.results_dir, experiment_tag) if experiment_tag else self.config.results_dir
        self.methods = methods or CORE_METHODS
        self.method_names = ['Baseline'] + list(self.methods.keys())
        
        # Create results directory and initialize components
        os.makedirs(self.results_dir, exist_ok=True)
        self.data_processor = MolecularDataProcessor()
        self.visualizer = ResultVisualizer(figsize=self.config.plot_figsize, dpi=self.config.plot_dpi)
        self.all_results = {}
        
        print(f"Initialized experiment with {len(self.methods)} methods in {self.results_dir}")
        for name, config in self.methods.items():
            print(f"  • {name}: {config['refiner']} + {config['sampling']}")

    def _create_refiners(self) -> Dict[str, Any]:
        """Create refiner instances based on method configurations."""
        refiners = {}
        for method_name, method_config in self.methods.items():
            refiner_type = method_config['refiner']
            params = method_config.get('params', {})
            
            if refiner_type == 'Projection':
                refiners[method_name] = ProjectionRefiner(**params)
            elif refiner_type == 'RankRefinePP':
                refiners[method_name] = RankRefinePP(**params)
            elif refiner_type in ['RankRefine', 'IVW']:
                refiners[method_name] = RankRefine(**params)
            else:
                # Default to RankRefine for backward compatibility
                refiners[method_name] = RankRefine(**params)
                
        return refiners
    
    def _select_references(self, method_name: str, y_train: np.ndarray, k: int, 
                          regression_pred: float = None, regression_uncertainty: float = None,
                          random_seed: int = None) -> np.ndarray:
        """Select reference samples based on the method's sampling strategy."""
        sampling_method = self.methods[method_name]['sampling']
        
        sampling_map = {
            'random': lambda: ReferenceSampler.random_sampling(y_train, k, random_seed),
        }
        
        return sampling_map[sampling_method]()
    
    def _apply_refinement(self, method_name: str, refiner: Any, y_pred: float, 
                         y_uncertainty: float, comparisons: np.ndarray, random_refs: np.ndarray, ranker_accuracy: float) -> float:
        """Apply refinement based on refiner type."""
        refiner_type = self.methods[method_name]['refiner']
        pairwise_ranks = [int(bool(comp)) for comp in comparisons]

        if refiner_type in ['Projection']:
            return refiner.refine_prediction(y_pred, reference_values=random_refs.tolist(), pairwise_ranks=pairwise_ranks)
        
        elif refiner_type == 'RankRefinePP':
            # RankRefinePP expects numpy arrays, not lists
            return refiner.refine_prediction(
                y_hat_0=y_pred,
                sigma_reg=y_uncertainty,
                y_refs=random_refs,  # Already a numpy array
                ranks=np.array(pairwise_ranks),
                ranker_accuracy=ranker_accuracy
            )
        
        elif refiner_type in ['RankRefine', 'IVW']:
            return refiner.refine_prediction(y_pred, y_uncertainty,
                                           reference_values=random_refs.tolist(), pairwise_ranks=pairwise_ranks)

    def _load_and_split_dataset(self, dataset_name: str, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load and split dataset with given seed."""
        # Load data using correct API
        full_df, splits = self.data_processor.load_dataset(dataset_name)            
        print(f"Loaded {len(full_df)} samples for {dataset_name}")
        
        # Resplit data for desired training size
        resplit_data = self.data_processor.resplit_data(
            splits['train'], splits['valid'], splits['test'],
            n_samples=min(self.config.n_train_samples, len(splits['train'])),  # Limit training size
            random_seed=seed
        )
        
        # Featurize the splits
        processed_data = self.data_processor.featurize_splits(resplit_data, dataset_name)
        
        # Extract features and targets
        X_train = processed_data['train']['fingerprints']
        y_train = processed_data['train']['y']
        X_test = processed_data['test']['fingerprints']
        y_test = processed_data['test']['y']
        
        # Limit test set size
        if len(X_test) > self.config.max_test_size:
            np.random.seed(seed)
            indices = np.random.choice(len(X_test), self.config.max_test_size, replace=False)
            X_test, y_test = X_test[indices], y_test[indices]
        
        print(f"Split: {len(X_train)} train, {len(X_test)} test samples")
        return X_train, X_test, y_train, y_test

    def _train_baseline_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                            X_test: np.ndarray, y_test: np.ndarray, seed: int) -> Tuple[float, np.ndarray, np.ndarray]:
        """Train baseline model and return MAE, predictions, and uncertainties."""
        model = RegressionModel(
            model_type='random_forest', 
            n_estimators=self.config.rf_n_estimators, 
            random_state=seed
        )
        model.fit(X_train, y_train)
        y_pred, y_uncertainty = model.predict_with_uncertainty(X_test)
        baseline_mae = mean_absolute_error(y_test, y_pred)
        return baseline_mae, y_pred, y_uncertainty

    def _run_refinement_experiment(self, refiners: Dict[str, Any], y_pred: np.ndarray, 
                                 y_uncertainty: np.ndarray, y_test: np.ndarray, y_train: np.ndarray,
                                 k_actual: int, accuracy: float, seed: int, baseline_mae: float) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
        """Run refinement experiment for all methods and return MAEs and predictions."""
        oracle = OracleRanker(accuracy=accuracy, random_seed=seed)
        
        method_maes = {'Baseline': baseline_mae}
        method_predictions = {'Baseline': y_pred.tolist()}  # Store all predictions
        
        # Test each refinement method
        for method_name, refiner in refiners.items():
            refined_preds = []
            
            for i in range(len(y_test)):
                # Reference selection based on method configuration
                sampling_seed = seed + i + int(accuracy * 1000) + k_actual
                
                random_refs = self._select_references(
                    method_name, y_train, k_actual,
                    regression_pred=y_pred[i],
                    regression_uncertainty=y_uncertainty[i], 
                    random_seed=sampling_seed
                )
                
                # Get oracle comparisons
                comparisons = oracle.compare_with_references(
                    np.array([y_test[i]]), random_refs
                )[0]
                
                # Apply refinement
                refined_pred = self._apply_refinement(
                    method_name, refiner, y_pred[i], y_uncertainty[i], comparisons, random_refs, accuracy
                )
                refined_preds.append(refined_pred)
            
            method_maes[method_name] = mean_absolute_error(y_test, refined_preds)
            method_predictions[method_name] = refined_preds
        
        return method_maes, method_predictions

    def run_method_comparison_experiment(self, dataset_name: str = None) -> Dict[str, Any]:
        """
        Run a comparison between refinement methods and sampling strategies.
        
        Args:
            dataset_name: Specific dataset to test, or None for all datasets
            
        Returns:
            Dictionary containing results for all methods and datasets
        """
        print("Running Flexible Method Comparison Experiment")
        print("=" * 60)
        print(f"Testing {len(self.methods)} method combinations:")
        for name, config in self.methods.items():
            print(f"  • {name}: {config['refiner']} + {config['sampling']} sampling")
        print()
        
        # Determine datasets to process
        datasets = [dataset_name] if dataset_name else self.config.dataset_names        
        
        # Test parameters
        test_accuracies = self.config.ranker_accuracies
        k_refs = self.config.k_values
        
        method_results = {}
        
        for dataset in datasets:
            print(f"\nProcessing {dataset}")
            print("-" * 40)
            
            try:
                # Load and prepare data
                dataset_results = self._prepare_dataset_for_comparison(
                    dataset, test_accuracies, k_refs
                )
                
                if dataset_results:
                    method_results[dataset] = dataset_results
                    print(f"{dataset} completed successfully")
                else:
                    print(f"{dataset} failed")
                    
            except Exception as e:
                print(f"Error processing {dataset}: {e}")
                continue
        
        # Generate comprehensive visualization
        self._visualize_method_comparison(method_results, test_accuracies)
        
        return method_results
    
    def _prepare_dataset_for_comparison(
        self, dataset_name: str, accuracies: List[float], k_refs_list: List[int]
    ) -> Optional[Dict[str, Any]]:
        """Prepare dataset and run method comparison across all k_refs values."""
        
        # Results structure: {method: {k_val: {accuracy: [seeds_results]}}}
        all_results = {}
        for method in self.method_names:
            all_results[method] = {}
            for k_refs in k_refs_list:
                all_results[method][k_refs] = {}
                for accuracy in accuracies:
                    all_results[method][k_refs][accuracy] = []
        
        # Use random seeds from config for complete experiment repetition
        random_seeds = self.config.random_seeds
        n_seeds = len(random_seeds)
        
        print(f"Running experiments with {n_seeds} seeds across {len(k_refs_list)} k-values...")
        print(f"Random seeds: {random_seeds}")
        print(f"K-values: {k_refs_list}")
        print(f"Oracle accuracies: {len(accuracies)} values")
        
        try:
            # Run complete experiment for each random seed
            for seed_idx, seed in enumerate(random_seeds):
                print(f"\nSeed {seed_idx+1}/{n_seeds}: {seed}")
                
                # Load and split dataset with current seed
                X_train, X_test, y_train, y_test = self._load_and_split_dataset(
                    dataset_name, seed
                )

                
                if X_train is None:
                    print(f"Failed to load dataset {dataset_name}")
                    return None
                
                # Train baseline model and get predictions
                baseline_mae, y_pred, y_uncertainty = self._train_baseline_model(
                    X_train, y_train, X_test, y_test, seed
                )
                
                # Initialize refiners
                refiners = self._create_refiners()

                # Set temperature for refiners that support calibration
                for ref_name, refiner in refiners.items():
                    try:
                        # Check if refiner has calibration method (RankRefinePP)
                        if hasattr(refiner, 'calibrate_bt_temperature'):
                            refiner.calibrate_bt_temperature(y_train)
                            print(f"  Temperature calibrated for {ref_name}")
                    except Exception as e:
                        print(f"  Warning: Could not calibrate temperature for {ref_name}: {e}")

                print(f"  Baseline MAE = {baseline_mae:.4f}, Train={len(X_train)}, Test={len(X_test)}")
                                
                # Run experiments for each k_refs value
                for k_idx, k_refs in enumerate(k_refs_list):
                    k_actual = min(k_refs, len(y_train) - 1)
                    if k_actual != k_refs and seed_idx == 0:
                        print(f"    Warning: k_refs reduced to {k_actual} due to training set size")
                    
                    # Test across oracle accuracies
                    for acc_idx, accuracy in enumerate(accuracies):
                        method_maes, method_predictions = self._run_refinement_experiment(
                            refiners, y_pred, y_uncertainty, y_test, y_train, 
                            k_actual, accuracy, seed, baseline_mae
                        )
                        
                        
                        # Store results
                        all_results['Baseline'][k_refs][accuracy].append(1.0)
                        for method in self.methods.keys():
                            if method in method_maes:
                                beta = method_maes[method] / baseline_mae
                                all_results[method][k_refs][accuracy].append(beta)
            
            # Convert to mean/std format for visualization
            results_summary = self._compute_statistics(all_results, k_refs_list, accuracies)
            
            print(f"\nCompleted benchmarking across all seeds and k-values")           
            # Save results to file (including prediction data)
            self._save_results_to_file(results_summary, k_refs_list, accuracies, dataset_name)
            
            # Store dataset info for potential future use
            results_summary['_dataset_info'] = {
                'y_test': y_test,
                'y_pred_baseline': y_pred,
                'baseline_mae': baseline_mae
            }
            
            return results_summary
            
        except Exception as e:
            print(f"Error preparing {dataset_name}: {e}")
            return None
    
    def _compute_statistics(self, all_results: Dict, k_refs_list: List[int], accuracies: List[float]) -> Dict[str, Any]:
        """Convert raw results to mean/std statistics for visualization."""
        stats_results = {}
        
        for method in all_results.keys():
            stats_results[method] = {
                'means': {},  # {k_val: [means for each accuracy]}
                'stds': {}    # {k_val: [stds for each accuracy]}
            }
            
            for k_refs in k_refs_list:
                means_for_k = []
                stds_for_k = []
                
                for accuracy in accuracies:
                    values = all_results[method][k_refs][accuracy]
                    means_for_k.append(np.mean(values))
                    stds_for_k.append(np.std(values))
                
                stats_results[method]['means'][k_refs] = means_for_k
                stats_results[method]['stds'][k_refs] = stds_for_k
        
        # Store metadata
        stats_results['_metadata'] = {
            'k_values': k_refs_list,
            'accuracies': accuracies
        }
        
        return stats_results
    
    
    def _save_results_to_file(self, results: Dict, k_refs_list: List[int], accuracies: List[float], 
                              dataset_name: str = None) -> str:
        """Save results to CSV file and optionally save prediction data to a second CSV file."""
        import datetime
        import csv
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"rankrefine_results_{dataset_name}_{timestamp}.csv" if dataset_name else f"rankrefine_results_{timestamp}.csv"
        filepath = os.path.join(self.results_dir, filename)
        
        # Prepare CSV data for main results
        header = ['Method', 'K_Value', 'Ranker_Accuracy', 'Performance_Beta', 'Performance_Std']
        csv_data = [header]
        
        for method in self.method_names:
            if method not in results or 'means' not in results[method]:
                continue
                
            for k_val in k_refs_list:
                if k_val not in results[method]['means']:
                    continue
                    
                means = results[method]['means'][k_val]
                stds = results[method]['stds'][k_val]
                
                for i, accuracy in enumerate(accuracies):
                    if i < len(means):
                        csv_data.append([method, k_val, accuracy, f"{means[i]:.6f}", f"{stds[i]:.6f}"])
        
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            csv.writer(csvfile).writerows(csv_data)
        
        print(f"📁 Results saved to: {filepath}")
        
        
        return filepath
    
    
    def _visualize_method_comparison(self, results: Dict[str, Any], accuracies: List[float]):
        """Create visualization of method comparison with std shading."""
        if not results:
            return
            
        # Get k-values from first dataset
        first_dataset = next(iter([k for k in results.keys() if k != '_metadata']))
        k_values = results[first_dataset]['_metadata']['k_values'] if '_metadata' in results[first_dataset] else self.config.k_values
        accuracies_used = results[first_dataset]['_metadata']['accuracies'] if '_metadata' in results[first_dataset] else accuracies
        
        # Color palette for methods
        colors = ["#060606", '#E74C3C', '#8E44AD', "#FFAE00FF", '#3498DB', "#07E162", "#BDC007", "#FF92E7", "#09EAFF", "#17A387"]
        
        # Count actual datasets (excluding metadata)
        n_datasets = len([k for k in results.keys() if k != '_metadata'])
        
        key_k_values = k_values        
        for k_val in key_k_values:
            # Calculate number of rows needed for 3 columns
            n_cols = 3
            n_rows = int(np.ceil(n_datasets / n_cols))
            
            # Create figure with dynamic grid size
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
            
            # Handle case where we have only one row (axes might not be 2D)
            if n_rows == 1:
                if n_datasets == 1:
                    axes = [axes]  # Single subplot case
                else:
                    axes = axes.reshape(1, -1)  # Make it 2D
            elif n_datasets == 1:
                axes = axes.reshape(-1, 1)  # Single column case
            
            dataset_idx = 0
            for dataset_name, data in results.items():
                if dataset_name == '_metadata':
                    continue
                    
                # Calculate row and column indices
                row_idx = dataset_idx // n_cols
                col_idx = dataset_idx % n_cols
                
                # Get the appropriate axis
                if n_rows == 1 and n_cols == 1:
                    ax = axes[0]  # Single subplot
                elif n_rows == 1:
                    ax = axes[col_idx]  # Single row
                elif n_cols == 1:
                    ax = axes[row_idx]  # Single column
                else:
                    ax = axes[row_idx, col_idx]  # Multi-dimensional
                
                # Plot each method with error bars
                for i, method in enumerate(self.method_names):
                    if method in data and 'means' in data[method] and k_val in data[method]['means']:
                        means = data[method]['means'][k_val]
                        stds = data[method]['stds'][k_val]
                        
                        if len(means) == len(accuracies_used):
                            ax.plot(accuracies_used, means, 'o-', color=colors[i % len(colors)], 
                                   label=method, linewidth=2, markersize=4)
                            ax.fill_between(accuracies_used, 
                                          np.array(means) - np.array(stds),
                                          np.array(means) + np.array(stds),
                                          color=colors[i % len(colors)], alpha=0.2)
                
                ax.set_xlabel('Oracle Accuracy')
                ax.set_ylabel('MAE Ratio (β)')
                ax.set_title(f'{dataset_name} (k={k_val})')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_ylim(0, 1.2)
                dataset_idx += 1
            
            # Hide unused subplots
            total_subplots = n_rows * n_cols
            for idx in range(n_datasets, total_subplots):
                row_idx = idx // n_cols
                col_idx = idx % n_cols
                
                if n_rows == 1 and n_cols == 1:
                    continue  # No unused plots in single subplot case
                elif n_rows == 1:
                    axes[col_idx].set_visible(False)
                elif n_cols == 1:
                    axes[row_idx].set_visible(False)
                else:
                    axes[row_idx, col_idx].set_visible(False)
            
            plt.tight_layout()
            
            save_path = os.path.join(self.results_dir, f'comparison_k{k_val}.png')
            plt.savefig(save_path, dpi=self.config.plot_dpi, bbox_inches='tight')
            plt.close()
            print(f"📊 Method comparison plot saved: {save_path}")


def main():
    """Run RankRefine experiment with simplified configuration."""
    print("RankRefine Experiment")
    print("=" * 40)
    
    # Run experiment with default methods
    experiment = RankRefineExperiment(methods=EVALUATED_METHODS, config = CONFIG)
    
        
    print("\nRunning method comparison...")
    results = experiment.run_method_comparison_experiment()
    print("Experiment completed successfully!")
    print(f"Results saved in: {experiment.results_dir}")
        
if __name__ == "__main__":
    main()
