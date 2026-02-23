import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from scipy import stats


class ResultVisualizer:
   
    def __init__(self, figsize: tuple = (10, 6), dpi: int = 300):
        """
        Initialize the visualizer.
        
        Args:
            figsize: Figure size as (width, height)
            dpi: Resolution for saved figures
        """
        self.figsize = figsize
        self.dpi = dpi
        
        # Set style for better-looking plots
        plt.style.use('default')
        plt.rcParams['figure.dpi'] = dpi
        plt.rcParams['savefig.dpi'] = dpi
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
    
    def plot_results(
        self,
        ranker_accuracies: List[float],
        k_values: List[int],
        refined_means: Dict[int, List[float]],
        refined_stds: Dict[int, List[float]],
        baseline_mean: float,
        baseline_std: float,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
        title_suffix: str = ""
    ) -> plt.Figure:
        """       
        Args:
            ranker_accuracies: List of ranker accuracy values
            k_values: List of k values (number of reference samples)
            refined_means: Dictionary mapping k values to lists of mean β values
            refined_stds: Dictionary mapping k values to lists of std β values  
            baseline_mean: Baseline mean β value (typically 1.0)
            baseline_std: Baseline standard deviation
            save_path: Path to save the figure (optional)
            title: Plot title (optional)
            title_suffix: Additional text for the title (e.g., " (MAP-Smart)")
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Color palette for different k values
        colors = plt.cm.tab10(np.linspace(0, 1, len(k_values)))
        
        # Plot refined results for each k value
        for i, k in enumerate(k_values):
            means = refined_means[k]
            stds = refined_stds[k]
            
            # Main line plot
            ax.plot(
                ranker_accuracies, means, 
                label=f"k = {k}", 
                marker='o', 
                markersize=4, 
                color=colors[i],
                linewidth=2
            )
            
            # Confidence bands
            ax.fill_between(
                ranker_accuracies,
                np.array(means) - np.array(stds),
                np.array(means) + np.array(stds),
                alpha=0.15,
                color=colors[i]
            )
        
        # Add baseline reference
        ax.axhline(
            y=baseline_mean, 
            color='red', 
            linestyle='--', 
            linewidth=2,
            label="Baseline (no refinement)",
            zorder=10
        )
        
        # Add baseline confidence band
        ax.fill_between(
            [min(ranker_accuracies), max(ranker_accuracies)],
            baseline_mean - baseline_std,
            baseline_mean + baseline_std,
            color='red',
            alpha=0.1
        )
        
        # Formatting
        ax.set_xlabel("Ranker Accuracy", fontsize=14)
        ax.set_ylabel(r"$\beta$ (Normalized MAE)", fontsize=14)
        ax.set_xlim(min(ranker_accuracies), max(ranker_accuracies))
        
        # Set x-ticks to show all accuracy values, but limit labels for readability
        if len(ranker_accuracies) > 10:
            tick_indices = np.linspace(0, len(ranker_accuracies)-1, 6, dtype=int)
            ax.set_xticks([ranker_accuracies[i] for i in tick_indices])
        else:
            ax.set_xticks(ranker_accuracies)
        
        ax.legend(loc='best', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Set title with optional suffix
        if title:
            full_title = f"{title}{title_suffix}"
        else:
            full_title = f"RankRefine Results{title_suffix}"
        ax.set_title(full_title, fontsize=16, pad=20)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        return fig
    
    def plot_comparison_heatmap(
        self,
        ranker_accuracies: List[float],
        k_values: List[int], 
        beta_matrix: np.ndarray,
        save_path: Optional[str] = None,
        title: Optional[str] = None
    ) -> plt.Figure:
        """        
        Args:
            ranker_accuracies: List of ranker accuracy values
            k_values: List of k values
            beta_matrix: 2D array of β values (k_values × ranker_accuracies)
            save_path: Path to save the figure (optional)
            title: Plot title (optional)
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create heatmap
        im = ax.imshow(
            beta_matrix, 
            cmap='RdYlBu_r', 
            aspect='auto',
            vmin=0.8, 
            vmax=1.2
        )
        
        # Set ticks and labels
        ax.set_xticks(range(len(ranker_accuracies)))
        ax.set_xticklabels([f"{acc:.2f}" for acc in ranker_accuracies])
        ax.set_yticks(range(len(k_values)))
        ax.set_yticklabels(k_values)
        
        ax.set_xlabel("Ranker Accuracy", fontsize=14)
        ax.set_ylabel("k (Reference Samples)", fontsize=14)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(r"$\beta$ (Normalized MAE)", fontsize=14)
        
        # Add text annotations for better readability
        for i in range(len(k_values)):
            for j in range(len(ranker_accuracies)):
                text = ax.text(
                    j, i, f"{beta_matrix[i, j]:.3f}",
                    ha="center", va="center", 
                    color="white" if beta_matrix[i, j] < 1.0 else "black",
                    fontsize=8
                )
        
        if title:
            ax.set_title(title, fontsize=16, pad=20)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Heatmap saved to: {save_path}")
        
        return fig
    
    def plot_single_k_comparison(
        self,
        ranker_accuracies: List[float],
        beta_values: List[float],
        beta_stds: List[float],
        k_value: int,
        baseline_mean: float = 1.0,
        baseline_std: float = 0.0,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Create a focused plot for a single k value.
        
        Args:
            ranker_accuracies: List of ranker accuracy values
            beta_values: List of β values for this k
            beta_stds: List of β standard deviations
            k_value: The k value being plotted
            baseline_mean: Baseline mean (default 1.0)
            baseline_std: Baseline standard deviation
            save_path: Path to save the figure (optional)
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot refined results
        ax.plot(
            ranker_accuracies, beta_values,
            marker='o', markersize=6, linewidth=3,
            color='blue', label=f"RankRefine (k={k_value})"
        )
        
        # Confidence band
        ax.fill_between(
            ranker_accuracies,
            np.array(beta_values) - np.array(beta_stds),
            np.array(beta_values) + np.array(beta_stds),
            alpha=0.2, color='blue'
        )
        
        # Baseline
        ax.axhline(
            y=baseline_mean, color='red', linestyle='--', 
            linewidth=2, label="Baseline"
        )
        
        if baseline_std > 0:
            ax.fill_between(
                [min(ranker_accuracies), max(ranker_accuracies)],
                baseline_mean - baseline_std,
                baseline_mean + baseline_std,
                color='red', alpha=0.1
            )
        
        ax.set_xlabel("Ranker Accuracy", fontsize=14)
        ax.set_ylabel(r"$\beta$ (Normalized MAE)", fontsize=14)
        ax.set_title(f"RankRefine Performance (k={k_value})", fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Single k plot saved to: {save_path}")
        
        return fig
    
    def plot_label_error_distribution(
        self,
        y_true: np.ndarray,
        y_pred_baseline: np.ndarray,
        y_pred_refined: np.ndarray,
        dataset_name: str = "Dataset",
        method_name: str = "RankRefine",
        n_bins: int = 20,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot the distribution of label values and associated errors before and after refinement.
        
        This function creates a comprehensive visualization showing:
        1. Distribution of true label values
        2. Absolute errors vs label values (before refinement)  
        3. Absolute errors vs label values (after refinement)
        4. Error distribution comparison
        
        Args:
            y_true: True target values
            y_pred_baseline: Baseline predictions (before refinement)
            y_pred_refined: Refined predictions (after refinement)
            dataset_name: Name of the dataset for plot titles
            method_name: Name of the refinement method
            n_bins: Number of bins for histograms
            save_path: Path to save the figure (optional)
            
        Returns:
            matplotlib Figure object
        """
        # Calculate errors
        errors_baseline = np.abs(y_true - y_pred_baseline)
        errors_refined = np.abs(y_true - y_pred_refined)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # Subplot 1: Distribution of true label values
        ax1 = plt.subplot(2, 3, 1)
        ax1.hist(y_true, bins=n_bins, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('True Label Values', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title(f'{dataset_name}: Label Distribution', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add statistics
        mean_val = np.mean(y_true)
        std_val = np.std(y_true)
        ax1.axvline(mean_val, color='red', linestyle='--', alpha=0.8, label=f'Mean: {mean_val:.3f}')
        ax1.axvline(mean_val + std_val, color='orange', linestyle=':', alpha=0.8, label=f'±1σ: {std_val:.3f}')
        ax1.axvline(mean_val - std_val, color='orange', linestyle=':', alpha=0.8)
        ax1.legend(fontsize=10)
        
        # Subplot 2: Errors vs Label Values (Baseline)
        ax2 = plt.subplot(2, 3, 2)
        scatter = ax2.scatter(y_true, errors_baseline, alpha=0.6, c=errors_baseline, 
                             cmap='Reds', s=20, edgecolors='black', linewidth=0.5)
        ax2.set_xlabel('True Label Values', fontsize=12)
        ax2.set_ylabel('Absolute Error (Baseline)', fontsize=12)
        ax2.set_title(f'{dataset_name}: Errors vs Labels (Baseline)', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(y_true, errors_baseline, 1)
        p = np.poly1d(z)
        ax2.plot(y_true, p(y_true), "r--", alpha=0.8, linewidth=2, 
                label=f'Trend: slope={z[0]:.4f}')
        ax2.legend(fontsize=10)
        plt.colorbar(scatter, ax=ax2, label='Error Magnitude')
        
        # Subplot 3: Errors vs Label Values (Refined)  
        ax3 = plt.subplot(2, 3, 3)
        scatter = ax3.scatter(y_true, errors_refined, alpha=0.6, c=errors_refined,
                             cmap='Blues', s=20, edgecolors='black', linewidth=0.5)
        ax3.set_xlabel('True Label Values', fontsize=12)
        ax3.set_ylabel(f'Absolute Error ({method_name})', fontsize=12)
        ax3.set_title(f'{dataset_name}: Errors vs Labels ({method_name})', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(y_true, errors_refined, 1)
        p = np.poly1d(z)
        ax3.plot(y_true, p(y_true), "b--", alpha=0.8, linewidth=2,
                label=f'Trend: slope={z[0]:.4f}')
        ax3.legend(fontsize=10)
        plt.colorbar(scatter, ax=ax3, label='Error Magnitude')
        
        # Calculate beta (error reduction ratio)
        mae_baseline = np.mean(errors_baseline)
        mae_refined = np.mean(errors_refined)
        beta = mae_refined / mae_baseline if mae_baseline > 0 else 1.0
        
        # Subplot 4: Error distribution comparison
        ax4 = plt.subplot(2, 3, 4)
        ax4.hist(errors_baseline, bins=n_bins, alpha=0.7, color='red', 
                label=f'Baseline (MAE: {mae_baseline:.3f})', edgecolor='black')
        ax4.hist(errors_refined, bins=n_bins, alpha=0.7, color='blue',
                label=f'{method_name} (MAE: {mae_refined:.3f})', edgecolor='black')
        ax4.set_xlabel('Absolute Error', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title(f'{dataset_name}: Error Distribution (β = {beta:.3f})', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # Subplot 5: Binned error analysis
        ax5 = plt.subplot(2, 3, 5)
        
        # Create bins based on label values
        label_bins = np.linspace(np.min(y_true), np.max(y_true), n_bins)
        bin_centers = (label_bins[:-1] + label_bins[1:]) / 2
        
        # Calculate mean errors in each bin
        baseline_bin_errors = []
        refined_bin_errors = []
        bin_counts = []
        
        for i in range(len(label_bins) - 1):
            mask = (y_true >= label_bins[i]) & (y_true < label_bins[i + 1])
            if i == len(label_bins) - 2:  # Include the last point
                mask = mask | (y_true == label_bins[i + 1])
            
            if np.sum(mask) > 0:
                baseline_bin_errors.append(np.mean(errors_baseline[mask]))
                refined_bin_errors.append(np.mean(errors_refined[mask]))
                bin_counts.append(np.sum(mask))
            else:
                baseline_bin_errors.append(np.nan)
                refined_bin_errors.append(np.nan)
                bin_counts.append(0)
        
        baseline_bin_errors = np.array(baseline_bin_errors)
        refined_bin_errors = np.array(refined_bin_errors)
        bin_counts = np.array(bin_counts)
        
        # Only plot bins with data
        valid_bins = ~np.isnan(baseline_bin_errors) & (bin_counts > 0)
        
        width = (bin_centers[1] - bin_centers[0]) * 0.4
        ax5.bar(bin_centers[valid_bins] - width/2, baseline_bin_errors[valid_bins], 
               width, label='Baseline', alpha=0.7, color='red', edgecolor='black')
        ax5.bar(bin_centers[valid_bins] + width/2, refined_bin_errors[valid_bins], 
               width, label=method_name, alpha=0.7, color='blue', edgecolor='black')
        
        ax5.set_xlabel('Label Value Bins', fontsize=12)
        ax5.set_ylabel('Mean Absolute Error', fontsize=12) 
        ax5.set_title(f'{dataset_name}: Binned Error Analysis', fontsize=14, fontweight='bold')
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3)
        
        # Subplot 6: Beta (error reduction ratio) analysis
        ax6 = plt.subplot(2, 3, 6)
        
        # Calculate point-wise beta values (avoid division by zero)
        pointwise_beta = errors_refined / (errors_baseline + 1e-10)
        
        # Define y-axis range and identify outliers
        y_min, y_max = 0, 3
        outliers_mask = (pointwise_beta < y_min) | (pointwise_beta > y_max)
        inliers_mask = ~outliers_mask
        
        # Count outliers
        n_outliers_low = np.sum(pointwise_beta < y_min)
        n_outliers_high = np.sum(pointwise_beta > y_max)
        total_outliers = n_outliers_low + n_outliers_high
        
        # Scatter plot of beta vs true values (only inliers)
        if np.any(inliers_mask):
            scatter = ax6.scatter(y_true[inliers_mask], pointwise_beta[inliers_mask], 
                                 alpha=0.6, c=pointwise_beta[inliers_mask],
                                 cmap='RdBu_r', s=20, edgecolors='black', linewidth=0.5, 
                                 vmin=0.5, vmax=1.5)
        
        # Add reference lines
        ax6.axhline(y=1.0, color='black', linestyle='-', alpha=0.8, linewidth=2, label='β = 1 (no change)')
        ax6.axhline(y=beta, color='red', linestyle='--', alpha=0.8, linewidth=2, 
                   label=f'Overall β = {beta:.3f}')
        
        # Set fixed y-axis range
        ax6.set_ylim(y_min, y_max)
        ax6.set_xlabel('True Label Values', fontsize=12)
        ax6.set_ylabel('β (Post-refinement MAE / Baseline MAE)', fontsize=12)
        ax6.set_title(f'{dataset_name}: Beta Analysis (Range: [{y_min}, {y_max}])', fontsize=14, fontweight='bold')
        ax6.legend(fontsize=10)
        ax6.grid(True, alpha=0.3)
        
        # Add statistics including outlier information
        mean_beta = np.mean(pointwise_beta)
        median_beta = np.median(pointwise_beta)
        percent_improved = np.sum(pointwise_beta < 1.0) / len(pointwise_beta) * 100
        
        # Create interpretation text
        if beta < 1.0:
            interpretation = "IMPROVEMENT"
            color = 'green'
        elif beta > 1.0:
            interpretation = "DEGRADATION"  
            color = 'red'
        else:
            interpretation = "NO CHANGE"
            color = 'gray'
        
        # Create statistics text with outlier information
        stats_text = f'Overall β: {beta:.4f} ({interpretation})\nMean β: {mean_beta:.4f}\nMedian β: {median_beta:.4f}\n% Improved: {percent_improved:.1f}%'
        
        if total_outliers > 0:
            outlier_info = f'\nOutliers: {total_outliers}/{len(pointwise_beta)}'
            if n_outliers_low > 0:
                min_outlier = np.min(pointwise_beta[pointwise_beta < y_min]) if n_outliers_low > 0 else y_min
                outlier_info += f'\n  < {y_min}: {n_outliers_low} (min: {min_outlier:.3f})'
            if n_outliers_high > 0:
                max_outlier = np.max(pointwise_beta[pointwise_beta > y_max]) if n_outliers_high > 0 else y_max
                outlier_info += f'\n  > {y_max}: {n_outliers_high} (max: {max_outlier:.3f})'
            stats_text += outlier_info
            
        ax6.text(0.02, 0.98, stats_text,
                transform=ax6.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.2, edgecolor=color), fontsize=9)
        
        # Add colorbar only if we have inliers to show
        if np.any(inliers_mask):
            plt.colorbar(scatter, ax=ax6, label='β (Point-wise Ratio)')
        
        # Overall title with beta information
        title_color = 'green' if beta < 1.0 else ('red' if beta > 1.0 else 'black')
        fig.suptitle(f'{dataset_name}: Label Distribution and Error Analysis (β = {beta:.3f})', 
                    fontsize=16, fontweight='bold', y=0.98, color=title_color)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Label-error distribution plot saved to: {save_path}")
        
        return fig
    
    def plot_multi_method_label_error_comparison(
        self,
        y_true: np.ndarray,
        predictions_dict: Dict[str, np.ndarray],
        dataset_name: str = "Dataset", 
        n_bins: int = 15,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Compare multiple methods' performance across different label value ranges.
        
        Args:
            y_true: True target values
            predictions_dict: Dictionary of {method_name: predictions}
            dataset_name: Name of the dataset
            n_bins: Number of bins for analysis
            save_path: Path to save the figure (optional)
            
        Returns:
            matplotlib Figure object
        """
        n_methods = len(predictions_dict)
        colors = plt.cm.tab10(np.linspace(0, 1, n_methods))
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        # Subplot 1: Label distribution
        ax1 = axes[0]
        ax1.hist(y_true, bins=n_bins, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('True Label Values', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title(f'{dataset_name}: Label Distribution', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Subplot 2: Binned error comparison
        ax2 = axes[1]
        label_bins = np.linspace(np.min(y_true), np.max(y_true), n_bins)
        bin_centers = (label_bins[:-1] + label_bins[1:]) / 2
        
        width = (bin_centers[1] - bin_centers[0]) / (n_methods + 1)
        
        for i, (method_name, y_pred) in enumerate(predictions_dict.items()):
            errors = np.abs(y_true - y_pred)
            
            # Calculate mean errors in each bin
            bin_errors = []
            for j in range(len(label_bins) - 1):
                mask = (y_true >= label_bins[j]) & (y_true < label_bins[j + 1])
                if j == len(label_bins) - 2:
                    mask = mask | (y_true == label_bins[j + 1])
                
                if np.sum(mask) > 0:
                    bin_errors.append(np.mean(errors[mask]))
                else:
                    bin_errors.append(np.nan)
            
            bin_errors = np.array(bin_errors)
            valid_bins = ~np.isnan(bin_errors)
            
            offset = (i - (n_methods - 1) / 2) * width
            ax2.bar(bin_centers[valid_bins] + offset, bin_errors[valid_bins],
                   width, label=method_name, alpha=0.7, color=colors[i], edgecolor='black')
        
        ax2.set_xlabel('Label Value Bins', fontsize=12)
        ax2.set_ylabel('Mean Absolute Error', fontsize=12)
        ax2.set_title('Error vs Label Value Bins', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # Subplot 3: Overall error distribution
        ax3 = axes[2]
        baseline_mae = None
        
        for i, (method_name, y_pred) in enumerate(predictions_dict.items()):
            errors = np.abs(y_true - y_pred)
            mae = np.mean(errors)
            
            # Set baseline MAE for beta calculation
            if method_name.lower() == 'baseline':
                baseline_mae = mae
            
            ax3.hist(errors, bins=n_bins, alpha=0.6, color=colors[i], 
                    label=f'{method_name} (MAE: {mae:.3f})', edgecolor='black')
        
        ax3.set_xlabel('Absolute Error', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title('Error Distribution Comparison', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # Subplot 4: Performance summary with beta values
        ax4 = axes[3]
        
        method_names = list(predictions_dict.keys())
        mae_values = []
        beta_values = []
        
        for method_name, y_pred in predictions_dict.items():
            errors = np.abs(y_true - y_pred)
            mae = np.mean(errors)
            mae_values.append(mae)
            
            # Calculate beta (ratio to baseline)
            if baseline_mae is not None and baseline_mae > 0:
                beta = mae / baseline_mae
                beta_values.append(beta)
            else:
                beta_values.append(1.0)  # If no baseline, assume no change
        
        x = np.arange(len(method_names))
        width = 0.35
        
        # Define y-axis range for beta values and identify outliers
        beta_y_max = 3
        beta_outliers = [beta for beta in beta_values if beta > beta_y_max]
        beta_values_capped = [min(beta, beta_y_max) for beta in beta_values]
        
        bars1 = ax4.bar(x - width/2, mae_values, width, label='MAE', alpha=0.7, color='lightcoral')
        bars2 = ax4.bar(x + width/2, beta_values_capped, width, label='β (MAE ratio)', alpha=0.7, color='lightblue')
        
        # Add horizontal line at β = 1.0
        ax4.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='β = 1 (no change)')
        
        ax4.set_xlabel('Methods', fontsize=12)
        ax4.set_ylabel('Error Magnitude / β Ratio', fontsize=12)
        
        # Update title to include outlier information
        title_text = 'Performance Summary (β < 1 = Improvement)'
        if beta_outliers:
            title_text += f'\n[{len(beta_outliers)} β outliers > {beta_y_max} capped]'
        ax4.set_title(title_text, fontsize=14, fontweight='bold')
        
        ax4.set_xticks(x)
        ax4.set_xticklabels(method_names, rotation=45, ha='right')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # Set y-axis limit for the right side (beta values)
        # Get the current ylim and adjust only if needed for beta visualization
        current_ylim = ax4.get_ylim()
        max_mae = max(mae_values) if mae_values else 1
        new_ylim_top = max(max_mae * 1.1, beta_y_max * 1.1)  # Allow some padding
        ax4.set_ylim(0, new_ylim_top)
        
        # Add value labels on bars
        for i, (bar, original_beta) in enumerate(zip(bars1, beta_values)):
            height = bar.get_height()
            ax4.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
        
        for i, (bar, original_beta) in enumerate(zip(bars2, beta_values)):
            height = bar.get_height()  # This is the capped height
            # Color the text based on original beta value
            text_color = 'green' if original_beta < 1.0 else ('red' if original_beta > 1.0 else 'black')
            
            # Show original value if it was capped
            display_value = f'{original_beta:.3f}*' if original_beta > beta_y_max else f'{original_beta:.3f}'
            
            ax4.annotate(display_value, xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', 
                        fontsize=9, color=text_color, weight='bold')
        
        # Add footnote for outliers if any exist
        if beta_outliers:
            footnote_text = f"*Outliers capped at β={beta_y_max}. Actual max: {max(beta_outliers):.3f}"
            ax4.text(0.02, 0.02, footnote_text, transform=ax4.transAxes, fontsize=8, 
                    style='italic', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
        
        # Calculate overall beta statistics for title
        beta_stats = []
        for method_name, y_pred in predictions_dict.items():
            if method_name.lower() != 'baseline' and baseline_mae is not None and baseline_mae > 0:
                errors = np.abs(y_true - y_pred)
                mae = np.mean(errors)
                beta = mae / baseline_mae
                beta_stats.append(f"{method_name}: β={beta:.3f}")
        
        beta_info = ", ".join(beta_stats) if beta_stats else ""
        title_suffix = f" ({beta_info})" if beta_info else ""
        
        fig.suptitle(f'{dataset_name}: Multi-Method Performance Comparison{title_suffix}', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Multi-method comparison plot saved to: {save_path}")
        
        return fig


def create_visualizer(figsize: tuple = (10, 6), dpi: int = 300) -> ResultVisualizer:
    """
    Factory function to create a ResultVisualizer.
    
    Args:
        figsize: Figure size as (width, height)
        dpi: Resolution for saved figures
        
    Returns:
        Configured ResultVisualizer instance
    """
    return ResultVisualizer(figsize, dpi)
