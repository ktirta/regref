import numpy as np
from typing import List, Tuple, Optional
from scipy.optimize import minimize
from scipy.special import expit, gammaln
  
class RankRefinePP:
    """
    Implementation of RankRefine methods, supporting MAP and MLE.    
    """
    
    def __init__(self, use_soft_gating: bool = False, prior_type: str = 'flat'):
        """
        Initialize the unified rank refiner.
        
        Args:
            method: Refinement method - 'MAP' or 'MLE'
            use_soft_gating: whether to use soft gating to set the temperature in MAP and MLE. Gate is based on the ranker accuracy
            prior_type: Type of prior for MAP - 'flat' (MLE) or 'gaussian'
        """
        self.prior_type = prior_type
        if self.prior_type == 'flat':        
            self.method = 'MLE'
        else:
            self.method = 'MAP'
        self.temperature = 1.0
        self.use_soft_gating = use_soft_gating

    def calibrate_bt_temperature(self, y_refs: np.ndarray):
        '''
            Calibrate the temperature parameter for the ranker using reference values.
        '''

        y_samples = y_refs[:50] if len(y_refs) > 50 else y_refs

        # Calculate pairwise deltas
        deltas = np.array([y_samples[i] - y_samples[j] for i in range(len(y_samples)) for j in range(len(y_samples)) if i != j])
        deltas = deltas.reshape(-1, 1)

        # Check if y_samples[i] > y_samples[j] for all i, j
        outcomes = np.array([1 if d > 0 else 0 for d in deltas])

        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(penalty="l2", C=1.0/max(1e-3, 1e-12), solver="lbfgs",
                                    fit_intercept=False, max_iter=2000
                                ).fit(deltas, outcomes)
        beta = abs(float(clf.coef_[0, 0]))
        
        self.temperature = 1.0 / max(beta, 1e-12)

        print(f"Temperature is updated to: {self.temperature:.4f}")


    def posterior_log_prob(self, y0: float, y_hat_0: float, sigma_reg: float, y_refs: np.ndarray, 
        ranks: np.ndarray, mu_prior: float = None, sigma_prior: float = None, return_probs: bool = False) -> float:
        """
        Calculate unnormalized log posterior probability.
        
        Args:
            y0: Target value to evaluate
            y_hat_0: Regression prediction
            sigma_reg: Regression uncertainty (standard deviation)
            y_refs: Reference values for pairwise comparisons
            ranks: Binary array where 1 means y0 > y_refs[i], 0 means y0 < y_refs[i]
            mu_prior: Prior mean (used for Gaussian prior)
            sigma_prior: Prior standard deviation (used for Gaussian prior)
            return_probs: Switch to return probabilities or log probabilities for debugging

        Returns:
            Unnormalized log posterior probability
        """
        # Regressor likelihood (Gaussian)
        log_p_reg = -0.5 * ((y0 - y_hat_0)**2) / (sigma_reg**2)
        
        # Prior computation based on prior type
        if self.method == 'MAP':
            if self.prior_type == 'gaussian':
                log_p_prior = -0.5 * ((y0 - mu_prior)**2) / (sigma_prior**2)
            else:
                raise ValueError(f"Unknown prior type: {self.prior_type}")
        else:
            log_p_prior = 0.0  # No prior contribution (MLE)

        # Pairwise ranker likelihood (Bradley-Terry model for MAP/MLE).
        # Calculate the correct temperature for the BT model. Use gate if necessary.
        if self.use_soft_gating:
            c = max(0.0, 2 * self.ranker_accuracy - 1)
            tau = 1.0 + (self.temperature - 1.0) * c**2 # Higher temperature at lower ranker accuracy
        else:
            tau = self.temperature

        logits = (y0 - y_refs) / tau # Scale logits by temperature. This reduces model mistmach when the pairwise distance is small.
        log_p_rank = np.sum(ranks * logits - np.logaddexp(0, logits)) # Numerically stable computation


        if return_probs:
            return {
                "posterior": np.exp(log_p_reg + log_p_rank + log_p_prior),
                "likelihood-reg": np.exp(log_p_reg),
                "likelihood-rank": np.exp(log_p_rank),
                "prior": np.exp(log_p_prior)
            }
        else:
            return log_p_reg + log_p_rank + log_p_prior
    
    

    def refine_prediction(self, y_hat_0: float, sigma_reg: float, y_refs: np.ndarray, ranks: np.ndarray, ranker_accuracy: float, mu_prior: Optional[float] = None, 
                          sigma_prior: Optional[float] = None,return_uncertainty: bool = False) -> float:
        """
        Find the MAP or MLE estimate using Bradley-Terry model.
        
        Args:
            y_hat_0: Regression prediction
            sigma_reg: Regression uncertainty (standard deviation)
            y_refs: Reference values for pairwise comparisons
            ranks: Binary array where 1 means target > y_refs[i], 0 means target < y_refs[i]
            mu_prior: Prior mean (used for parametric MAP prior)
            sigma_prior: Prior standard deviation (used for parametric MAP prior)
            return_uncertainty: Whether to return uncertainty estimate along with the refined prediction
        Returns:
            MAP or MLE estimate of the target value
        """
    
        self.ranker_accuracy = ranker_accuracy
        
        # Set Gaussian prior parameters for parametric MAP
        if self.method == 'MAP' and self.prior_type == 'gaussian':
            if mu_prior is None:
                mu_prior = np.mean(y_refs) if len(y_refs) > 0 else y_hat_0
            if sigma_prior is None:
                sigma_prior = np.std(y_refs) if len(y_refs) > 0 else 2.0 * sigma_reg
        else:
            # For non-parametric MAP, MLE, or when parameters not needed
            mu_prior = 0.0
            sigma_prior = 1.0
        
        # Check if sigma_reg is too big relative to avg_magnitude, then apply confidence scaling by tempering sigma_reg.
        avg_magnitude = np.mean(np.abs(y_refs))
        if (sigma_reg > 0.25 * max(1e-3, avg_magnitude)) and (sigma_reg > 1.0) and (self.ranker_accuracy < 0.75):
                sigma_reg = sigma_reg / (1 + 20.0 * (0.75 - self.ranker_accuracy) / 0.25)


        def neg_log_post(y):
            return -self.posterior_log_prob(
                y[0], y_hat_0, sigma_reg, y_refs, ranks, 
                mu_prior, sigma_prior
            )
        
        result = minimize(neg_log_post, x0=np.array([y_hat_0]), method='L-BFGS-B')
        
        if not result.success:
            return y_hat_0  # Fallback to regression prediction if optimization fails


        # Calculate uncertainty as inverse Fisher information (optional)
        if return_uncertainty:
            I_rank = np.sum(ranks * expit((result.x[0] - y_refs)/self.temperature) * (1 - expit((result.x[0] - y_refs)/self.temperature))) / (self.temperature**2)
            I_reg = 1 / (sigma_reg ** 2)
            I_total = I_rank + I_reg
            return result.x[0], I_total
        else:
            return result.x[0]
    
class RankRefine:
    def __init__(self, confidence_scale: float = 1.0):
        """       
        Args:
            confidence_scale: Scale factor for ranker uncertainty. Used in IVW.
            prior_type: Type of prior for MAP - 'parametric' (Gaussian) or 'non_parametric' (data-driven)
            use_gate_for_temperature: whether to use gate to set the temperature in MAP and MLE. Gate is based on the ranker accuracy
        """        
        self.confidence_scale = confidence_scale
        self.reference_estimator = RankEstimator() # Legacy

    
    def ivw_estimate(self, regression_pred: float, regression_uncertainty: float, reference_values: List[float], pairwise_ranks: List[int]) -> Tuple[float, float, float]:
        """
        Estimate using Inverse Variance Weighting with reference comparisons, as proposed in "Post Hoc Regression Refinement via Pairwise Rankings."
        
        Args:
            regression_pred: Original regression prediction
            regression_uncertainty: Uncertainty of regression
            reference_values: List of reference values for pairwise comparison 
            pairwise_ranks: List where 1 means target > reference, 0 means target < reference
            
        Returns:
            Tuple of (refined_prediction, ranking_estimate, ranking_variance)
        """
        greater_than_values = [ref for ref, rank in zip(reference_values, pairwise_ranks) if rank == 1]
        lower_than_values = [ref for ref, rank in zip(reference_values, pairwise_ranks) if rank == 0]

        # Estimate ranking score and variance from threshold comparisons
        ranking_estimate, ranking_variance = self.reference_estimator.estimate_score_from_comparisons(
            greater_than_values, lower_than_values
        )
        
        # Apply confidence scaling to avoid overconfidence
        regression_variance = regression_uncertainty ** 2
        ranking_variance = max(ranking_variance, self.confidence_scale * regression_variance)
        
        # Bayesian combination using inverse variance weighting
        posterior_variance = 1 / (1/regression_variance + 1/ranking_variance)
        refined_prediction = posterior_variance * (
            regression_pred / regression_variance + 
            ranking_estimate / ranking_variance
        )
        
        return refined_prediction, ranking_estimate, ranking_variance
    
    def refine_prediction(self, regression_pred: float, regression_uncertainty: float,reference_values: Optional[List[float]] = None, 
        pairwise_ranks: Optional[List[int]] = None) -> float:
        """
        Refine a regression prediction using ranking information.
        
        Args:
            regression_pred: Original regression prediction
            regression_uncertainty: Uncertainty (standard deviation) of regression
            ranker_accuracy: The estimated pairwise ranker accuracy. This is used to soft gate the temperature in MAP and MLE. Default to 1, meaning we use the full temperature.
            reference_values: List of reference values for pairwise comparison 
            pairwise_ranks: List where 1 means target > reference, 0 means target < reference
            
        Returns:
            Refined prediction using the specified method
        """
        if not reference_values or not pairwise_ranks:
                return regression_pred

        refined_pred, _, _ = self.ivw_estimate(
                regression_pred, 
                regression_uncertainty,
                reference_values,
                pairwise_ranks
            )
        return refined_pred

class RankEstimator:   
    @staticmethod
    def estimate_score_from_comparisons(y_greater_than: List[float], y_lower_than: List[float]) -> Tuple[float, float]:
        """
        Estimate score and variance from reference comparisons using maximum likelihood.

        This function finds the most likely score s given a set of reference comparisons:
        - s > y_i for y_i in y_greater_than
        - s < y_j for y_j in y_lower_than
        
        Args:
            y_greater_than: List of values that the score should be greater than
            y_lower_than: List of values that the score should be lower than
            
        Returns:
            Tuple of (estimated_score, estimated_variance)
        """
        def negative_log_likelihood(s: np.ndarray) -> float:
            """Negative log-likelihood function to minimize."""
            s_val = s[0]
            loss = 0.0
            
            # P(s > y_i) = sigmoid(s - y_i)
            for y in y_greater_than:
                loss -= np.log(expit(s_val - y))
            
            # P(s < y_j) = 1 - sigmoid(s - y_j)
            for y in y_lower_than:
                loss -= np.log(1 - expit(s_val - y))
            
            return loss
        
        def gradient(s: np.ndarray) -> np.ndarray:
            """Gradient of the negative log-likelihood."""
            s_val = s[0]
            grad = 0.0
            
            for y in y_greater_than:
                grad -= 1 - expit(s_val - y)
            
            for y in y_lower_than:
                grad += expit(s_val - y)
            
            return np.array([grad])
        
        def hessian(s: np.ndarray) -> np.ndarray:
            """Hessian of the negative log-likelihood."""
            s_val = s[0]
            hess = 0.0

            all_references = y_greater_than + y_lower_than
            for y in all_references:
                prob = expit(s_val - y)
                hess += prob * (1 - prob)
            
            return np.array([[hess]])

        # Initialize at mean of all reference values
        all_references = y_greater_than + y_lower_than
        if not all_references:
            return 0.0, np.inf

        initial_guess = np.array([np.mean(all_references)])

        # Optimize
        result = minimize(
            negative_log_likelihood, 
            initial_guess, 
            jac=gradient, 
            hess=hessian, 
            method='L-BFGS-B'
        )
        
        estimated_score = result.x[0]
        
        # Calculate variance as inverse of Hessian
        hess_matrix = hessian([estimated_score])
        variance = 1.0 / hess_matrix[0, 0] if hess_matrix[0, 0] > 0 else np.inf
        
        return estimated_score, variance
    
class ProjectionRefiner:   
    @staticmethod
    def refine_prediction(regression_pred: float,reference_values: List[float],pairwise_ranks: List[int]) -> float:
        """
        Refine prediction using projection.
        
        Args:
            regression_pred: Original regression prediction
            reference_values: List of reference values for pairwise comparison 
            pairwise_ranks: List where 1 means target > reference, 0 means target < reference
            
        Returns:
            Projected prediction
        """
        greater_than_values = [ref for ref, rank in zip(reference_values, pairwise_ranks) if rank == 1]
        lower_than_values = [ref for ref, rank in zip(reference_values, pairwise_ranks) if rank == 0]

        # Determine bounds from ranking constraints
        lower_bound = max(greater_than_values) if greater_than_values else -np.inf
        upper_bound = min(lower_than_values) if lower_than_values else np.inf
        
        # Handle inconsistent constraints
        if (lower_bound > upper_bound) or (not greater_than_values and not lower_than_values):
            return regression_pred
        
        # Project onto the feasible interval
        return np.clip(regression_pred, lower_bound, upper_bound)
