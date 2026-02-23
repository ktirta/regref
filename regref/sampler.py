import numpy as np

class ReferenceSampler:   
    @staticmethod
    def random_sampling(y_refs: np.ndarray, k: int, random_seed: int = None) -> np.ndarray:
        """
        Simple random sampling from the reference set.
        
        Args:
            y_refs: Reference set target values
            k: Number of references to sample
            random_seed: Random seed for reproducibility
            
        Returns:
            Selected reference values
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            
        n_refs = len(y_refs)
        k_actual = min(k, n_refs)
        
        selected_indices = np.random.choice(n_refs, size=k_actual, replace=False)
        return y_refs[selected_indices]