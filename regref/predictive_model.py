import numpy as np
from typing import List, Tuple, Optional

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class OracleRanker:
    def __init__(self, accuracy: float, random_seed: Optional[int] = None):
        """
        Initialize the oracle ranker.
        
        Args:
            accuracy: Accuracy of the ranking comparisons (0.0 to 1.0)
            random_seed: Random seed for reproducibility
        """
        self.accuracy = accuracy
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def compare_with_references(
        self, 
        test_labels: np.ndarray, 
        reference_labels: np.ndarray
    ) -> np.ndarray:
        """
        Generate pairwise comparisons between test and reference samples.
        
        Args:
            test_labels: True labels for test samples
            reference_labels: True labels for reference samples
            
        Returns:
            Boolean matrix where True means test > reference
        """
        # Create ground truth comparison matrix
        n_test = len(test_labels)
        n_ref = len(reference_labels)
        true_comparisons = test_labels.reshape(-1, 1) > reference_labels.reshape(1, -1)
        
        # Add noise based on ranker accuracy
        noise_mask = np.random.rand(n_test, n_ref) >= self.accuracy
        noisy_comparisons = np.logical_xor(true_comparisons, noise_mask)
        
        return noisy_comparisons


class MLPNetwork(nn.Module):    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout_rate: float = 0.1):
        """
        Initialize the MLP network.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate for regularization
        """
        super(MLPNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x).squeeze()


class MLPRegressor:    
    def __init__(self,
                 hidden_dims: List[int] = [100, 50],
                 dropout_rate: float = 0.1,
                 learning_rate: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 100,
                 early_stopping_patience: int = 10,
                 device: str = 'auto',
                 random_state: Optional[int] = None):
        """
        Initialize the PyTorch MLP regressor.
        
        Args:
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
            batch_size: Batch size for training
            epochs: Maximum number of training epochs
            early_stopping_patience: Early stopping patience
            device: Device to use ('auto', 'cpu', 'cuda')
            random_state: Random seed for reproducibility
        """
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Set random seeds for reproducibility
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(random_state)
        
        self.model = None
        self.input_dim = None
        self.scaler_X = None
        self.scaler_y = None
    
    def _normalize_data(self, X: np.ndarray, y: np.ndarray = None, fit_scaler: bool = True):
        """Normalize input features and targets."""
        if fit_scaler:
            # Fit scalers
            self.scaler_X = {'mean': np.mean(X, axis=0), 'std': np.std(X, axis=0) + 1e-8}
            if y is not None:
                self.scaler_y = {'mean': np.mean(y), 'std': np.std(y) + 1e-8}

        # Transform X
        if self.scaler_X is None:
            X_norm = X
        else:
            X_norm = (X - self.scaler_X['mean']) / self.scaler_X['std']
        
        # Transform y if provided
        if y is not None and self.scaler_y is not None:
            y_norm = (y - self.scaler_y['mean']) / self.scaler_y['std']        
            return X_norm, y_norm
        return X_norm    
    
    def _denormalize_predictions(self, y_norm: np.ndarray) -> np.ndarray:
        """Denormalize predictions back to original scale."""
        if self.scaler_y is not None:
            return y_norm * self.scaler_y['std'] + self.scaler_y['mean']
        return y_norm
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'PyTorchMLPRegressor':
        """
        Fit the MLP model.
        
        Args:
            X: Feature matrix
            y: Target values
            
        Returns:
            Self for method chaining
        """
        # Normalize data
        X_norm, y_norm = self._normalize_data(X, y, fit_scaler=True)
        
        # Initialize model
        self.input_dim = X.shape[1]
        self.model = MLPNetwork(self.input_dim, self.hidden_dims, self.dropout_rate)
        self.model.to(self.device)
        
        # Setup training
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        # Create data loader
        X_tensor = torch.FloatTensor(X_norm).to(self.device)
        y_tensor = torch.FloatTensor(y_norm).to(self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Training loop with early stopping
        best_loss = float('inf')
        patience_counter = 0
        
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                predictions = self.model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            epoch_loss /= len(dataloader)
            
            # Early stopping
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Normalize input
        X_norm = self._normalize_data(X, fit_scaler=True)
        
        # Make predictions
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_norm).to(self.device)
            predictions_norm = self.model(X_tensor).cpu().numpy()
        
        # Denormalize predictions
        predictions = self._denormalize_predictions(predictions_norm)
        return predictions
    
    def predict_with_uncertainty(self, X: np.ndarray, n_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty estimates using Monte Carlo dropout.
        
        Args:
            X: Feature matrix
            n_samples: Number of Monte Carlo samples
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Normalize input
        X_norm = self._normalize_data(X, fit_scaler=True)
        X_tensor = torch.FloatTensor(X_norm).to(self.device)
        
        # Enable dropout for uncertainty estimation
        self.model.train()
        
        predictions_list = []
        for _ in range(n_samples):
            with torch.no_grad():
                pred_norm = self.model(X_tensor).cpu().numpy()
                pred = self._denormalize_predictions(pred_norm)
                predictions_list.append(pred)
        
        predictions_array = np.array(predictions_list)
        predictions = np.mean(predictions_array, axis=0)
        uncertainties = np.std(predictions_array, axis=0)
        
        return predictions, uncertainties
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """
        Evaluate model performance using mean absolute error.
        
        Args:
            X: Feature matrix
            y_true: True target values
            
        Returns:
            Mean absolute error
        """
        predictions = self.predict(X)
        return mean_absolute_error(y_true, predictions)


class RegressionModel:
    def __init__(self, model_type: str = 'random_forest', **model_kwargs):
        """
        Initialize the regression model.
        
        Args:
            model_type: Type of regression model ('random_forest', 'mlp')
            **model_kwargs: Additional arguments for the model
        """
        self.model_type = model_type
        
        if model_type == 'random_forest':
            default_kwargs = {'n_estimators': 100, 'random_state': 0}
            default_kwargs.update(model_kwargs)
            self.model = RandomForestRegressor(**default_kwargs)
        elif model_type == 'mlp':
            default_kwargs = {
                'hidden_dims': [100, 50],
                'dropout_rate': 0.5,
                'learning_rate': 0.001,
                'batch_size': 32,
                'epochs': 100,
                'early_stopping_patience': 10,
                'device': 'auto',
                'random_state': 0,
            }
            default_kwargs.update(model_kwargs)
            self.model = MLPRegressor(**default_kwargs)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RegressionModel':
        """
        Fit the regression model.
        
        Args:
            X: Feature matrix
            y: Target values
            
        Returns:
            Self for method chaining
        """
        self.model.fit(X, y)
        return self
    
    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty estimates.
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        if self.model_type == 'random_forest':
            # Get predictions from all trees
            tree_predictions = np.array([
                tree.predict(X) for tree in self.model.estimators_
            ])
            
            # Mean prediction and standard deviation as uncertainty
            predictions = np.mean(tree_predictions, axis=0)
            uncertainties = np.std(tree_predictions, axis=0)
            
            return predictions, uncertainties
            
        elif self.model_type == 'mlp':
            # Use Monte Carlo dropout for uncertainty estimation
            return self.model.predict_with_uncertainty(X)
        
        raise NotImplementedError(f"Uncertainty estimation not implemented for {self.model_type}")
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """
        Evaluate model performance using mean absolute error.
        
        Args:
            X: Feature matrix
            y_true: True target values
            
        Returns:
            Mean absolute error
        """
        predictions, _ = self.predict_with_uncertainty(X)
        return mean_absolute_error(y_true, predictions)
