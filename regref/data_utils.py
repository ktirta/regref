import numpy as np
import pandas as pd
import json
import os
from typing import Dict, Any, Tuple, List, Optional, Union
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from tdc.single_pred import ADME


class MolecularDataProcessor:   
    def __init__(self, fingerprint_radius: int = 4, fingerprint_bits: int = 2048):
        """
        Initialize the molecular data processor.
        
        Args:
            fingerprint_radius: Radius for Morgan fingerprints
            fingerprint_bits: Number of bits in the fingerprint
        """
        self.fingerprint_radius = fingerprint_radius
        self.fingerprint_bits = fingerprint_bits
    
    def load_dataset(self, dataset_name: str) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """
        Load a dataset from TDC ADME.
        
        Args:
            dataset_name: Name of the TDC ADME dataset
            
        Returns:
            Tuple of (full_dataframe, splits_dict)
        """
        data = ADME(name=dataset_name)
        df = data.get_data()
        splits = data.get_split()
        return df, splits
    
    def resplit_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                     test_df: pd.DataFrame, n_samples: int = 50, 
                     random_seed: int = 0) -> Dict[str, pd.DataFrame]:
        """
        Resplit the data by sampling n_samples from training set.
        
        Args:
            train_df: Original training dataframe
            val_df: Validation dataframe
            test_df: Test dataframe
            n_samples: Number of samples to keep in training set
            random_seed: Random seed for reproducibility
            
        Returns:
            Dictionary with 'train', 'valid', and 'test' splits
        """
        # Sample n_samples rows from the training set
        sampled_indices = train_df.sample(n_samples, random_state=random_seed).index
        new_train_df = train_df.loc[sampled_indices]
        
        # Concatenate remaining training data with test set
        remaining_train_df = train_df.drop(sampled_indices)
        new_test_df = pd.concat([test_df, remaining_train_df], axis=0)
        
        return {
            'train': new_train_df,
            'test': new_test_df, 
            'valid': val_df
        }
    
    def _smiles_to_fingerprint(self, smiles: str) -> np.ndarray:
        """
        Convert a SMILES string to Morgan fingerprint.
        
        Args:
            smiles: SMILES string representation of molecule
            
        Returns:
            Binary fingerprint as numpy array
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # Return zero vector for invalid SMILES
            return np.zeros(self.fingerprint_bits)
        
        fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            mol, radius=self.fingerprint_radius, nBits=self.fingerprint_bits
        )
        return np.array(fingerprint)

    
    def _preprocess_labels(self, labels: pd.Series, dataset_name: str) -> np.ndarray:
        """
        Preprocess target labels based on dataset requirements.
        
        Args:
            labels: Target labels
            dataset_name: Name of the dataset (for dataset-specific preprocessing)
            
        Returns:
            Preprocessed labels as numpy array
        """
        if dataset_name in ['Half_Life_Obach', 'Clearance_Hepatocyte_AZ', 'Clearance_Microsome_AZ']:
            # Log transform for half-life data
            return np.log10(labels.values)
        return labels.values
    
    def featurize_splits(self, splits_dict: Dict[str, pd.DataFrame], 
                        dataset_name: str) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Convert molecular data splits to fingerprint features.
        
        Args:
            splits_dict: Dictionary containing data splits
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with processed features and labels for each split
        """
        processed_dict = {'train': {}, 'test': {}, 'valid': {}}
        
        for split_name in ['train', 'test', 'valid']:
            split_data = splits_dict[split_name]
            smiles_list = split_data['Drug'].values
            labels = split_data['Y']
            
            # Convert SMILES to fingerprints
            fingerprints = np.array([
                self._smiles_to_fingerprint(smiles) for smiles in smiles_list
            ])
            
            # Preprocess labels
            processed_labels = self._preprocess_labels(labels, dataset_name)
            
            processed_dict[split_name] = {
                'fingerprints': fingerprints,
                'y': processed_labels
            }
        
        return processed_dict

def create_data_processor(fingerprint_radius: int = 4, 
                         fingerprint_bits: int = 2048) -> MolecularDataProcessor:
    """
    Factory function to create a MolecularDataProcessor.
    
    Args:
        fingerprint_radius: Radius for Morgan fingerprints
        fingerprint_bits: Number of bits in the fingerprint
        
    Returns:
        Configured MolecularDataProcessor instance
    """
    return MolecularDataProcessor(fingerprint_radius, fingerprint_bits)
