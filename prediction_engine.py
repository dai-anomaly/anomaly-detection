import pandas as pd
import numpy as np
import os
import joblib
import torch
from preprocessors import DeepLearningPreprocessor, IsolationForestPreprocessor, LSTMPreprocessor
from transformer_model import TransformerModel
from iso_forest_model import MarineIsolationForest
from lstm_model import LSTMAutoencoder

class MarinePredictionEngine:
    def __init__(self, data_path, config):
        self.data_path = data_path
        self.config = config
        self.models = {}
        self.df = self._load_data()
        self.dl_prep = DeepLearningPreprocessor()
        self.if_prep = IsolationForestPreprocessor()
        self.lstm_prep = LSTMPreprocessor()

    def _load_data(self):
        """Handles data loading and basic validation"""
        print(f"Loading data from: {self.data_path}")
        try:
            if self.data_path.endswith('.parquet'):
                df = pd.read_parquet(self.data_path)
            else:
                print("File not Found!") 
            
            # Basic cleanup: remove completely empty rows/columns
            df = df.dropna(how='all').loc[:, ~df.columns.str.contains('^Unnamed')]
            print(f"Successfully loaded data. Shape: {df.shape}")
            return df
            
        except Exception as e:
            print(f"Critical Error loading file: {e}")
            raise Exception("Failed to load data")

    def run_training_pipeline(self, cols_target, cols_context):
        print("\nSTARTING PIPELINE (Window Size: {})".format(self.config['window_size']))
        
        # 1. Prepare Data
        # Transformer & General DL (Robust + MinMax)
        X_train_dl, X_val_dl = self.dl_prep.prepare_data(self.df, window_size=self.config['window_size'])
        # Isolation Forest (Robust + MinMax)
        X_train_if, X_val_if = self.if_prep.prepare_data(self.df)
        # LSTM (Robust Only)
        X_train_lstm, X_val_lstm = self.lstm_prep.prepare_data(self.df, window_size=self.config['window_size'])

        # 2. Indices
        # For Transformer (uses dl_prep features)
        # For LSTM (uses lstm_prep features - likely same order but good to be safe)
        engine_idx_lstm = self.lstm_prep.get_feature_indices(cols_target)
        context_idx_lstm = self.lstm_prep.get_feature_indices(cols_context)

        # --- Train Transformer (PyTorch) ---
        print("Training Transformer...")
        self.models['transformer'] = TransformerModel(X_train_dl.shape[2], X_train_dl.shape[1], self.config['transformer'])
        self.models['transformer'].train_model(X_train_dl, X_val_dl, epochs=self.config['epochs'])

        # --- Train PyTorch LSTM AE (Replaces TF) ---
        print("Training LSTM Autoencoder...")
        self.models['lstm_ae'] = LSTMAutoencoder(engine_idx_lstm, context_idx_lstm, self.config['window_size'])
        self.models['lstm_ae'].train_model(X_train_lstm, X_val_lstm, epochs=self.config['epochs'])

        # --- Train Isolation Forest ---
        print("Training Isolation Forest...")
        self.models['iso_forest'] = MarineIsolationForest(self.config['iso_forest'])
        self.models['iso_forest'].train_model(X_train_if)

        self._save_all_assets()

    def _save_all_assets(self):
        if not os.path.exists('models'): os.makedirs('models')
        self.dl_prep.save_preprocessor('models/dl_preprocessor.pkl')
        self.if_prep.save_preprocessor('models/if_preprocessor.pkl')
        self.lstm_prep.save_preprocessor('models/lstm_preprocessor.pkl')
        
        self.models['iso_forest'].save_model('models/iso_forest.pkl')
        
        # Save PyTorch Models
        torch.save(self.models['transformer'].model.state_dict(), "models/best_transformer.pth")
        torch.save(self.models['lstm_ae'].state_dict(), "models/lstm_ae.pth")

    def get_test_data(self):
        _, X_dl_test = self.dl_prep.prepare_data(self.df, window_size=self.config['window_size'])
        _, X_if_test = self.if_prep.prepare_data(self.df)
        _, X_lstm_test = self.lstm_prep.prepare_data(self.df, window_size=self.config['window_size'])
        return X_dl_test, X_if_test, X_lstm_test
