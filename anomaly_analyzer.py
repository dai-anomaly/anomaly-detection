import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import joblib
from lstm_model import LSTMAutoencoder

class MaritimeAnomalyAnalyzer:
    def __init__(self, dl_preprocessor_path, if_preprocessor_path, lstm_preprocessor_path, engine_cols):
        """
        Loads saved states and models.
        engine_cols: List of the 45 engine sensors we want to monitor.
        """
        print("Initializing Maritime Anomaly Analyzer...")
        self.dl_state = joblib.load(dl_preprocessor_path)
        self.if_state = joblib.load(if_preprocessor_path)
        self.lstm_state = joblib.load(lstm_preprocessor_path)
        
        self.feature_names = self.dl_state['features'] # Global features from DL prep
        self.lstm_feature_names = self.lstm_state['features']
        self.engine_cols = engine_cols
        self.results = {}
        
        # Load PyTorch LSTM Autoencoder
        try:
            # 1. Re-derive indices
            self.engine_idx = [self.lstm_feature_names.index(c) for c in self.engine_cols if c in self.lstm_feature_names]
            # Context is everything else
            self.context_idx = [i for i, c in enumerate(self.lstm_feature_names) if c not in self.engine_cols]
            
            # 2. Instantiate Model (Window size 10 from config/notebook default, but better to pass or infer? 
            # We'll assume 10 as per notebook standard or check if engine passed it. 
            # Ideally pass explicitly, but for now hardcode or infer if possible. 
            # Actually, shapes will determine it. Let's default to 10 as seen in file view)
            # WAIT: In prediction_engine, config['window_size'] is used. Here we don't have config.
            # However, PyTorch LSTM handles variable sequence length if batch_first=True, 
            # but RepeartVector in Decoder needs it. 
            # Let's assume 60 or 10. The notebook said 10. main.py said 60 in full_config.
            # The user request implies checking notebook. Notebook said 10. 
            # But main.py had 60. I should probably respect main.py config if passed, 
            # but I can't change __init__ signature too much without breaking usage unless I update main.py too.
            # I will pass window_size to __init__.
            
            # Let's check main.py usage again:
            # analyzer = MaritimeAnomalyAnalyzer(..., engine_cols=cols_target)
            # I'll add window_size=60 as default but main.py should pass it.
            
            # Since I can't easily change main.py to pass window_size without editing it, 
            # and I AM editing main.py later, I will add it to __init__.
            
            # For now, let's look at the saved model file... we don't have it yet.
            # I'll initialize with a default but update main.py to pass it.
            pass 
        except Exception as e:
            print(f"Init Error: {e}")

    def load_lstm_model(self, model_path, window_size=60):
        try:
            self.lstm_ae = LSTMAutoencoder(self.engine_idx, self.context_idx, window_size)
            self.lstm_ae.load_state_dict(torch.load(model_path))
            self.lstm_ae.eval()
            print("Successfully loaded PyTorch LSTM Autoencoder.")
        except Exception as e:
            print(f"Error loading LSTM model: {e}")

    def run_comparison(self, transformer_model, if_model, X_dl_test, X_if_test, X_lstm_test):
        """Generates anomaly scores for all three models"""
        print("Running Inference and Comparison...")
        
        # 1. Transformer Error (PyTorch)
        # Preds shape: (Samples, Window, Total_Features)
        trans_out = transformer_model.predict(X_dl_test)
        self.results['transformer_error'] = np.mean(np.abs(X_dl_test - trans_out), axis=(1, 2))
        
        # 2. PyTorch LSTM Autoencoder Error (Engine only)
        # Target: Engine features from LSTM-scaled data
        X_engine_actual = X_lstm_test[:, :, self.engine_idx]
        
        # LSTM Prediction
        lstm_recon = self.lstm_ae.predict(X_lstm_test)
        
        # Calculate MAE (Actual Engine vs Reconstructed Engine)
        self.results['lstm_ae_error'] = np.mean(np.abs(X_engine_actual - lstm_recon), axis=(1, 2))
        
        # 3. Isolation Forest Score 
        if_scores = if_model.predict_score(X_if_test)
        self.results['if_error'] = -if_scores # Invert because lower score = more anomalous

        print("Comparison Complete.")
        return self.results

    def plot_dashboard(self):
        """Creates the comparative health monitoring dashboard"""
        fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
        
        config = [
            ('Transformer (Global System)', 'transformer_error', 'blue'),
            ('Isolation Forest (Statistical)', 'if_error', 'orange'),
            ('LSTM AE (Contextual Engine)', 'lstm_ae_error', 'purple')
        ]
        
        for i, (name, key, color) in enumerate(config):
            if key in self.results:
                data = self.results[key]
                threshold = np.mean(data) + (3 * np.std(data))
                
                axes[i].plot(data, label=f'{name} Score', color=color, alpha=0.7)
                axes[i].axhline(y=threshold, color='red', linestyle='--', label='3σ Threshold')
                axes[i].set_title(f"System Health: {name}")
                axes[i].set_ylabel("Anomaly Score")
                axes[i].legend(loc='upper right')
 
        plt.xlabel("Sample Index (Time)")
        plt.tight_layout()
        plt.show()

    def diagnose_anomaly(self, model_obj, input_seq, model_type='transformer'):
        """
        Root Cause: Kaunsa sensor kharab hai?
        model_obj: PyTorch Transformer wrapper
        input_seq: (Window, Features)
        """
        print(f"Diagnosing Root Cause using {model_type.upper()}...")
        
        if model_type.lower() == 'transformer':
            # PyTorch Logic
            model_obj.model.eval()
            device = next(model_obj.model.parameters()).device
            with torch.no_grad():
                inp = torch.tensor(input_seq).unsqueeze(0).to(device).float()
                out = model_obj.model(inp)
                diff = torch.mean(torch.abs(out - inp), dim=1).squeeze().cpu().numpy()
            feat_labels = self.feature_names
            
        elif model_type.lower() == 'lstm_ae':
            # PyTorch LSTM Logic
            self.lstm_ae.eval()
            device = next(self.lstm_ae.parameters()).device
            with torch.no_grad():
                inp = torch.tensor(input_seq).unsqueeze(0).to(device).float()
                # predict returns numpy in class I wrote? No, predict method I wrote returns numpy.
                # But here we are accessing the class methods directly via self.lstm_ae(inp)
                # Let's use the forward pass directly
                recon = self.lstm_ae(inp) # (1, Window, Engine_Features)
                
                # Get target slice
                # input_seq is (Window, All_Features). slice engine idx
                target = inp[:, :, self.engine_idx]
                
                diff = torch.mean(torch.abs(target - recon), dim=1).squeeze().cpu().numpy() # (Engine_Features,)
            
            feat_labels = self.engine_cols

        # Create Ranking
        ranking = pd.Series(diff, index=feat_labels).sort_values(ascending=False)
        
        # Plotting
        plt.figure(figsize=(10, 6))
        ranking.head(10).plot(kind='barh', color='salmon' if model_type=='transformer' else 'mediumpurple')
        plt.title(f"Top 10 Anomaly Contributors ({model_type.upper()})")
        plt.gca().invert_yaxis()
        plt.show()
        
        return ranking.head(10)

