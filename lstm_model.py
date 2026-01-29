import torch
import torch.nn as nn
import numpy as np

class LSTMAutoencoder(nn.Module):
    def __init__(self, engine_idx, context_idx, window_size, latent_dim=64):
        super(LSTMAutoencoder, self).__init__()
        self.engine_idx = engine_idx
        self.context_idx = context_idx
        self.window_size = window_size
        self.latent_dim = latent_dim
        
        # Engine Branch Encoder
        # LSTM 1: Input -> 64 (return sequences=True)
        self.enc_eng_lstm1 = nn.LSTM(input_size=len(engine_idx), hidden_size=64, batch_first=True)
        # LSTM 2: 64 -> 32 (return sequences=False -> take last hidden state)
        self.enc_eng_lstm2 = nn.LSTM(input_size=64, hidden_size=32, batch_first=True)
        
        # Context Branch Encoder
        # LSTM 1: Input -> 32 (return sequences=False -> take last hidden state)
        self.enc_ctx_lstm = nn.LSTM(input_size=len(context_idx), hidden_size=32, batch_first=True)
        
        # Fusion Layer
        # Concatenate 32 (Engine) + 32 (Context) -> Dense -> Latent
        self.enc_dense = nn.Linear(64, latent_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        
        # Decoder
        # Input to decoder is latent_dim (repeated window_size times)
        self.dec_lstm1 = nn.LSTM(input_size=latent_dim, hidden_size=32, batch_first=True)
        self.dec_lstm2 = nn.LSTM(input_size=32, hidden_size=64, batch_first=True)
        
        # Output Layer
        # TimeDistributed(Dense) equivalent
        self.dec_output = nn.Linear(64, len(engine_idx))
        
    def forward(self, x):
        # x shape: (Batch, Window, Total_Features)
        
        # 1. Slicing
        # Assuming last dimension matches global feature list order used by preprocessor
        x_engine = x[:, :, self.engine_idx]
        x_context = x[:, :, self.context_idx]
        
        # 2. Encoder
        # Engine Branch
        out_eng, _ = self.enc_eng_lstm1(x_engine)
        _, (h_eng, _) = self.enc_eng_lstm2(out_eng)
        # h_eng is (num_layers, batch, hidden_size) -> (1, batch, 32). Squeeze to (batch, 32)
        h_eng = h_eng[-1] 
        
        # Context Branch
        _, (h_ctx, _) = self.enc_ctx_lstm(x_context)
        h_ctx = h_ctx[-1] # (batch, 32)
        
        # Fusion
        combined = torch.cat((h_eng, h_ctx), dim=1) # (batch, 64)
        latent = self.enc_dense(combined)
        latent = self.relu(latent)
        latent = self.dropout(latent) # (batch, latent_dim)
        
        # 3. Decoder
        # Repeat Vector: (batch, latent) -> (batch, window, latent)
        latent_repeated = latent.unsqueeze(1).repeat(1, self.window_size, 1)
        
        dec_out1, _ = self.dec_lstm1(latent_repeated)
        dec_out2, _ = self.dec_lstm2(dec_out1)
        
        # Output Projection per time step
        reconstruction = self.dec_output(dec_out2) # (batch, window, engine_features)
        
        return reconstruction
    
    def train_model(self, train_loader, val_loader=None, epochs=20, lr=1e-3, device='cpu'):
        """
        Custom training loop to handle the specific input/output structure.
        train_loader should yield batches of X (full features).
        Target is X[:, :, engine_idx].
        """
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.L1Loss() # MAE
        
        print(f"Starting LSTM Autoencoder training on {device}...")
        
        for epoch in range(epochs):
            self.train()
            train_loss = 0.0
            
            # If train_loader is just a tensor (simulated here for framework consistency)
            # define simple batching if a DataLoader isn't passed
            if isinstance(train_loader, (np.ndarray, torch.Tensor)):
                 # Create simple loader behavior
                 X_train = torch.tensor(train_loader, dtype=torch.float32) if isinstance(train_loader, np.ndarray) else train_loader
                 dataset = torch.utils.data.TensorDataset(X_train)
                 loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
            else:
                loader = train_loader

            for batch in loader:
                x_batch = batch[0].to(device)
                
                # Forward
                optimizer.zero_grad()
                reconstruction = self(x_batch)
                
                # Target: Engine features only
                target = x_batch[:, :, self.engine_idx]
                
                loss = criterion(reconstruction, target)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(loader)
            
            val_msg = ""
            if val_loader is not None:
                self.eval()
                val_loss = 0.0
                
                if isinstance(val_loader, (np.ndarray, torch.Tensor)):
                     X_val = torch.tensor(val_loader, dtype=torch.float32) if isinstance(val_loader, np.ndarray) else val_loader
                     val_dataset = torch.utils.data.TensorDataset(X_val)
                     v_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
                else:
                    v_loader = val_loader

                with torch.no_grad():
                    for batch in v_loader:
                        x_batch = batch[0].to(device)
                        target = x_batch[:, :, self.engine_idx]
                        recon = self(x_batch)
                        v_loss = criterion(recon, target)
                        val_loss += v_loss.item()
                avg_val_loss = val_loss / len(v_loader)
                val_msg = f" | Val Loss: {avg_val_loss:.4f}"
            
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f}{val_msg}")

    def predict(self, X, device='cpu'):
        self.eval()
        self.to(device)
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        
        # Handle batching for prediction to avoid OOM
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X), batch_size=128, shuffle=False)
        preds = []
        
        with torch.no_grad():
            for batch in loader:
                x_batch = batch[0].to(device)
                out = self(x_batch)
                preds.append(out.cpu().numpy())
                
        return np.vstack(preds)
