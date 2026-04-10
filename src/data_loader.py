import pandas as pd
import os
import torch
from torch.utils.data import Dataset

class VFLDataset(Dataset):
    def __init__(self, config, base_dir="data"):
        self.client_data = {}

        dataset_name = config['federation']['dataset_name']
        dataset_dir = os.path.join(base_dir, dataset_name)

        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"Ez da aurkitu datasetaren karpeta: {dataset_dir}")
        
        print(f"    [DataLoader] {dataset_name} dataseta kargatzen.")

        for client_name, c_conf in config['clients'].items():
            file_path = os.path.join(dataset_dir, f"{client_name}.csv")

            if not os.path.exists(file_path):
                raise FileNotFoundError(f"{file_path} klientearen artxiboa falta da.")
            
            df = pd.read_csv(file_path)

            tensor = torch.tensor(df.values, dtype=torch.float32)
            min_vals = tensor.min(dim=0, keepdim=True)[0]
            max_vals = tensor.max(dim=0, keepdim=True)[0]
            range = max_vals-min_vals
            range[range == 0] = 1.0
            tensor_norm = (tensor - min_vals) / range

            self.client_data[client_name] = tensor_norm
            print(f"    [DataLoader] {client_name} kargatuta ({df.shape[1]} feature).")

        server_path = os.path.join(dataset_dir, "server_y.csv")
        if not os.path.exists(server_path):
            raise FileNotFoundError(f"Etiketen artxiboa falta da: {server_path}")
        
        df_y = pd.read_csv(server_path)
        self.y_data = torch.tensor(df_y.values, dtype=torch.float32)
        print(f"    [DataLoader] Etiketak kargatuta ({len(df_y)} labels).")

        # Sanity
        self.num_samples = len(self.y_data)
        for client_name, tensor in self.client_data.items():
            if len(tensor) != self.num_samples:
                raise ValueError(f"Errorea datasetaren lerroetan: {client_name}-k {len(tensor)} lerro ditu, baina target-ak {self.num_samples} lerro ditu.")
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        item = {
            'labels': self.y_data[idx]
        }
        for client_name, tensor in self.client_data.items():
            item[client_name] = tensor[idx]
        return item