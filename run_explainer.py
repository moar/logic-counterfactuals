import os 
import yaml
import torch
import pandas as pd
import numpy as np

from src.client import Client
from src.server import Server
from src.explainer import FederatedLCF

def load_yaml(path):
    with open(path, 'r') as file:
        return yaml.safe_load(file)
    
def run_explanation():
    vfl_config = load_yaml("vfl_config.yml")
    split_config = load_yaml("split_config.yml")
    constraints_config = load_yaml("constraints.yml")

    dataset_name = vfl_config['federation']['dataset_name']
    fed_config = vfl_config['federation']

    print(">> Preentrenatutako modeloak kargatzen.")
    models_dir = os.path.join("models", dataset_name)
    clients = {}
    for c_name, c_conf in vfl_config['clients'].items():
        client = Client(c_name, c_conf, fed_config)
        model_path = os.path.join(models_dir, f"{c_name}.pth")
        client.model.load_state_dict(torch.load(model_path))
        client.model.eval()
        clients[c_name] = client

    server = Server(num_clients=len(clients), config=vfl_config)
    server_path = os.path.join(models_dir, "server.pth")
    server.model.load_state_dict(torch.load(server_path))
    server.model.eval()

    dataset_dir = os.path.join("data", dataset_name)
    scalers = {}
    full_tensors = {}

    print(">> Kontrafaktuala sortzeko instantzia kargatzen.")
    for c_name in clients.keys():
        file_path = os.path.join(dataset_dir, f"{c_name}.csv")
        df = pd.read_csv(file_path)

        full_tensor = torch.tensor(df.values, dtype=torch.float32)
        min_vals = full_tensor.min(dim=0, keepdim=True)[0]
        max_vals = full_tensor.max(dim=0, keepdim=True)[0]
        rango = max_vals - min_vals
        rango[rango == 0] = 1.0
        scalers[c_name] = {'min': min_vals, 'rango': rango}
        
        norm_tensor = (full_tensor - min_vals) / rango
        full_tensors[c_name] = norm_tensor
    
    target_idx = -1
    num_samples = len(full_tensors[list(clients.keys())[0]])
    
    with torch.no_grad():
        for i in range(num_samples):
            embeddings = []
            for c_name, client in clients.items():
                emb = client.model(full_tensors[c_name][i:i+1])
                embeddings.append(emb)
                
            inputs = torch.cat(embeddings, dim=1)
            pred = server.model(inputs)
            
            if pred.item() < 0.5:
                target_idx = i
                break
    if target_idx == -1:
        print("Ez da hautagairik aurkitu dataset osoan.")
        return

    orig_tensors_dict = {}
    for c_name in clients.keys():
        orig_tensors_dict[c_name] = full_tensors[c_name][target_idx:target_idx+1]
    
    explainer_bus = FederatedLCF(
        clients=clients,
        server=server,
        split_config=split_config,
        constraints_config=constraints_config,
        dataset_name=dataset_name
    )

    cf_results, success = explainer_bus.generate(
        clients=clients,
        orig_tensors_dict=orig_tensors_dict,
        target_class=1.0,
        max_steps=500
    )

    # Kontrafaktuala erakutsi
    print("\n" + "="*50)
    print(" KONTRAFAKTUALEN EMAITZAK")
    print("="*50)
    
    for c_name in clients.keys():
        features = split_config['datasets'][dataset_name]['clients'][c_name]

        norm_orig = orig_tensors_dict[c_name][0].cpu().detach()
        norm_cf = cf_results[c_name][0].cpu().detach()
        min_v = scalers[c_name]['min'][0]
        rango_v = scalers[c_name]['rango'][0]

        real_orig = (norm_orig * rango_v) + min_v
        real_cf = (norm_cf * rango_v) + min_v
        
        
        df_result = pd.DataFrame({
            'Feature': features,
            'Originala': real_orig.numpy().round(3),
            'Kontrafaktuala': real_cf.numpy().round(3)
        })
        
        # SOILIK aldaketak erakutsi
        aldaketak = df_result[df_result['Originala'] != df_result['Kontrafaktuala']]
        
        print(f"\n[{c_name.upper()}] - Aldaketak:")
        if aldaketak.empty:
            print("  Aldaketarik gabeko klientea.")
        else:
            print(aldaketak.to_string(index=False))

if __name__ == "__main__":
    run_explanation()