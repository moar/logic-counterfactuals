import yaml
import torch
import os
from torch.utils.data import DataLoader

from src.client import Client
from src.server import Server
from src.data_loader import VFLDataset

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def run_vfl_simulation():
    config = load_config("vfl_config.yml")
    print(">> Konfigurazioa kargatuta.")
    fed_config = config['federation']

    dataset_name = fed_config.get('dataset_name', 'default')

    try:
        dataset = VFLDataset(config)
        global_loader = DataLoader(dataset, batch_size=fed_config['batch_size'], shuffle=True)
        print(f">> Dataset-a kargatuta. Instantzia kopurua: {len(dataset)}")
    except Exception as e:
        print(f"Errorea datuak kargatzerakoan: {e}")
        return

    clients = {}

    for client_name, c_conf in config['clients'].items():
        clients[client_name] = Client(client_name, c_conf, fed_config)
        print(f"    - {client_name} kargatuta (Input dim: {c_conf['input_dim']})")

    server = Server(num_clients=len(clients), config=config)

    print("\n>> Entrenamendua:")
    for epoch in range(fed_config['epochs']):
        epoch_loss = 0.0

        for batch in global_loader:
            embeddings = []

            for client_name, client in clients.items():
                client_data = batch[client_name]
                embeddings.append(client.forward(client_data))

            labels = batch['labels']
            loss, gradients_list = server.train_step(embeddings, labels)

            for client, grad in zip(clients.values(), gradients_list):
                client.backward_update(grad)

            epoch_loss += loss

        avg_loss = epoch_loss / len(global_loader)
        print(f"Epoch {epoch+1}/{fed_config['epochs']} -- Loss Global: {avg_loss:.4f}")

    save_dir = os.path.join("models", dataset_name)
    os.makedirs(save_dir, exist_ok=True)

    for client_name, client in clients.items():
        client_path = os.path.join(save_dir, f"{client_name}.pth")
        torch.save(client.model.state_dict(), client_path)
        print(f"    - {client_name} gordeta: {client_path}")

    server_path = os.path.join(save_dir, "server.pth")
    torch.save(server.model.state_dict(), server_path)
    print(f"    - Server gordeta: {server_path}")

    print(f">> Prozesua amaituta.")

if __name__ == "__main__":
    run_vfl_simulation()