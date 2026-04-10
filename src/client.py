import torch
import torch.nn as nn
import torch.optim as optim

class Client:
    def __init__(self, client_id, client_config, fed_config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.client_id = client_id

        self.model = nn.Sequential(
            nn.Linear(client_config['input_dim'], 16),
            nn.ReLU(),
            nn.Linear(16, fed_config['embedding_dim']),
            nn.ReLU()
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=fed_config['learning_rate'])
        self.last_output = None

    def forward(self, x):
        embedding = self.model(x)
        self.last_output = embedding

        return embedding.clone().detach().requires_grad_(True)
    
    def backward_update(self, gradient_from_server):
        self.optimizer.zero_grad()

        self.last_output.backward(gradient_from_server)

        self.optimizer.step()
        return self.last_output.grad #for logs