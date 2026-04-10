import torch
import torch.nn as nn
import torch.optim as optim

class Server:
    def __init__(self, num_clients, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.embedding_dim = config['federation']['embedding_dim']
        self.input_dim = num_clients * self.embedding_dim
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=config['federation']['learning_rate'])
        self.criterion = nn.BCELoss()
    
    def train_step(self, embeddings_list, labels):
        self.optimizer.zero_grad()

        inputs = torch.cat(embeddings_list, dim=1)
        inputs.retain_grad()

        preds = self.model(inputs)
        loss = self.criterion(preds, labels)

        loss.backward()
        self.optimizer.step()

        grads = inputs.grad.clone()
        grad_list = torch.split(grads, self.embedding_dim, dim=1)

        return loss.item(), grad_list