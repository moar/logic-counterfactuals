import torch
import torch.nn as nn
import torch.optim as optim

class LTNClientExplainer:
    def __init__(self, client_name, client, orig_tensor, features, constraints):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.name = client_name
        self.model = client.model
        self.features = features

        self.model.eval()
        for param in self.model.parameters(): param.requires_grad = False

        self.orig_tensor = orig_tensor.to(self.device)
        self.cf_tensor = self.orig_tensor.clone().detach().requires_grad_(True)
        self.optimizer = optim.Adam([self.cf_tensor], lr=0.01)

        self.std = torch.ones_like(self.orig_tensor).to(self.device)
        self.immutables = [self.features.index(f) for f in constraints.get('immutable', []) if f in self.features]
        self.monotonic = [self.features.index(f) for f in constraints.get('monotonic_increasing', []) if f in self.features]


    def get_embedding(self):
        self.embedding = self.model(self.cf_tensor)
        return self.embedding.clone().detach().requires_grad_(True)
    
    def update_local_cf(self, grad_from_server):
        self.optimizer.zero_grad()

        self.embedding.backward(grad_from_server, retain_graph=True)

        loss_logic = torch.tensor(0.0).to(self.device)
        if self.monotonic:
            logic_sat = [
                torch.sigmoid(50.0 * (self.cf_tensor[:, idx] - self.orig_tensor[:, idx])) 
                for idx in self.monotonic
            ]
            global_truth = logic_sat[0]
            for t in logic_sat[1:]:
                global_truth = torch.min(global_truth, t)
            loss_logic = 1.0 - global_truth

        loss_mad = torch.mean(torch.abs(self.cf_tensor-self.orig_tensor)/self.std)

        loss_local = 10.0 * loss_logic + 0.5 * loss_mad

        if loss_local.requires_grad:
            loss_local.backward()

        if self.immutables and self.cf_tensor.grad is not None:
            self.cf_tensor.grad[:, self.immutables] = 0.0

        self.optimizer.step()
        
        with torch.no_grad():
            self.cf_tensor.data.clamp_(0, 1)

        return global_truth.item() if self.monotonic else 1.0
    
class FederatedLCF:
    def __init__(self, clients, server, split_config, constraints_config, dataset_name):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.server_model = server.model
        
        self.server_model.eval()
        for param in self.server_model.parameters(): param.requires_grad = False
            
        self.client_explainers = {}
        self.clients = clients
        self.features_map = split_config['datasets'][dataset_name]['clients']
        self.constraints = constraints_config.get(dataset_name, {})

    def setup_clients(self, orig_tensors_dict):
        for c_name, tensor in orig_tensors_dict.items():
            self.client_explainers[c_name] = LTNClientExplainer(
                client_name = c_name,
                client = self.clients[c_name],
                orig_tensor = tensor,
                features = self.features_map[c_name],
                constraints = self.constraints
            )

    def generate(self, clients, orig_tensors_dict, target_class=1.0, max_steps=1000):
        self.setup_clients(orig_tensors_dict)

        target = torch.tensor([[target_class]]).to(self.device)
        criterion = nn.BCELoss()

        for step in range(max_steps):
            embeddings = []

            for explainer in self.client_explainers.values():
                embeddings.append(explainer.get_embedding())

            inputs = torch.cat(embeddings, dim=1)
            inputs.retain_grad()

            pred = self.server_model(inputs)
            loss_pred = criterion(pred, target)

            self.server_model.zero_grad()
            loss_pred.backward()

            grads = inputs.grad.clone()
            embeddings_dim = embeddings[0].shape[1]
            grad_list = torch.split(grads, embeddings_dim, dim=1)

            all_logic_satisfied = True
            for explainer, grad in zip(self.client_explainers.values(), grad_list):
                logic_score = explainer.update_local_cf(grad* 2.0)
                if logic_score < 0.90:
                    all_logic_satisfied = False
            
            if pred.item()>0.6 and all_logic_satisfied:
                print(f"Konbergentzia {step} pausuan. Pred gloabl: {pred.item():.2f}")
                break
        
        cf_results = {name: explainer.cf_tensor for name, explainer in self.client_explainers.items()}
        return cf_results, True
