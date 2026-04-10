import os
import yaml
import pandas as pd

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
def process_datasets():
    config_path = "split_config.yml"
    raw_dir = os.path.join("data", "raw")
    output_base_dir = "data"

    if not os.path.exists(config_path):
        print(f"Error: Ez da konfigurazio artxiboa aurkitu, {config_path}.")

    if not os.path.exists(raw_dir):
        print(f"Error: Ez da {raw_dir} direktorioa existitzen. Sortu eta sartu dataset-ak bertan.")

    config = load_config(config_path)
    datasets_config = config.get('datasets', {})

    if not datasets_config:
        print(f"Ez da aurkitu konfiguraziorik datasetentzat.")
        return
    
    for dataset_name, dataset_config in datasets_config.items():
        print(f"\n>> Dataset-a prozesatzen: {dataset_name}")

        file_path = os.path.join(raw_dir, f"{dataset_name}.csv")
        if not os.path.exists(file_path):
            print(f"Ez da aurkitu {dataset_name} dataset-erako artxibo gordinik.")
            continue

        try:
            df = pd.read_csv(file_path)

            output_dir = os.path.join(output_base_dir, dataset_name)
            os.makedirs(output_dir, exist_ok=True)

            target_col = dataset_config["target"]
            if target_col not in df.columns:
                raise ValueError(f"Target zutabea {target_col} ez da existitzen.")
            
            df_y = df[[target_col]]
            df_y.to_csv(os.path.join(output_dir, "server_y.csv"), index=False)
            print(f"server_y.csv gordeta (Target: {target_col})")

            for client_name, columns in dataset_config["clients"].items():
                missing_cols = [c for c in columns if c not in df.columns]
                if missing_cols:
                    raise ValueError(f"Zutabeak falta dira {client_name}-n: {missing_cols}")
                
                df_client = df[columns]
                df_client.to_csv(os.path.join(output_dir, f"{client_name}.csv"), index=False)
                print(f"{client_name}.csv gordeta ({len(columns)} feature)")

        except Exception as e:
            print(f"Errorea {dataset_name} prozesatzerakoan: {e}")

if __name__ == "__main__":
    process_datasets()
