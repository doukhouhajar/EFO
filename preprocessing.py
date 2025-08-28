import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from glob import glob
from collections import Counter
import re

class TreePointCloudDataset(Dataset):
    def __init__(self, data_dir, num_points=1024, split="train", test_size=0.2, val_size=0.1, 
                 seed=42, min_files_per_class=8, use_pca_features=False):
        self.data_dir = data_dir
        self.num_points = num_points
        self.split = split
        self.seed = seed
        self.use_pca_features = use_pca_features

        # Lecture des fichiers
        xyz_files = sorted(glob(os.path.join(data_dir, "*.xyz")))
        txt_files = sorted(glob(os.path.join(data_dir, "*.txt")))
        all_file_paths = xyz_files + txt_files
        print(f"Fichiers trouvés: {len(xyz_files)} .xyz + {len(txt_files)} .txt = {len(all_file_paths)} total")
        
        if len(all_file_paths) == 0:
            raise ValueError(f"Aucun fichier trouvé dans {data_dir}")

        # Extraction améliorée des noms d'espèces
        species_names = self._extract_species_names_improved(all_file_paths)

        # Filtrage des classes avec suffisamment d'échantillons
        counts = Counter(species_names)
        print(f"Distribution avant filtrage: {dict(counts)}")
        
        valid_species = {k for k, v in counts.items() if v >= min_files_per_class}
        print(f"Classes conservées (>= {min_files_per_class} fichiers): {sorted(valid_species)}")
        
        filtered_paths = []
        filtered_labels = []
        for fp, name in zip(all_file_paths, species_names):
            if name in valid_species:
                filtered_paths.append(fp)
                filtered_labels.append(name)

        if len(filtered_paths) == 0:
            raise ValueError(f"Aucune classe avec >= {min_files_per_class} fichiers. Réduisez min_files_per_class.")

        print(f"{len(filtered_paths)} fichiers conservés après filtrage.")
        
        # Mapping des labels
        label_to_id = {name: idx for idx, name in enumerate(sorted(set(filtered_labels)))}
        labels = [label_to_id[name] for name in filtered_labels]
        
        # Affichage de la distribution finale
        final_counts = Counter(labels)
        print("Distribution finale des classes:")
        for name, label_id in sorted(label_to_id.items()):
            print(f"  Classe {label_id} ({name}): {final_counts[label_id]} fichiers")

        self.file_paths = filtered_paths
        self.labels = labels
        self.label_to_name = {v: k for k, v in label_to_id.items()}

        # Splits stratifiés
        self._create_splits(test_size, val_size)

    def _extract_species_names_improved(self, file_paths):
        species_names = []
        patterns_to_try = [
            r'Jerome_([A-Za-z]+\d*)',  # Jerome_Bu5_... -> Bu5
            r'Tree\d+_([A-Za-z]+)',    # Tree1_Interior -> Interior
            r'(\d+)\.txt',             # 23.txt -> 23
            r'([A-Za-z]+\d*)_',        # Bu5_... -> Bu5
        ]
        
        for fp in file_paths:
            basename = os.path.basename(fp)
            species = None
            
            # Essayer les différents patterns
            for pattern in patterns_to_try:
                match = re.search(pattern, basename)
                if match:
                    species = match.group(1)
                    break
            
            # Fallback: utiliser le nom de base
            if species is None:
                species = basename.split('.')[0].split('_')[0]
            
            # Nettoyer le nom
            species = species.strip()
            if species.isdigit():
                species = f"Type_{species}"
            
            species_names.append(species)
        
        return species_names

    def _create_splits(self, test_size, val_size):
        # Test split
        try:
            train_files, test_files, y_train, y_test = train_test_split(
                self.file_paths, self.labels,
                test_size=test_size, stratify=self.labels, random_state=self.seed)
        except ValueError:
            print("Stratification impossible, split aléatoire")
            train_files, test_files, y_train, y_test = train_test_split(
                self.file_paths, self.labels,
                test_size=test_size, random_state=self.seed)

        # Validation split
        try:
            train_files, val_files, y_train, y_val = train_test_split(
                train_files, y_train,
                test_size=val_size, stratify=y_train, random_state=self.seed)
        except ValueError:
            print("Stratification validation impossible, split aléatoire")
            train_files, val_files, y_train, y_val = train_test_split(
                train_files, y_train,
                test_size=val_size, random_state=self.seed)

        if self.split == "train":
            self.data = list(zip(train_files, y_train))
        elif self.split == "val":
            self.data = list(zip(val_files, y_val))
        else:
            self.data = list(zip(test_files, y_test))

    def _load_and_sample(self, filepath):
        try:
            # Chargement standard
            if filepath.endswith('.xyz') or filepath.endswith('.txt'):
                try:
                    data = np.loadtxt(filepath, delimiter=None)
                except:
                    try:
                        data = np.loadtxt(filepath, delimiter='\t')
                    except:
                        data = np.loadtxt(filepath, delimiter=',')
                
                if data.shape[1] < 3:
                    if data.shape[1] == 2:
                        z_col = np.zeros((data.shape[0], 1))
                        data = np.hstack([data, z_col])
                    elif data.shape[1] == 1:
                        yz_cols = np.zeros((data.shape[0], 2))
                        data = np.hstack([data, yz_cols])
                
                # Sous-échantillonnage
                if data.shape[0] < self.num_points:
                    indices = np.random.choice(data.shape[0], self.num_points, replace=True)
                else:
                    indices = np.random.choice(data.shape[0], self.num_points, replace=False)
                
                points = data[indices, :3]
                
                # Normalisation des points
                points = points - points.mean(axis=0)
                scale = np.max(np.linalg.norm(points, axis=1))
                if scale > 0:
                    points = points / scale
                
                return points
            else:
                return np.zeros((self.num_points, 3))
                
        except Exception as e:
            print(f"Erreur lecture {filepath}: {e}")
            return np.zeros((self.num_points, 3))

    def get_class_weights(self):     
        from sklearn.utils.class_weight import compute_class_weight
        labels = [label for _, label in self.data]
        classes = np.unique(labels)
        weights = compute_class_weight('balanced', classes=classes, y=labels)
        return dict(zip(classes, weights))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file_path, label = self.data[idx]
        point_cloud = self._load_and_sample(file_path)
        return torch.tensor(point_cloud, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def get_dataloaders(data_dir, batch_size=8, num_points=1024, min_files_per_class=8):
    train_ds = TreePointCloudDataset(data_dir, num_points=num_points, split="train", 
                                   min_files_per_class=min_files_per_class)
    val_ds = TreePointCloudDataset(data_dir, num_points=num_points, split="val",
                                 min_files_per_class=min_files_per_class)
    test_ds = TreePointCloudDataset(data_dir, num_points=num_points, split="test",
                                  min_files_per_class=min_files_per_class)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

def analyze_dataset(data_dir):
    print("ANALYSE DU DATASET")
    
    # Test avec différents seuils
    for min_files in [5, 8, 10]:
        print(f"\nAvec min_files_per_class = {min_files}:")
        try:
            train_loader, val_loader, test_loader = get_dataloaders(
                data_dir, min_files_per_class=min_files)
            
            total_samples = len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)
            num_classes = len(set([label for _, label in train_loader.dataset.data]))
            
            print(f"  Classes: {num_classes}")
            print(f"  Échantillons totaux: {total_samples}")
            print(f"  Train/Val/Test: {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")
            print(f"  Échantillons/classe moyen: {total_samples/num_classes:.1f}")
            
        except Exception as e:
            print(f"  Impossible: {e}")
    