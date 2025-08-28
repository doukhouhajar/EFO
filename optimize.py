import numpy as np
from preprocessing import get_dataloaders 
from models import PointNetEncoder, FeatureExtractorClassifier, extract_features_with_pointnet
from efo import EFO, hmm_smoothing, fuzzy_force_adjustment
import torch


train_loader, val_loader, _ = get_dataloaders("./dataset")

# Encode point clouds using PointNet
device = 'cuda' if torch.cuda.is_available() else 'cpu'
encoder = PointNetEncoder()
X_train, y_train = extract_features_with_pointnet(train_loader, encoder, device=device)
X_val, y_val = extract_features_with_pointnet(val_loader, encoder, device=device)

from collections import Counter
print("Distribution des classes validation:", Counter(y_val)) 

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

pca = PCA(n_components=2)
X_proj = pca.fit_transform(X_train)

plt.figure(figsize=(8, 6))
for label in np.unique(y_train):
    plt.scatter(X_proj[y_train == label, 0], X_proj[y_train == label, 1], 
               label=f"Classe {label}", alpha=0.7)
plt.legend()
plt.title("PCA des features PointNet")
plt.xlabel("Composante 1")
plt.ylabel("Composante 2")
plt.grid(True)
plt.show()


def svm_objective(params):
    C = params[0]
    model = FeatureExtractorClassifier(model_type='svm', C=C)
    model.fit(X_train, y_train)
    acc = model.score(X_val, y_val)
    return acc 


# Test de la fonction objective
#print("Test de la fonction objective...")
test_params = [1.0]
test_score = svm_objective(test_params)
print(f"Test avec C=1.0 : accuracy = {test_score:.4f}")

# EFO configuration
bounds = [(0.01, 100)]
efo = EFO(objective_func=svm_objective, bounds=bounds, num_particles=10, max_iter=20)

#print("Lancement de l'optimisation EFO...")
best_params, best_score = efo.optimize()
print(f"Meilleur paramètre SVM C : {best_params[0]:.4f}")
print(f"Accuracy sur la validation : {best_score:.4f}")

# Test final avec le meilleur paramètre
print(f"\nTest final avec C={best_params[0]:.4f}")
final_model = FeatureExtractorClassifier(model_type='svm', C=best_params[0])
final_model.fit(X_train, y_train)
final_acc = final_model.score(X_val, y_val)
print(f"Accuracy finale : {final_acc:.4f}")