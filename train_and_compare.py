import matplotlib.pyplot as plt
import numpy as np
import torch
from preprocessing import get_dataloaders  
from models import PointNetEncoder, FeatureExtractorClassifier, extract_features_with_pointnet
from efo import EFO
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    y_pred = model.predict(X_test)
    return acc, y_pred


def plot_confusion(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def main():
   
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device utilisé: {device}")

    # Chargement des données
    print("\nChargement des données...")
    train_loader, val_loader, test_loader = get_dataloaders("./dataset", min_files_per_class=8)
    print(f"   - Train: {len(train_loader.dataset)} échantillons")
    print(f"   - Validation: {len(val_loader.dataset)} échantillons")
    print(f"   - Test: {len(test_loader.dataset)} échantillons")
    
    # Extraction des features avec PointNet
    print("\n Extraction des features avec PointNet...")
    encoder = PointNetEncoder()
    X_train, y_train = extract_features_with_pointnet(train_loader, encoder, device=device)
    X_val, y_val = extract_features_with_pointnet(val_loader, encoder, device=device)
    X_test, y_test = extract_features_with_pointnet(test_loader, encoder, device=device)
    
    print(f"   - Features shape: {X_train.shape}")
    print(f"   - Nombre de classes: {len(np.unique(y_train))}")

    # Modèle de référence
    print("\nMODÈLE DE RÉFÉRENCE : SVM avec C=1.0")
    base_model = FeatureExtractorClassifier(model_type='svm', C=1.0)
    base_acc, base_pred = evaluate_model(base_model, X_train, y_train, X_test, y_test)
    print(f"Accuracy (base) : {base_acc:.4f}")
    print("\n Rapport de classification (modèle de base):")
    print(classification_report(y_test, base_pred))
    plot_confusion(y_test, base_pred, title="SVM Non Optimisé (C=1.0)")

    # Optimisation avec EFO
    print("\n OPTIMISATION DU PARAMÈTRE C AVEC EFO...")
    def svm_objective(params):
        C = params[0]
        model = FeatureExtractorClassifier(model_type='svm', C=C)
        model.fit(X_train, y_train)
        return model.score(X_val, y_val)

    bounds = [(0.01, 100)]
    efo = EFO(objective_func=svm_objective, bounds=np.array(bounds), num_particles=10, max_iter=20)
    best_params, best_val_score = efo.optimize()

    print(f"\nRÉSULTATS DE L'OPTIMISATION:")
    print(f"Meilleur paramètre C trouvé : {best_params[0]:.4f}")
    print(f"Score de validation : {best_val_score:.4f}")

    # Évaluation du modèle optimisé
    print(f"\nÉVALUATION DU MODÈLE OPTIMISÉ (C={best_params[0]:.4f})")
    opt_model = FeatureExtractorClassifier(model_type='svm', C=best_params[0])
    opt_acc, opt_pred = evaluate_model(opt_model, X_train, y_train, X_test, y_test)
    print(f"Accuracy (optimisé) : {opt_acc:.4f}")
    print("\nRapport de classification (modèle optimisé):")
    print(classification_report(y_test, opt_pred))
    plot_confusion(y_test, opt_pred, title=f"SVM Optimisé avec EFO (C={best_params[0]:.2f})")

    # Comparaison finale
    print(f"\nCOMPARAISON FINALE:")
    print(f" SVM Base (C=1.0)     : {base_acc:.4f}")
    print(f" SVM Optimisé EFO     : {opt_acc:.4f}")
    improvement = opt_acc - base_acc
    print(f"Amélioration : {improvement:+.4f} ({improvement/base_acc*100:+.2f}%)")
    
    # Graphique de comparaison
    labels = ['SVM (Base)', 'SVM (EFO Optimisé)']
    accuracies = [base_acc, opt_acc]
    colors = ['gray', 'skyblue']
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, accuracies, color=colors)
    plt.ylabel("Accuracy")
    plt.title("Comparaison des modèles : Avant vs Après Optimisation EFO")
    plt.ylim(0, 1)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Analyse des hyperparamètres
    print(f"\nANALYSE DES HYPERPARAMÈTRES:")
    print(f"   - Paramètre C optimal : {best_params[0]:.4f}")
    if best_params[0] < 1.0:
        print(" Modèle régularisé (favorise la généralisation)")
    elif best_params[0] > 1.0:
        print(" Modèle moins régularisé (favorise l'ajustement)")
    else:
        print(" Paramètre standard")
    
    print(f"\n PIPELINE TERMINÉ AVEC SUCCÈS!")
    return base_acc, opt_acc, best_params[0]


if __name__ == "__main__":
    try:
        base_accuracy, optimized_accuracy, best_C = main()
    except Exception as e:
        print(f"Erreur dans le pipeline: {e}")
        import traceback
        traceback.print_exc()