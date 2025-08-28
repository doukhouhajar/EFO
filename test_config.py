import matplotlib.pyplot as plt
import numpy as np
import torch
from preprocessing import get_dataloaders
from models import PointNetEncoder, FeatureExtractorClassifier, extract_features_with_pointnet
from efo import EFO
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def test_configuration(min_files_per_class, test_name):
    """
    Test une configuration avec un nombre minimum de fichiers par classe
    """
    print(f"\n{'='*60}")
    print(f"TEST: {test_name} (min_files_per_class={min_files_per_class})")
    print(f"{'='*60}")
    
    try:
        # Chargement des données
        train_loader, val_loader, test_loader = get_dataloaders(
            "./dataset", batch_size=4, min_files_per_class=min_files_per_class)
        
        total_samples = len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)
        num_classes = len(set([label for _, label in train_loader.dataset.data]))
        
        print(f"Données chargées:")
        print(f"  - Classes: {num_classes}")
        print(f"  - Échantillons totaux: {total_samples}")
        print(f"  - Train/Val/Test: {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")
        print(f"  - Échantillons/classe moyen: {total_samples/num_classes:.1f}")
        
        if total_samples < 30:
            print("ATTENTION: Dataset trop petit, test annulé")
            return None
            
        # Extraction des features
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        encoder = PointNetEncoder()
        X_train, y_train = extract_features_with_pointnet(train_loader, encoder, device=device)
        X_val, y_val = extract_features_with_pointnet(val_loader, encoder, device=device)
        X_test, y_test = extract_features_with_pointnet(test_loader, encoder, device=device)
        
        print(f"Features extraites: {X_train.shape}")
        
        # Réduction de dimensionalité si nécessaire
        if X_train.shape[1] > X_train.shape[0]:
            n_components = min(50, X_train.shape[0] - 1)
            print(f"Réduction PCA: {X_train.shape[1]} -> {n_components} dimensions")
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            pca = PCA(n_components=n_components)
            X_train = pca.fit_transform(X_train_scaled)
            X_val = pca.transform(X_val_scaled)
            X_test = pca.transform(X_test_scaled)
            
            print(f"Variance expliquée: {pca.explained_variance_ratio_.sum():.3f}")
        
        # Test SVM de base
        base_model = FeatureExtractorClassifier(model_type='svm', C=1.0, class_weight='balanced')
        base_model.fit(X_train, y_train)
        base_acc = base_model.score(X_test, y_test)
        
        # Optimisation rapide avec EFO
        def svm_objective(params):
            C = params[0]
            model = FeatureExtractorClassifier(model_type='svm', C=C, class_weight='balanced')
            model.fit(X_train, y_train)
            return model.score(X_val, y_val)
        
        bounds = [(0.1, 10)]
        efo = EFO(objective_func=svm_objective, bounds=np.array(bounds), 
                  num_particles=5, max_iter=5)  # Configuration rapide
        
        best_params, best_val_score = efo.optimize()
        
        # Test du modèle optimisé
        opt_model = FeatureExtractorClassifier(model_type='svm', C=best_params[0], class_weight='balanced')
        opt_model.fit(X_train, y_train)
        opt_acc = opt_model.score(X_test, y_test)
        
        # Résultats
        improvement = opt_acc - base_acc
        print(f"\nRÉSULTATS:")
        print(f"  - SVM Base: {base_acc:.4f}")
        print(f"  - SVM Optimisé (C={best_params[0]:.3f}): {opt_acc:.4f}")
        print(f"  - Amélioration: {improvement:+.4f} ({improvement/base_acc*100:+.1f}%)")
        
        return {
            'config': test_name,
            'min_files': min_files_per_class,
            'num_classes': num_classes,
            'total_samples': total_samples,
            'base_acc': base_acc,
            'opt_acc': opt_acc,
            'improvement': improvement,
            'best_C': best_params[0]
        }
        
    except Exception as e:
        print(f"ERREUR: {e}")
        return None

def main():
    """
    Test de différentes configurations pour trouver le meilleur compromis
    """
    print("TEST DE CONFIGURATIONS POUR OPTIMISER LES PERFORMANCES")
    print("Objectif: Trouver le meilleur compromis nombre de classes vs performances")
    
    # Configurations à tester
    configs = [
        (6, "Configuration Équilibrée (6+ fichiers/classe)"),
        (8, "Configuration Conservatrice (8+ fichiers/classe)"),
        (5, "Configuration Maximale (5+ fichiers/classe)"),
        (10, "Configuration Minimaliste (10+ fichiers/classe)")
    ]
    
    results = []
    
    for min_files, name in configs:
        result = test_configuration(min_files, name)
        if result:
            results.append(result)
    
    if not results:
        print("Aucun test réussi!")
        return
    
    # Analyse comparative
    print(f"\n{'='*80}")
    print("COMPARAISON DES CONFIGURATIONS")
    print(f"{'='*80}")
    
    best_config = max(results, key=lambda x: x['opt_acc'])
    
    print(f"{'Configuration':<25} {'Classes':<8} {'Samples':<8} {'Base':<8} {'Optimisé':<10} {'Amélioration':<12}")
    print("-" * 80)
    
    for r in sorted(results, key=lambda x: x['opt_acc'], reverse=True):
        print(f"{r['config'][:24]:<25} {r['num_classes']:<8} {r['total_samples']:<8} "
              f"{r['base_acc']:.3f}    {r['opt_acc']:.3f}      {r['improvement']:+.3f} ({r['improvement']/r['base_acc']*100:+.1f}%)")
    
    print(f"\nMEILLEURE CONFIGURATION: {best_config['config']}")
    print(f"  - {best_config['num_classes']} classes avec {best_config['total_samples']} échantillons")
    print(f"  - Accuracy optimisée: {best_config['opt_acc']:.4f}")
    print(f"  - C optimal: {best_config['best_C']:.3f}")
    
    # Visualisation
    if len(results) > 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Graphique 1: Accuracy vs Nombre de classes
        x = [r['num_classes'] for r in results]
        y_base = [r['base_acc'] for r in results]
        y_opt = [r['opt_acc'] for r in results]
        
        ax1.scatter(x, y_base, color='red', label='SVM Base', s=100)
        ax1.scatter(x, y_opt, color='blue', label='SVM Optimisé', s=100)
        ax1.plot(x, y_base, color='red', alpha=0.5, linestyle='--')
        ax1.plot(x, y_opt, color='blue', alpha=0.5, linestyle='--')
        ax1.set_xlabel('Nombre de classes')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Performance vs Complexité')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Graphique 2: Amélioration vs Échantillons/classe
        samples_per_class = [r['total_samples']/r['num_classes'] for r in results]
        improvements = [r['improvement'] for r in results]
        
        ax2.scatter(samples_per_class, improvements, color='green', s=100)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax2.set_xlabel('Échantillons par classe (moyenne)')
        ax2.set_ylabel('Amélioration accuracy')
        ax2.set_title('Amélioration vs Densité de données')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    # Recommandation finale
    print(f"\nRECOMMANDATION:")
    print(f"Lancez train_and_compare.py avec min_files_per_class={best_config['min_files']}")
    print(f"Cela vous donnera {best_config['num_classes']} classes et une accuracy d'environ {best_config['opt_acc']:.3f}")

if __name__ == "__main__":
    main()