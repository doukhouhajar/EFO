# EFO-3D  
**Particle Electrification Optimization for Hyperparameter Tuning in 3D Tree Classification**

This repository contains the official implementation of my work on **hyperparameter optimization for tree classification in 3D point clouds** using the **Electrification Optimization (EFO) algorithm**, extended with **Hidden Markov Models (HMM)** and **Fuzzy Logic** for improved convergence and stability.  

My methodology integrates **PointNet feature extraction** with classical classifiers (SVM, KNN, Decision Tree, Neural Network), whose hyperparameters are automatically optimized via EFO.  
Experiments on a real dataset of 477 tree point clouds demonstrate significant performance gains — including a **+50% accuracy improvement for Neural Networks**.

---

## Overview
- **Problem:** Classifying tree species from raw 3D point clouds is challenging due to high-dimensional data and sensitivity to hyperparameters.  
- **Solution:** We introduce a novel bio-inspired optimizer — **EFO** — modeling electrostatic interactions between charged particles to explore hyperparameter space efficiently.  
- **Enhancements:**  
  - **HMM smoothing** → stabilizes convergence trajectories.  
  - **Fuzzy logic adaptation** → dynamically adjusts interaction forces.  
- **Outcome:** EFO significantly outperforms baseline grid/random search approaches in terms of both **accuracy** and **computational cost**.

---

## Features
- Implementation of the **EFO algorithm** with configurable swarm size, iterations, and adaptive parameters.  
- Integration with **PointNet** for 3D feature extraction.  
- Comparison across **SVM, KNN, Decision Tree, and Neural Network** classifiers.  
- Evaluation on a real-world **forest point cloud dataset (477 samples)**.  
- Visualization modules: PCA projection, confusion matrices, and convergence curves.  

---

## Methodology
1. **Preprocessing**: raw `.xyz` / `.txt` point clouds → normalized input.  
2. **Feature extraction**: PointNet generates 1024-D feature vectors.  
3. **Dimensionality reduction**: PCA ensures >98% variance retention.  
4. **Classification models**: SVM, KNN, Decision Tree, Neural Network.  
5. **Hyperparameter optimization**:  
   - Objective = validation accuracy.  
   - Search guided by **EFO + HMM + Fuzzy Logic**.  

---


