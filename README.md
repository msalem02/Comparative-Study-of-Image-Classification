# Comparative Study of Image Classification  
### Decision Tree vs. Naive Bayes vs. Feedforward Neural Network

---

## Overview

This project presents a comparative study of three major machine learning algorithms — Decision Tree, Naive Bayes, and Feedforward Neural Network (FNN) — for the task of image classification.  
It investigates how traditional machine learning models compare to neural networks in handling feature-based image data.

The study includes data preprocessing, feature extraction, training, evaluation, and performance comparison using consistent metrics.

---

## Objectives

- Extract representative features from a labeled image dataset  
- Implement three classification algorithms:
  - Decision Tree Classifier  
  - Naive Bayes Classifier  
  - Feedforward Neural Network  
- Evaluate and compare models using the same dataset and parameters  
- Analyze trade-offs in performance, accuracy, and computation time  

---

## Dataset and Preprocessing

The dataset consists of labeled images (e.g., traffic signs, objects, etc.).  
Each image is converted into numerical form through:
- HOG (Histogram of Oriented Gradients) feature extraction  
- PCA (Principal Component Analysis) for dimensionality reduction  
- Normalization and scaling for balanced input  

The resulting dataset is then split into training and testing subsets for evaluation.

---

## Project Structure

Comparative-Study-of-Image-Classification/
│
├── 1203022_Comparative_Study.ipynb   # Main Jupyter Notebook  
├── images/                           # Dataset or sample images  
├── results/                          # Accuracy and plots  
├── README.md                         # Documentation (this file)  
└── requirements.txt (optional)       # Python dependencies

---

## Implementation Details

### 1. Feature Extraction
- Extracted HOG features from images for consistent numeric input  
- Reduced feature dimensionality using PCA  
- Standardized data for all models  

### 2. Classifiers Implemented
- Decision Tree: entropy criterion, max depth tuning  
- Naive Bayes: GaussianNB  
- Feedforward Neural Network:  
  - Input layer: number of PCA features  
  - Hidden layers: ReLU activations  
  - Output layer: softmax classification  

### 3. Evaluation Metrics
- Accuracy  
- Precision / Recall / F1-score  
- Confusion Matrix visualization  
- Training time comparison  

---

## Results Summary

| Model                    | Accuracy (%) | Training Time | Comments |
|---------------------------|---------------|----------------|-----------|
| Decision Tree             | 84.7%         | Fast           | Sensitive to depth and pruning |
| Naive Bayes               | 81.2%         | Very fast      | Performs well with normalized data |
| Feedforward Neural Network| 92.6%         | Moderate       | Best performance overall |

Visualizations of confusion matrices and accuracy/loss plots are available in the notebook.

---

## Dependencies

Install dependencies using:
pip install numpy pandas scikit-learn matplotlib seaborn

---

## How to Run

1. Clone the repository
   git clone https://github.com/msalem02/Comparative-Study-of-Image-Classification.git
   cd Comparative-Study-of-Image-Classification

2. Open the notebook
   jupyter notebook 1203022_Comparative_Study.ipynb

3. Execute cells
   Run all cells sequentially to reproduce preprocessing, model training, and evaluation.

---

## Key Insights

- Classical models (Decision Tree, Naive Bayes) are faster but less accurate on complex image data.  
- Feedforward Neural Networks generalize better with enough data and optimized parameters.  
- PCA greatly reduces computation time while preserving classification performance.  
- Image preprocessing and feature extraction play a crucial role in model success.

---

## Future Enhancements

- Extend study to CNN-based models (e.g., LeNet, VGG)  
- Apply cross-validation for better statistical comparison  
- Include additional datasets and visual features (color histograms, edges, etc.)  
- Automate feature extraction pipeline  

---

## Author

Mohammed Salem  
Email: salemmohamad926@gmail.com  
LinkedIn: https://www.linkedin.com/in/msalem02  
GitHub: https://github.com/msalem02  

---

## License

This project is licensed under the MIT License.  
You may freely use, modify, and distribute this work with attribution.  
See the LICENSE file for full details.

---

## Acknowledgements

- scikit-learn and NumPy open-source libraries  
- Dataset providers and open-access resources  
- Birzeit University — Machine Learning Coursework Guidance  

---

## Citation

If you use this project or its methodology in academic work, please cite it as:

Salem, M. (2025). Comparative Study of Image Classification using Decision Tree, Naive Bayes, and Feedforward Neural Network. Birzeit University.
