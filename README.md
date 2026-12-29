# Basic ML Project

Small, self-contained Python scripts for practising NumPy basics and core machine-learning models with scikit-learn.

## Scripts

### NumPy basics
| Script | Topic |
|---|---|
| `numpy_scalar_example.py` | Scalars |
| `numpy_vector_example.py` | Vectors |
| `numpy_matrix_example.py` | Matrices |
| `numpy_tensor_3d_example.py` | 3D tensors |
| `numpy_tensor_4d_example.py` | 4D tensors |

### Regression
| Script | Topic |
|---|---|
| `linear_regression_study_hours_prediction.py` | Predict marks from study hours |
| `linear_regression_temperature_plot.py` | Linear regression with a Matplotlib plot |
| `polynomial_interaction_regression.py` | Polynomial and interaction features |
| `Encoder.py` | One-hot encoding categorical features for house-price regression, on synthetic data |

### Classification and clustering
| Script | Topic |
|---|---|
| `logistic_regression_prediction.py` | Logistic regression |
| `kmeans_student_marks_clustering.py` | K-Means on student marks |
| `kmeans_heart_dataset_clustering.py` | K-Means on a heart-disease dataset |

## Tests

```bash
python -m unittest discover -s tests -v
```

## Setup

```bash
pip install -r requirements.txt
python linear_regression_study_hours_prediction.py
```

`kmeans_heart_dataset_clustering.py` needs a heart-disease CSV with a `trestbps` column. Pass its path, or place it here as `heart.csv`:

```bash
python kmeans_heart_dataset_clustering.py path/to/heart.csv
```
