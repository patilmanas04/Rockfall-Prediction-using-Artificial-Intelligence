# Rockfall Prediction Using Artificial Intelligence

This project explores surface-crack detection with a convolutional neural network and rockfall classification with XGBoost. It includes training and cross-validation notebooks, example images, a synthetic dataset, and a browser-based assessor.

- `cracks_prediction_cnn_model_training.ipynb` trains the CNN using the Surface Crack Detection dataset downloaded by the notebook.
- `synthetic_dataset_generator.py` creates the tabular dataset used by `xgboost_model_training.ipynb`.
- `cnn_five_fold_validation.ipynb` and `xgboost_five_fold_validation.ipynb` contain cross-validation experiments.
- `hybrid_model.py` combines the image and tabular models. Place the CNN weights it expects in `saved_models/` after training or copy them from the original local project.

The local surface-crack dataset and large CNN checkpoints are excluded from Git. The XGBoost model and synthetic sample data are included.
