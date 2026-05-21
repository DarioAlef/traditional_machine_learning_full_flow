import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def evaluate_and_save_cm(model, X_test, y_test, output_dir: str):
    """Evaluates the model and saves a confusion matrix plot."""
    os.makedirs(output_dir, exist_ok=True)
    
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - Fashion MNIST (XGBoost)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    output_path = os.path.join(output_dir, 'confusion_matrix_tuned.png')
    plt.savefig(output_path)
    plt.close()
    print(f"Confusion matrix saved to {output_path}")
