from src.data_loader import load_data
from src.model import train_model
from src.evaluate import evaluate_and_save_cm

def main():
    print("Loading data...")
    X_train, y_train = load_data('dataset/fashion_minist_csv/fashion_train.csv')
    X_test, y_test = load_data('dataset/fashion_minist_csv/fashion_test.csv')
    
    print("Training XGBoost model...")
    model = train_model(X_train, y_train)
    
    print("Evaluating and generating confusion matrix...")
    evaluate_and_save_cm(model, X_test, y_test, 'outputs')
    
    print("Done!")

if __name__ == "__main__":
    main()
