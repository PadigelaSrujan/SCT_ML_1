import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Load the training data
    train_path = 'train (1).csv'
    test_path = 'test (1).csv'
    
    print("Loading data...")
    try:
        df = pd.read_csv(train_path)
    except FileNotFoundError:
        print(f"Error: Could not find {train_path}.")
        return

    # Features: Square Footage, Number of Bedrooms, Number of Bathrooms
    # We will engineer these features from the available columns
    
    print("Engineering features...")
    # 1. Square Footage: Above ground living area + Total basement area
    # Fill NaN in TotalBsmtSF with 0 (no basement)
    df['TotalBsmtSF'] = df['TotalBsmtSF'].fillna(0)
    df['Total_Square_Footage'] = df['GrLivArea'] + df['TotalBsmtSF']
    
    # 2. Number of Bathrooms: Full Bath + 0.5 * Half Bath + Basement Full Bath + 0.5 * Basement Half Bath
    for col in ['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath']:
        df[col] = df[col].fillna(0)
        
    df['Total_Bathrooms'] = (df['FullBath'] + 
                             0.5 * df['HalfBath'] + 
                             df['BsmtFullBath'] + 
                             0.5 * df['BsmtHalfBath'])
                             
    # 3. Number of Bedrooms: Bedrooms above grade
    df['Total_Bedrooms'] = df['BedroomAbvGr'].fillna(0)
    
    # Target variable
    target = 'SalePrice'
    
    # Select our final features
    features = ['Total_Square_Footage', 'Total_Bedrooms', 'Total_Bathrooms']
    
    X = df[features]
    y = df[target]
    
    # Check for any remaining missing values
    if X.isnull().sum().sum() > 0:
        print("Handling missing values in features...")
        X = X.fillna(X.median())
        
    # Split the data into training and validation sets (80% train, 20% validation)
    print("Splitting data into train and validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train the Linear Regression model
    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions on the validation set
    y_pred = model.predict(X_val)
    
    # Evaluate the model
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Mean Squared Error (MSE): ${mse:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"R-squared (R2): {r2:.4f}")
    
    # Display the learned coefficients
    print("\n--- Model Coefficients ---")
    print(f"Intercept: ${model.intercept_:,.2f}")
    for feature, coef in zip(features, model.coef_):
        print(f"{feature}: ${coef:,.2f}")

    # Plot Actual vs Predicted prices
    plt.figure(figsize=(10, 6))
    plt.scatter(y_val, y_pred, alpha=0.5, color='blue')
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
    plt.xlabel('Actual Sale Price ($)')
    plt.ylabel('Predicted Sale Price ($)')
    plt.title('Linear Regression: Actual vs Predicted House Prices')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('actual_vs_predicted.png')
    print("\nSaved scatter plot to 'actual_vs_predicted.png'")
    
    # Predict on the test set and create a submission file
    print("\nGenerating predictions for test set...")
    try:
        test_df = pd.read_csv(test_path)
        
        test_df['TotalBsmtSF'] = test_df['TotalBsmtSF'].fillna(0)
        test_df['Total_Square_Footage'] = test_df['GrLivArea'] + test_df['TotalBsmtSF']
        
        for col in ['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath']:
            test_df[col] = test_df[col].fillna(0)
            
        test_df['Total_Bathrooms'] = (test_df['FullBath'] + 
                                 0.5 * test_df['HalfBath'] + 
                                 test_df['BsmtFullBath'] + 
                                 0.5 * test_df['BsmtHalfBath'])
                                 
        test_df['Total_Bedrooms'] = test_df['BedroomAbvGr'].fillna(0)
        
        X_test = test_df[features]
        X_test = X_test.fillna(X_test.median())
        
        test_predictions = model.predict(X_test)
        
        submission = pd.DataFrame({
            'Id': test_df['Id'],
            'SalePrice': test_predictions
        })
        
        submission.to_csv('submission.csv', index=False)
        print("Predictions saved to 'submission.csv'")
        
    except FileNotFoundError:
        print(f"Could not find {test_path} to generate submission.")

if __name__ == "__main__":
    main()
