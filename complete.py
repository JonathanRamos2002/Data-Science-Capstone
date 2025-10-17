import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from sklearn.inspection import permutation_importance
import joblib

def load_data():
    """Load and prepare the dataset using ucimlrepo"""
    try:
        # Fetch dataset
        online_shoppers_purchasing_intention_dataset = fetch_ucirepo(id=468)
        
        # Get features and target
        X = online_shoppers_purchasing_intention_dataset.data.features
        y = online_shoppers_purchasing_intention_dataset.data.targets
        
        # Combine features and target into a single dataframe
        df = pd.concat([X, y], axis=1)
        
        print("Dataset loaded successfully!")
        print(f"\nDataset shape: {df.shape}")
        
        # Print variable information
        print("\nVariable Information:")
        print(online_shoppers_purchasing_intention_dataset.variables)
        
        print("\nFirst few rows:")
        print(df.head(5))
        
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None
    

online_shoppers = load_data()

def explore_data(df):
    """Perform initial data exploration"""
    if df is None:
        return
    
    print("\n=== Data Exploration ===")
    
    # Basic information
    print("\nDataset Info:")
    print(df.info())
    
    # Statistical summary
    print("\nStatistical Summary:")
    print(df.describe())
    
    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # Target variable distribution
    print("\nTarget Variable Distribution (Revenue):")
    print(df['Revenue'].value_counts(normalize=True))


explore_data(online_shoppers)

def visualize_target_distribution(df):
    """Create visualizations for target distribution and relationships"""
    if df is None:
        return
    
    # Set up the figure
    plt.figure(figsize=(15, 10))
    
    # 1. Target Distribution (helps understand the class balance/imbalance of the data)
    plt.subplot(2, 2, 1)
    sns.countplot(x='Revenue', data=df)
    plt.title('Distribution of Purchase Decisions')
    plt.xlabel('Made Purchase (1) or Not (0)')
    plt.ylabel('Count')
    
    # 2. Revenue by Visitor Type (helps identify which visitor types are more likely to make a purchase)
    plt.subplot(2, 2, 2)
    sns.countplot(x='VisitorType', hue='Revenue', data=df)
    plt.title('Purchase Distribution by Visitor Type')
    plt.xlabel('Visitor Type')
    plt.ylabel('Count')
    
    # 3. Revenue by Weekend (helps identify if the time of the visit affects the purchase decision)
    plt.subplot(2, 2, 3)
    sns.countplot(x='Weekend', hue='Revenue', data=df)
    plt.title('Purchase Distribution by Weekend')
    plt.xlabel('Weekend (True/False)')
    plt.ylabel('Count')
    
    # 4. Revenue by Month (helps identify if the time of the visit affects the purchase decision)
    plt.subplot(2, 2, 4)
    sns.countplot(x='Month', hue='Revenue', data=df, order=sorted(df['Month'].unique()))
    plt.title('Purchase Distribution by Month')
    plt.xlabel('Month')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # 5. Numerical Features vs Revenue
    numerical_features = ['Administrative_Duration', 'Informational_Duration', 
                         'ProductRelated_Duration', 'BounceRates', 'ExitRates']
    
    plt.figure(figsize=(15, 10))
    for i, feature in enumerate(numerical_features, 1):
        plt.subplot(2, 3, i)
        sns.boxplot(x='Revenue', y=feature, data=df)
        plt.title(f'{feature} by Purchase Decision')
    plt.tight_layout()
    plt.show()

visualize_target_distribution(online_shoppers)

def preprocess_data(df):
    """Preprocess the data for modeling"""
    if df is None:
        return None, None, None, None
    
    # Separate features and target
    X = df.drop('Revenue', axis=1)
    y = df['Revenue']
    
    # Define numerical and categorical features
    numerical_features = ['Administrative_Duration', 'Informational_Duration', 
                         'ProductRelated_Duration', 'BounceRates', 'ExitRates', 
                         'PageValues', 'SpecialDay']
    categorical_features = ['Month', 'VisitorType', 'Weekend', 'OperatingSystems', 
                          'Browser', 'Region', 'TrafficType']
    
    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features), # scales/normalizes numerical features
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features) # converts categorical data to binary data, allowing us to use it in our machine learning algorithms
        ])
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split( # 80% training 20% testing split
        X, y, test_size=0.2, random_state=0, stratify=y) # stratify=y ensures balanced representation of target variable (revenue)
    
    print("\n=== Data Preprocessing ===")
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    print(f"Class distribution in training set:\n{y_train.value_counts(normalize=True)}")
    
    return X_train, X_test, y_train, y_test, preprocessor


X_train, X_test, y_train, y_test, preprocessor = preprocess_data(online_shoppers)

def plot_confusion_matrix(conf_matrix, model_name):
    """Plot confusion matrix heatmap"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Purchase', 'Purchase'],
                yticklabels=['No Purchase', 'Purchase'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()


def analyze_feature_importance(model, X_test, y_test, feature_names):
    """Analyze feature importance using permutation importance"""
    # Convert sparse matrix to dense array if necessary
    if hasattr(X_test, 'toarray'):
        X_test = X_test.toarray()
    
    result = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=0, n_jobs=-1)
    
    # Get feature importance
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance_mean': result.importances_mean,
        'importance_std': result.importances_std
    })
    
    # Sort by importance
    importance = importance.sort_values('importance_mean', ascending=False)
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    plt.barh(importance['feature'], importance['importance_mean'])
    plt.xlabel('Feature Importance')
    plt.title('Feature Importance Analysis')
    plt.tight_layout()
    plt.show()
    
    return importance


def evaluate_model(model, X_test, y_test, model_name, preprocessor):
    """Evaluate model performance with multiple metrics"""
    # Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    
    # Print results
    print(f"\n{model_name} Results:")
    print(f"Best parameters: {model.get_params()}")
    print("\nModel Performance Metrics:")
    print(f"F1 Score: {f1:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(conf_matrix, model_name)
    
    # Get feature names from the fitted preprocessor in the pipeline
    all_feature_names = []
    fitted_preprocessor = model.named_steps['preprocessor']
    
    for name, transformer, features in fitted_preprocessor.transformers_:
        if name == 'num':
            all_feature_names.extend(features)
        elif name == 'cat':
            # Get feature names from the fitted OneHotEncoder
            if hasattr(transformer, 'get_feature_names_out'):
                all_feature_names.extend(transformer.get_feature_names_out(features))
            else:
                all_feature_names.extend(features)
    
    # Analyze feature importance using transformed data and classifier directly
    print("\nAnalyzing Feature Importance...")
    importance = analyze_feature_importance(
        model.named_steps['classifier'],
        model.named_steps['preprocessor'].transform(X_test),
        y_test,
        all_feature_names
    )
    print("\nTop 10 Most Important Features:")
    print(importance.head(10))
    
    # Save detailed results
    results = {
        'model_name': model_name,
        'metrics': {
            'f1': f1,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'balanced_accuracy': balanced_acc
        },
        'parameters': model.get_params(),
        'confusion_matrix': conf_matrix.tolist(),
        'feature_importance': importance.to_dict()
    }
    
    return results


def train_logistic_regression(X_train, X_test, y_train, y_test, preprocessor):
    """Train and evaluate Logistic Regression model with hyperparameter tuning"""
    print("\n=== Training Logistic Regression Model ===")
    
    # Create pipeline with preprocessor and classifier
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(random_state=0, class_weight='balanced', max_iter=1000))
    ])
    
    # Define parameter grid
    param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10, 100],
        'classifier__solver': ['lbfgs', 'liblinear']
    }
    
    # Perform grid search
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1,
        verbose=2
    )
    
    # Train model
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    # Evaluate and save model
    evaluate_model(best_model, X_test, y_test, "Logistic Regression", preprocessor)
    joblib.dump(best_model, 'logistic_regression_model.pkl')
    print("Model saved as logistic_regression_model.pkl")
    
    return best_model, grid_search.best_params_


# Store model information for later comparison
models_info = {}
logistic_regression_model, logistic_regression_params = train_logistic_regression(X_train, X_test, y_train, y_test, preprocessor)
models_info['Logistic Regression'] = {'model': logistic_regression_model, 'params': logistic_regression_params}

def train_decision_tree(X_train, X_test, y_train, y_test, preprocessor):
    """Train and evaluate Decision Tree model with hyperparameter tuning"""
    print("\n=== Training Decision Tree Model ===")
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=0, class_weight='balanced'))
    ])
    
    param_grid = {
        'classifier__max_depth': [None, 5, 10, 20],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
    
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1,
        verbose=2
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    evaluate_model(best_model, X_test, y_test, "Decision Tree", preprocessor)
    joblib.dump(best_model, 'decision_tree_model.pkl')
    print("Model saved as decision_tree_model.pkl")
    
    return best_model, grid_search.best_params_


decision_tree_model, decision_tree_params = train_decision_tree(X_train, X_test, y_train, y_test, preprocessor)
models_info['Decision Tree'] = {'model': decision_tree_model, 'params': decision_tree_params}    

def train_svm(X_train, X_test, y_train, y_test, preprocessor):
    """Train and evaluate SVM model with hyperparameter tuning"""
    print("\n=== Training SVM Model ===")
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', SVC(random_state=0, probability=True, class_weight='balanced'))
    ])
    
    param_grid = {
        'classifier__C': [0.1, 1, 10],
        'classifier__kernel': ['linear', 'rbf'],
        'classifier__gamma': ['scale', 'auto']
    }
    
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1,
        verbose=2
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    evaluate_model(best_model, X_test, y_test, "SVM", preprocessor)
    joblib.dump(best_model, 'svm_model.pkl')
    print("Model saved as svm_model.pkl")
    
    return best_model, grid_search.best_params_


svm_model, svm_params = train_svm(X_train, X_test, y_train, y_test, preprocessor)
models_info['SVM'] = {'model': svm_model, 'params': svm_params}    

def plot_model_comparison(results_df):
    """Plot comparison of model performances"""
    plt.figure(figsize=(10, 6))
    metrics = ['F1 Score', 'Precision', 'Recall']
    
    x = np.arange(len(results_df['Model']))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        plt.bar(x + i*width, results_df[metric], width, label=metric)
    
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.xticks(x + width, results_df['Model'], rotation=45)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()


def compare_models(models, X_test, y_test):
    """Compare all models using F1 score"""
    print("\n=== Model Comparison ===")
    best_model_info = {'name': None, 'f1': 0, 'model': None}
    
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        # Calculate weighted F1 score (average of F1 scores for each class, weighted by the number of samples in each class, to account for class imbalance)
        f1 = f1_score(y_test, y_pred, average='weighted')
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        
        results.append({
            'Model': name,
            'F1 Score': f1,
            'Precision': precision,
            'Recall': recall
        })
        
        if f1 > best_model_info['f1']:
            best_model_info = {
                'name': name,
                'f1': f1,
                'model': model
            }
    
    # Display comparison table
    results_df = pd.DataFrame(results)
    print("\nModel Comparison Results:")
    print(results_df.to_string(index=False))
    
    print(f"\nBest Model: {best_model_info['name']}")
    print(f"Best F1 Score: {best_model_info['f1']:.4f}")
    
    # Plot comparison
    plot_model_comparison(results_df)
    
    return best_model_info


models = {name: info['model'] for name, info in models_info.items()}
best_model_info = compare_models(models, X_test, y_test)
    
# Save all model parameters and results
final_results = {
    'logistic_regression': logistic_regression_params,
    'decision_tree': decision_tree_params,
    'svm': svm_params,
    'best_model': {
        'name': best_model_info['name'],
        'f1_score': best_model_info['f1']
    }
}

print("\nAll models have been trained, evaluated, and saved!")