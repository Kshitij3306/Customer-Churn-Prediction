import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def load_data(file_path):
    """
    Load customer churn dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(    
            f"Dataset not found at: {file_path}\n"
            "Please place customer_churn.csv inside the data folder."
        )

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    return df


def clean_data(df):
    """
    Clean the dataset.
    """
    df = df.copy()

    # Remove unnecessary customer ID
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Fill missing numerical values with median
    numerical_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns

    for column in numerical_columns:
        df[column] = df[column].fillna(df[column].median())

    # Fill missing categorical values with mode
    categorical_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for column in categorical_columns:
        if df[column].isnull().sum() > 0:
            df[column] = df[column].fillna(
                df[column].mode()[0]
            )

    # Convert target column
    if "Churn" in df.columns:
        df["Churn"] = (
            df["Churn"]
            .astype(str)
            .str.strip()
            .map({
                "Yes": 1,
                "No": 0,
                "1": 1,
                "0": 0
            })
        )

    # Remove rows where target could not be mapped
    df = df.dropna(subset=["Churn"])

    df["Churn"] = df["Churn"].astype(int)

    print("Data cleaning completed!")
    print(f"Missing values remaining: {df.isnull().sum().sum()}")

    return df


def split_features_target(df):
    """
    Separate input features and target.
    """
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    return X, y


def create_preprocessor(X):
    """
    Create preprocessing pipeline.
    """

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    print("\nNumerical Features:")
    print(numerical_features)

    print("\nCategorical Features:")
    print(categorical_features)

    numerical_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                numerical_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    return preprocessor


def prepare_data(file_path):
    """
    Complete data preparation function.
    """

    df = load_data(file_path)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nCleaning data...")
    df = clean_data(df)

    X, y = split_features_target(df)

    preprocessor = create_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTrain-Test Split Completed!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )