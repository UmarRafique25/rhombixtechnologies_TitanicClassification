import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib


def main():
    root = os.path.join(os.path.dirname(__file__), '..')
    data_path = os.path.join(root, 'data', 'train.csv')

    df = pd.read_csv(data_path)

    if 'Survived' not in df.columns:
        raise RuntimeError('train.csv must contain a Survived column as target')

    # Basic drop of identifiers and high-cardinality/text fields
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=c)

    y = df['Survived']
    X = df.drop(columns=['Survived'])

    # Numeric and categorical column lists
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # Imputers and transformers
    num_transformer = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    cat_transformer = make_pipeline(
        SimpleImputer(strategy='most_frequent'),
        OneHotEncoder(handle_unknown='ignore')
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols),
        ],
        remainder='drop'
    )

    clf = make_pipeline(preprocessor, LogisticRegression(max_iter=1000))

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    print('\nValidation classification report:\n')
    print(classification_report(y_val, preds))

    models_dir = os.path.join(root, 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'logreg_pipeline.joblib')
    joblib.dump(clf, model_path)
    print(f'Model saved to: {model_path}')


if __name__ == '__main__':
    main()
