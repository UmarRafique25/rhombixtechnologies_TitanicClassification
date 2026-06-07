import os
import pandas as pd
import joblib


def main():
    root = os.path.join(os.path.dirname(__file__), '..')
    model_path = os.path.join(root, 'models', 'logreg_pipeline.joblib')
    test_path = os.path.join(root, 'data', 'test.csv')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found at {model_path}. Run src/train.py first.')
    if not os.path.exists(test_path):
        raise FileNotFoundError(f'Test file not found at {test_path}.')

    clf = joblib.load(model_path)
    df = pd.read_csv(test_path)

    # Keep PassengerId for submission if present
    pid = None
    if 'PassengerId' in df.columns:
        pid = df['PassengerId']

    # Drop columns we removed during training if present
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    preds = clf.predict(X)

    out = pd.DataFrame({'Predicted': preds})
    if pid is not None:
        out.insert(0, 'PassengerId', pid.values)
        out = out.rename(columns={'Predicted': 'Survived'})

    out_path = os.path.join(root, 'models', 'predictions.csv')
    out.to_csv(out_path, index=False)
    print(f'Saved predictions to: {out_path}')
    print(out.head())


if __name__ == '__main__':
    main()
