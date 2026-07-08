import pandas as pd

def preprocess_input(input_data, features):

    # Create dataframe
    df = pd.DataFrame([input_data])

    # One Hot Encoding
    df = pd.get_dummies(df)

    # Add missing columns
    for col in features:
        if col not in df.columns:
            df[col] = 0

    # Remove extra columns
    df = df.reindex(columns=features, fill_value=0)

    return df