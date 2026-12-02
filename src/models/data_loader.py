import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import SimpleImputer

DATA_PATH = Path("data/processed/features_1700_v2.csv")

METADATA_COLS = [
    "forecast_date",
    "target_datetime",
    "information_cutoff",
    "target_direction",
    "system_direction",
    "smp_direction_id",
]


def encode_categorical_features(df):
    """
    Kategorik string yön kolonlarını modellerin kullanabilmesi için sayısal kodlar.
    """
    df = df.copy()
    
    # YAL -> 1.0, YAT -> 0.0, DENGE -> 0.5
    dir_map = {"YAL": 1.0, "YAT": 0.0, "DENGE": 0.5}
    for col in ["direction_snapshot_lag_1d", "direction_snapshot_lag_2d", "direction_snapshot_lag_7d"]:
        if col in df.columns:
            df[col] = df[col].map(dir_map)
            
    # Enerji Açığı -> 1.0, Enerji Fazlası -> 0.0, Dengede -> 0.5
    sys_map = {"Enerji Açığı": 1.0, "Enerji Fazlası": 0.0, "Dengede": 0.5}
    for col in [
        "system_direction_at_17",
        "system_direction_snapshot_lag_1d",
        "system_direction_snapshot_lag_2d",
        "system_direction_snapshot_lag_7d"
    ]:
        if col in df.columns:
            df[col] = df[col].map(sys_map)
            
    return df


def load_data(filter_denge=True):
    df = pd.read_csv(DATA_PATH)
    df["target_datetime"] = pd.to_datetime(df["target_datetime"])
    df["forecast_date"] = pd.to_datetime(df["forecast_date"])
    df["target_year"] = df["target_datetime"].dt.year
    
    # Hedefi eksik olan son yayın gecikmesi saatlerini (son 87 saat) çıkar
    df = df.dropna(subset=["target_direction"]).copy()
    
    # String lag kolonlarını sayısal kodla
    df = encode_categorical_features(df)
    
    if filter_denge:
        # İkili sınıflandırma için DENGE (%2.4) saatlerini filtrele
        df = df[df["target_direction"].isin(["YAL", "YAT"])].copy()
    
    # Binary target: YAL -> 1, YAT -> 0 (DENGE varsa 0)
    df["target_binary"] = (df["target_direction"] == "YAL").astype(int)
    
    feature_cols = [
        c for c in df.columns 
        if c not in METADATA_COLS and c != "target_binary"
    ]
    
    # Sadece sayısal özelliklerin seçildiğinden emin ol
    feature_cols = [c for c in feature_cols if np.issubdtype(df[c].dtype, np.number)]
    
    return df, feature_cols


def get_macro_splits(df, feature_cols):
    """
    2024 -> Train
    2025 -> Validation
    2026 -> Out-of-sample Test
    """
    train_mask = df["target_year"] == 2024
    val_mask = df["target_year"] == 2025
    test_mask = df["target_year"] == 2026
    
    X_train = df.loc[train_mask, feature_cols].copy()
    y_train = df.loc[train_mask, "target_binary"].values
    
    X_val = df.loc[val_mask, feature_cols].copy()
    y_val = df.loc[val_mask, "target_binary"].values
    
    X_test = df.loc[test_mask, feature_cols].copy()
    y_test = df.loc[test_mask, "target_binary"].values
    
    # Eksik değerleri train medyanı ile doldur
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=feature_cols, index=X_val.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=feature_cols, index=X_test.index)
    
    splits = {
        "train": (X_train_imp, y_train, df.loc[train_mask]),
        "val": (X_val_imp, y_val, df.loc[val_mask]),
        "test": (X_test_imp, y_test, df.loc[test_mask]),
        "imputer": imputer
    }
    return splits


def get_walk_forward_folds(df, feature_cols, n_splits=5):
    """
    Expanding window Walk-Forward CV:
    Geçmişte eğit, bir sonraki blokta test et.
    """
    df_sorted = df.sort_values("target_datetime").reset_index(drop=True)
    total_len = len(df_sorted)
    
    initial_train_size = int(total_len * 0.40)
    test_step = (total_len - initial_train_size) // n_splits
    
    folds = []
    for i in range(n_splits):
        train_end = initial_train_size + i * test_step
        test_end = min(train_end + test_step, total_len) if i < n_splits - 1 else total_len
        
        train_df = df_sorted.iloc[:train_end]
        test_df = df_sorted.iloc[train_end:test_end]
        
        X_train = train_df[feature_cols].copy()
        y_train = train_df["target_binary"].values
        
        X_test = test_df[feature_cols].copy()
        y_test = test_df["target_binary"].values
        
        imputer = SimpleImputer(strategy="median")
        X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_cols)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=feature_cols)
        
        folds.append({
            "fold": i + 1,
            "train_start": train_df["target_datetime"].min(),
            "train_end": train_df["target_datetime"].max(),
            "test_start": test_df["target_datetime"].min(),
            "test_end": test_df["target_datetime"].max(),
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "test_df": test_df,
        })
        
    return folds
