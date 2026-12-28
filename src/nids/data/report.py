from .unsw import CATEGORICAL, NOT_INPUTS, RAW, read_unsw


def unsw_report(raw_dir=RAW):
    "Data quality numbers of UNSW-NB15 for the report"
    train, test = read_unsw("train", raw_dir), read_unsw("test", raw_dir)
    inputs = list(train.columns.drop(NOT_INPUTS))
    row = [*inputs, "label"]
    unique = train.drop_duplicates(subset=row)
    in_train = test[row].merge(unique[row].assign(found=True), on=row, how="left")["found"].notna()

    return {
        "train": describe(train),
        "train_without_duplicates": describe(unique),
        "test": describe(test),
        "constant_features_train": [name for name in inputs if unique[name].nunique() == 1],
        "train_rows_with_same_features_and_other_label": int(
            unique.duplicated(subset=inputs, keep=False).sum()
        ),
        "test_duplicate_rows": int(test.duplicated(subset=row).sum()),
        "test_rows_present_in_train": int(in_train.sum()),
        "categories_train": {name: int(unique[name].nunique()) for name in CATEGORICAL},
    }


def describe(df):
    "Number of rows, share of attacks and rows of each traffic category"
    return {
        "rows": len(df),
        "attack_share": round(float(df["label"].mean()), 4),
        "rows_by_category": {str(k): int(v) for k, v in df["attack_cat"].value_counts().items()},
    }
