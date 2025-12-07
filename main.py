"""
Основной файл с решением соревнования
Здесь должен быть весь ваш код для создания предсказаний
"""


import os
import pandas as pd
import numpy as np
import random
from catboost import CatBoostRanker
from scipy.sparse import hstack, csr_matrix
from rank_bm25 import BM25Okapi
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

# ГЛОБАЛЬНЫЙ SEED 
SEED = 993
np.random.seed(SEED)
random.seed(SEED)


# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
def clean_text(df):
    """ Очистка текстовых полей """
    for col in ["product_description", "product_bullet_point", "product_brand", "product_color"]:
        df[col] = df[col].replace("none", np.nan)

    for col in [
        "query",
        "product_title",
        "product_description",
        "product_bullet_point",
        "product_brand",
        "product_color",
    ]:
        df[col] = df[col].fillna("")
    return df


def merge_text(df):
    """ Формируем текст для TF-IDF """
    return (
        "QUERY: " + df["query"] + " "
        "TITLE: " + df["product_title"] + " "
        "DESC: " + df["product_description"] + " "
        "BULLETS: " + df["product_bullet_point"] + " "
        "BRAND: " + df["product_brand"] + " "
        "COLOR: " + df["product_color"]
    )


def overlap_count(q, t):
    q_tokens = set(str(q).lower().split())
    t_tokens = set(str(t).lower().split())
    return len(q_tokens & t_tokens)


# ПОДГОТОВКА И ОБУЧЕНИЕ

def train_model():
    print("Чтение данных...")
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    sample_submission = pd.read_csv("data/submission.csv")

    print("Очистка текста...")
    train_df = clean_text(train_df)
    test_df = clean_text(test_df)

    # TF-IDF
    print("Подготовка merged_text...")
    train_df["merged_text"] = merge_text(train_df)
    test_df["merged_text"] = merge_text(test_df)

    print("TF-IDF...")
    tfidf = TfidfVectorizer(
        max_features=50000,
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.9,
    )
    X_text_train = tfidf.fit_transform(train_df["merged_text"])
    X_text_test = tfidf.transform(test_df["merged_text"])

    # BM25
    print("BM25...")

    title_docs = train_df["product_title"].apply(lambda x: x.lower().split()).tolist()
    desc_docs = train_df["product_description"].apply(lambda x: x.lower().split()).tolist()

    bm25_title = BM25Okapi(title_docs)
    bm25_desc = BM25Okapi(desc_docs)

    train_df["bm25_title"] = [
        bm25_title.get_scores(q.lower().split()).max() for q in train_df["query"]
    ]
    train_df["bm25_desc"] = [
        bm25_desc.get_scores(q.lower().split()).max() for q in train_df["query"]
    ]

    test_df["bm25_title"] = [
        bm25_title.get_scores(q.lower().split()).max() for q in test_df["query"]
    ]
    test_df["bm25_desc"] = [
        bm25_desc.get_scores(q.lower().split()).max() for q in test_df["query"]
    ]

    # Overlap + lengths
    print("Overlap + length features...")

    train_df["title_overlap"] = train_df.apply(
        lambda x: overlap_count(x["query"], x["product_title"]), axis=1
    )
    train_df["desc_overlap"] = train_df.apply(
        lambda x: overlap_count(x["query"], x["product_description"]), axis=1
    )

    test_df["title_overlap"] = test_df.apply(
        lambda x: overlap_count(x["query"], x["product_title"]), axis=1
    )
    test_df["desc_overlap"] = test_df.apply(
        lambda x: overlap_count(x["query"], x["product_description"]), axis=1
    )

    # lengths
    for col in ["query", "product_title", "product_description"]:
        train_df[col + "_len"] = train_df[col].apply(lambda x: len(str(x).split()))
        test_df[col + "_len"] = test_df[col].apply(lambda x: len(str(x).split()))

    # Numeric
    numeric_cols = [
        "title_overlap",
        "desc_overlap",
        "bm25_title",
        "bm25_desc",
        "query_len",
        "product_title_len",
        "product_description_len",
    ]

    scaler = StandardScaler()
    X_num_train = scaler.fit_transform(train_df[numeric_cols].values)
    X_num_test = scaler.transform(test_df[numeric_cols].values)

    # Categorical
    cat_cols = ["product_brand", "product_color"]

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_cat_train = encoder.fit_transform(train_df[cat_cols])
    X_cat_test = encoder.transform(test_df[cat_cols])

    # Final matrix
    print("Формирование итоговой матрицы...")

    X_train = hstack([X_text_train, X_num_train, X_cat_train]).tocsr()
    X_test = hstack([X_text_test, X_num_test, X_cat_test]).tocsr()

    y_train = train_df["relevance"].values
    query_ids = train_df["query_id"].values

    # group id (CatBoost format)
    unique_q, counts = np.unique(query_ids, return_counts=True)
    group_id = np.repeat(np.arange(len(unique_q)), counts)

    # Train CatBoostRanker
    print("Обучение CatBoostRanker...")

    model = CatBoostRanker(
        iterations=2000,
        depth=6,
        learning_rate=0.05,
        loss_function="YetiRank",
        verbose=200,
        random_seed=SEED,  # строго 993
    )

    model.fit(X_train, y_train, group_id=group_id)

    # Predict
    print("Предсказание на тесте...")
    test_pred = model.predict(X_test)
    sample_submission["prediction"] = test_pred

    return sample_submission


# СОЗДАНИЕ SUBMISSION

def create_submission(pred_df):
    os.makedirs("results", exist_ok=True)
    out_path = "results/submission.csv"
    pred_df.to_csv(out_path, index=False)
    print(f"Submission сохранён: {out_path}")
    return out_path


# MAIN

def main():
    print("=" * 60)
    print("Запуск решения соревнования")
    print("=" * 60)

    preds = train_model()
    create_submission(preds)

    print("=" * 60)
    print("Готово!")
    print("=" * 60)


if __name__ == "__main__":
    main()
