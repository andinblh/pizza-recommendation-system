import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_recommender(df):
    df = df[['pizza_name', 'pizza_ingredients']].drop_duplicates().reset_index(drop=True)

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['pizza_ingredients'])

    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return df, cosine_sim


def recommend_pizza(pizza_name, df, cosine_sim, top_n=5):
    if pizza_name not in df['pizza_name'].values:
        return []

    idx = df[df['pizza_name'] == pizza_name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    recommendations = [df.iloc[i[0]]['pizza_name'] for i in sim_scores]
    return recommendations
