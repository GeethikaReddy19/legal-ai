import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

data = pd.read_csv("dataset.csv")

X = data['problem']
y = data['solution']

vectorizer = CountVectorizer()

X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

pickle.dump((model, vectorizer), open("legal_model.pkl", "wb"))

print("Model trained successfully")