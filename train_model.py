
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

texts = [
    "water not coming in my area",
    "drinking water problem",
    "current cut daily",
    "electricity bill issue",
    "street light not working",
    "road damaged near house",
    "police not responding",
    "theft complaint police",
    "office delay problem"
]

labels = [
    "Water Dept",
    "Water Dept",
    "Electricity Dept",
    "Electricity Dept",
    "Electricity Dept",
    "Road Dept",
    "Police Dept",
    "Police Dept",
    "General Admin"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("Model trained")
