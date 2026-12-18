from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Convert documents to a term-document matrix
vectorizer = CountVectorizer()
X = vectorizer.fit_transform([" ".join(doc) for doc in processed_docs])

# Train LDA model
lda = LatentDirichletAllocation(n_components=2, random_state=42)
lda.fit(X)

# Show topics
for idx, topic in enumerate(lda.components_):
    print(f"Topic {idx + 1}: {[vectorizer.get_feature_names_out()[i] for i in topic.argsort()[-5:]]}")