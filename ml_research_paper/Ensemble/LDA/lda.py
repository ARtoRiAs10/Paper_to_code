import numpy as np
from utils import dirichlet_sample, softmax

class LDA:
    def __init__(self, num_topics, num_words, alpha=0.1, beta=0.1):
        self.num_topics = num_topics
        self.num_words = num_words
        self.alpha = alpha
        self.beta = beta
        self.topic_word = dirichlet_sample([self.beta] * self.num_words, self.num_topics)
        self.doc_topic = None

    def fit(self, documents, max_iter=100):
        num_docs = len(documents)
        self.doc_topic = dirichlet_sample([self.alpha] * self.num_topics, num_docs)
        
        for iteration in range(max_iter):
            print(f"Iteration {iteration + 1}/{max_iter}")
            for doc_id, doc in enumerate(documents):
                for word_id, word in enumerate(doc):
                    # Compute topic probabilities for the word
                    topic_probs = self.topic_word[:, word_id] * self.doc_topic[doc_id, :]
                    topic_probs = softmax(topic_probs)
                    
                    # Sample a topic
                    topic = np.argmax(np.random.multinomial(1, topic_probs))
                    
                    # Update counts
                    self.topic_word[topic, word_id] += 1
                    self.doc_topic[doc_id, topic] += 1

    def get_topics(self, top_n=10):
        topics = []
        for topic_idx in range(self.num_topics):
            top_words = np.argsort(self.topic_word[topic_idx, :])[-top_n:]
            topics.append(top_words)
        return topics