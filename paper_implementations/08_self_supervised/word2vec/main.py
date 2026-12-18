from preprocess import *
from model import Word2Vec
from train import train_model

def main():
    # Parameters
    file_path = 'text.txt'  # Replace with your text file
    min_count = 5
    window_size = 5
    embedding_dim = 100
    num_epochs = 5
    
    # Preprocess
    text = read_text(file_path)
    vocab, index_to_word = build_vocab(text, min_count)
    processed_text = preprocess_text(text, vocab)
    sampled_text = subsample_text(processed_text)
    training_pairs = generate_training_pairs(sampled_text, vocab, window_size)
    neg_probs = get_neg_sampling_probs(sampled_text, vocab, index_to_word)
    
    # Initialize model
    model = Word2Vec(len(index_to_word), embedding_dim)
    
    # Train
    trained_model = train_model(model, training_pairs, neg_probs, num_epochs)
    
    # Save embeddings
    embeddings = trained_model.input_embeddings.weight.data.cpu().numpy()
    np.save('embeddings.npy', embeddings)

if __name__ == "__main__":
    main()