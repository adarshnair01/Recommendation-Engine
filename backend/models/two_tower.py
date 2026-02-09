import tensorflow as tf
from tensorflow.keras import layers, Model

def build_tower(input_name, vocab, embedding_dim, dense_units, dropout_rate, prefix, genre_input=None):
    ids = layers.Input(shape=(1,), name=f"{prefix}_id_input", dtype=tf.string)
    
    # Lookup and Embedding
    x = layers.StringLookup(vocabulary=vocab, mask_token=None, name=f"{prefix}_lookup")(ids)
    x = layers.Embedding(len(vocab) + 1, embedding_dim, name=f"{prefix}_embedding")(x)
    x = layers.Flatten(name=f"{prefix}_flatten")(x)
    
    # Optional genre concatenation for item tower
    if genre_input is not None:
        x = layers.Concatenate(name=f"{prefix}_concat")([x, genre_input])
    
    # Dense Layers
    for i, units in enumerate(dense_units):
        x = layers.Dense(units, activation='relu', name=f"{prefix}_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"{prefix}_dropout_{i}")(x)
    
    x = layers.Dense(embedding_dim, name=f"{prefix}_output")(x)
    output = layers.Lambda(lambda val: tf.math.l2_normalize(val, axis=1), name=f"{prefix}_norm")(x)
    
    return ids, output

def build_two_tower_functional(user_vocab, movie_vocab, genre_dim, embedding_dim=64, dense_units=[128, 64], dropout_rate=0.2):
    # User Tower
    user_id_input, user_emb = build_tower("user_id", user_vocab, embedding_dim, dense_units, dropout_rate, prefix="user")
    
    # Item Tower
    movie_genre_input = layers.Input(shape=(genre_dim,), name="genres_input", dtype=tf.float32)
    movie_id_input, item_emb = build_tower("movie_id", movie_vocab, embedding_dim, dense_units, dropout_rate, prefix="item", genre_input=movie_genre_input)
    
    # Similarity (Dot Product)
    dot_product = layers.Dot(axes=1, name="similarity_dot")([user_emb, item_emb])
    
    # Main model
    model = Model(inputs=[user_id_input, movie_id_input, movie_genre_input], outputs=dot_product, name="two_tower_recsys")
    
    # Separate sub-models for inference convenience
    user_model = Model(inputs=user_id_input, outputs=user_emb, name="user_tower")
    item_model = Model(inputs=[movie_id_input, movie_genre_input], outputs=item_emb, name="item_tower")
    
    return model, user_model, item_model
