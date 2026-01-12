# -*- coding: utf-8 -*-
"""
Created on Tue Jul 11 11:10:33 2023

@author: ars
"""
import pathlib
import pickle
import random
import re
import unicodedata

import tensorflow as tfcls

import random
 
from tensorflow.keras.layers import TextVectorization
 
# Load normalized sentence pairs
with open("text_pairs.pickle", "rb") as fp:
    text_pairs = pickle.load(fp)
 
print("text_pairs",text_pairs[0])

# train-test-val split of randomized sentence pairs
#random.shuffle(text_pairs)

print("text_pairs",text_pairs[0])

n_val = int(0.15*len(text_pairs))
n_train = len(text_pairs) - 2*n_val
print("n_val",n_val)
print("n_train",n_train)
train_pairs = text_pairs[:n_train]
val_pairs = text_pairs[n_train:n_train+n_val]
test_pairs = text_pairs[n_train+n_val:]
 
# Parameter determined after analyzing the input data
vocab_size_en = 25000 #40000 #35000 #30000 #25000
vocab_size_fr = 26000 #41000 #36000 #31000 #26000
seq_length = 60
 
# Create vectorizer
eng_vectorizer = TextVectorization(
    max_tokens=vocab_size_en,
    standardize=None,
    split="whitespace",
    output_mode="int",
    output_sequence_length=seq_length,
)
fra_vectorizer = TextVectorization(
    max_tokens=vocab_size_fr,
    standardize=None,
    split="whitespace",
    output_mode="int",
    output_sequence_length=seq_length + 1
)
 
# train the vectorization layer using training dataset
train_eng_texts = [pair[0] for pair in train_pairs]
train_fra_texts = [pair[1] for pair in train_pairs]
print()
print("train_eng_texts=",train_eng_texts[0])
print()
print("train_fra_texts=",train_fra_texts[0])
print()

eng_vectorizer.adapt(train_eng_texts)
fra_vectorizer.adapt(train_fra_texts)
 

vocab = eng_vectorizer.get_vocabulary()

# Check if <extra_id_1> is in the vocabulary
if "<extra_id_1>" in vocab:
    print(f"<extra_id_1> is in the Eng vocabulary at index {vocab.index('<extra_id_1>')}")
else:
    print("<extra_id_1> is not in the vocabulary.")
    
vocab1 = fra_vectorizer.get_vocabulary()

# Check if <extra_id_1> is in the vocabulary
if "<extra_id_1>" in vocab1:
    print(f"<extra_id_1> is in the Fra vocabulary at index {vocab.index('<extra_id_1>')}")
else:
    print("<extra_id_1> is not in the vocabulary.")   

    
    
for word in ["menderes", "<extra_id_0>", "<extra_id_1>", "<extra_id_2>"]:
    if word not in vocab:
        print(f"{word} is not in the vocabulary.")
    else:
        print(f"{word} is in the vocabulary at index {vocab.index(word)}.")
        
        
        
        
        
        
#%%
# save for subsequent steps
with open("vectorize.pickle", "wb") as fp:
    data = {
        "train": train_pairs,
        "val":   val_pairs,
        "test":  test_pairs,
        "engvec_config":  eng_vectorizer.get_config(),
        "engvec_weights": eng_vectorizer.get_weights(),
        "fravec_config":  fra_vectorizer.get_config(),
        "fravec_weights": fra_vectorizer.get_weights(),
    }
    pickle.dump(data, fp)
    
    #%%
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
 
# load text data and vectorizer weights
with open("vectorize.pickle", "rb") as fp:
    data = pickle.load(fp)
 
train_pairs = data["train"]
val_pairs = data["val"]
test_pairs = data["test"]   # not used

print("train_pairs[0]=",train_pairs[0])
 
eng_vectorizer = TextVectorization.from_config(data["engvec_config"])
eng_vectorizer.set_weights(data["engvec_weights"])
fra_vectorizer = TextVectorization.from_config(data["fravec_config"])
fra_vectorizer.set_weights(data["fravec_weights"])

 
# set up Dataset object
def format_dataset(eng, fra):
    """Take an English and a French sentence pair, convert into input and target.
    The input is a dict with keys `encoder_inputs` and `decoder_inputs`, each
    is a vector, corresponding to English and French sentences respectively.
    The target is also vector of the French sentence, advanced by 1 token. All
    vector are in the same length.
 
    The output will be used for training the transformer model. In the model we
    will create, the input tensors are named `encoder_inputs` and `decoder_inputs`
    which should be matched to the keys in the dictionary for the source part
    """
    eng = eng_vectorizer(eng)
    fra = fra_vectorizer(fra)
    source = {"encoder_inputs": eng,
              "decoder_inputs": fra[:, :-1]}
    
    
    target = fra[:, 1:] #take the whole list but leave the first item out
    print("----------------------------")
    print(eng[0])
    print(fra[0])
    print(target[0])
    
    return (source, target)
 
def make_dataset(pairs, batch_size=64):
    """Create TensorFlow Dataset for the sentence pairs"""
    # aggregate sentences using zip(*pairs)
    eng_texts, fra_texts = zip(*pairs)
    # convert them into list, and then create tensors
    dataset = tf.data.Dataset.from_tensor_slices((list(eng_texts), list(fra_texts)))
    return dataset.shuffle(2048) \
                  .batch(batch_size).map(format_dataset) \
                  .prefetch(16).cache()
 
train_ds = make_dataset(train_pairs)
val_ds = make_dataset(val_pairs)

print("train_ds=",train_ds)
 
print("INPUTS TARGETS-----------------------------------")
# test the dataset
for inputs, targets in train_ds.take(1):
    print(f'inputs["encoder_inputs"].shape: {inputs["encoder_inputs"].shape}')
    print(f'inputs["encoder_inputs"][0]: {inputs["encoder_inputs"][0]}')
    print(f'inputs["decoder_inputs"].shape: {inputs["decoder_inputs"].shape}')
    print(f'inputs["decoder_inputs"][0]: {inputs["decoder_inputs"][0]}')
    print(f"targets.shape: {targets.shape}")
    print(f"targets[0]: {targets[0]}")
    print(f'inputs["encoder_inputs"][1]: {inputs["encoder_inputs"][1]}')
    print(f'inputs["decoder_inputs"][1]: {inputs["decoder_inputs"][1]}')
    print(f"targets[1]: {targets[1]}")
    print(f'inputs["encoder_inputs"][2]: {inputs["encoder_inputs"][2]}')
    print(f'inputs["decoder_inputs"][2]: {inputs["decoder_inputs"][2]}')
    print(f"targets[2]: {targets[2]}")