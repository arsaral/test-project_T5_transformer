# -*- coding: utf-8 -*-
"""
Created on Tue Jul 11 10:50:38 2023

@author: ars
"""

import pathlib
import pickle
import random
import re
import unicodedata

import tensorflow as tf
import sys

#text_file = pathlib.Path(text_file).parent / "fra.txt"
text_file="prepDataOUTPUT3.txt" 
#text_file="prepDataOUTPUTtrain.txt"   
#text_file="prepDataOUTPUTmilliyetDOT3.txt"   
#text_file="prepDataOUTPUTmilliyetDOT4parsed.txt"   
#text_file="prepDataOUTPUTmilliyet5Lparsed.txt"

# Initialize a counter for skipped lines
skipped_lines_count = 0

def normalize(line):
    global skipped_lines_count  # Use the global counter for skipped lines
    line = unicodedata.normalize("NFKC", line.strip().lower()) 
    parts = line.split("\t")
    line = re.sub(r"^([^ \w])(?!\s)", r"\1 ", line)
    line = re.sub(r"(\s[^ \w])(?!\s)", r"\1 ", line)
    line = re.sub(r"(?!\s)([^ \w])$", r" \1", line)
    line = re.sub(r"(?!\s)([^ \w]\s)", r" \1", line)
    if len(parts) == 2:
        eng, fra = parts
        fra.strip()
        #print(fra)
        #sys.exit()
        eng.strip()
        fra = "[start] " + fra + " [end]"
        # You can add additional normalization or processing here if needed
        return eng, fra  # Ensure to strip whitespace from each part
    else:
        # Increment the skipped lines counter
        skipped_lines_count += 1
        print(f"Skipping line due to incorrect format: {line.strip()}")
        return None

# Open the file and filter out None values while reading lines
with open(text_file, encoding='utf-8') as fp:
    text_pairs = [normalize(line) for line in fp if normalize(line) is not None]
"""
 enforce specific spacing rules around punctuation and other non-word characters, 
ensuring that punctuation marks have appropriate spacing around them, 
especially at the beginning and end of lines. 
"""
 
# Print the total number of skipped lines
print(f"Total skipped lines: {skipped_lines_count}")

# print some samples
for _ in range(5):
    print(random.choice(text_pairs))

#%%
with open("text_pairs.pickle", "wb") as fp:
    pickle.dump(text_pairs, fp)
    
with open("text_pairs.pickle", "rb") as fp:
    text_pairs = pickle.load(fp)

print(text_pairs)
# count tokens
eng_tokens, fra_tokens = set(), set()
eng_maxlen, fra_maxlen = 0, 0
for eng, fra in text_pairs:
    eng_tok, fra_tok = eng.split(), fra.split()
    eng_maxlen = max(eng_maxlen, len(eng_tok))
    fra_maxlen = max(fra_maxlen, len(fra_tok))
    eng_tokens.update(eng_tok)
    fra_tokens.update(fra_tok)
print(f"Total English tokens: {len(eng_tokens)}")
print(f"Total French tokens: {len(fra_tokens)}")
print(f"Max English length: {eng_maxlen}")
print(f"Max French length: {fra_maxlen}")
print(f"{len(text_pairs)} total pairs")

#%%
import matplotlib.pyplot as plt
 
with open("text_pairs.pickle", "rb") as fp:
    text_pairs = pickle.load(fp)
 
# histogram of sentence length in tokens
en_lengths = [len(eng.split()) for eng, fra in text_pairs]
fr_lengths = [len(fra.split()) for eng, fra in text_pairs]
 
plt.hist(en_lengths, label="en", color="red", alpha=0.33)
plt.hist(fr_lengths, label="fr", color="blue", alpha=0.33)
plt.yscale("log")     # sentence length fits Benford"s law
plt.ylim(plt.ylim())  # make y-axis consistent for both plots
plt.plot([max(en_lengths), max(en_lengths)], plt.ylim(), color="red")
plt.plot([max(fr_lengths), max(fr_lengths)], plt.ylim(), color="blue")
plt.legend()
plt.title("Examples count vs Token length")
plt.show()

#%%