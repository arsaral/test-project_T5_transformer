# -*- coding: utf-8 -*-
"""
Created on Fri Sep  6 19:54:37 2024

@author: ars
"""


import matplotlib.pyplot as plt
import tensorflow as tf

# the dataset objects from Lesson 03
from lesson_03 import train_ds, val_ds
# the dataset objects from Lesson 05
from lesson_05 import PositionalEmbedding
# the building block functions from Lesson 08
from lesson_08 import transformer
# the learning rate schedule, loss, and accuracy functions from Lesson 09
from lesson_09 import CustomSchedule, masked_loss, masked_accuracy

seq_len = 60
num_layers = 1
num_heads = 1
key_dim = 128
ff_dim = 256 #512
dropout = 0.3
vocab_size_en = 25000 #40000 #35000 #30000 #25000
vocab_size_fr = 26000 #41000 #36000 #31000 #26000

# Load the previously saved model with custom objects
model = tf.keras.models.load_model(
    "eng-fra-transformer.h5",
    custom_objects={
        "CustomSchedule": CustomSchedule,
        "masked_loss": masked_loss,
        "masked_accuracy": masked_accuracy,
        "PositionalEmbedding": PositionalEmbedding  # Ensure custom layer is included
    }
)

# Define the learning rate schedule and optimizer
lr = CustomSchedule(key_dim)
optimizer = tf.keras.optimizers.Adam(lr, beta_1=0.9, beta_2=0.98, epsilon=1e-9)

# Ensure the model is compiled correctly
model.compile(
    loss=masked_loss,  # Your custom loss function
    optimizer=optimizer,
    metrics=[masked_accuracy]  # Your custom metric
)

# Inspect a batch from the training dataset to ensure data is properly loaded
for batch in train_ds.take(1):
    print(batch)

# Continue training the model with verbose output to see training progress
new_epochs = 5
initial_epoch = 2
history = model.fit(train_ds, epochs=new_epochs, validation_data=val_ds, initial_epoch=initial_epoch, verbose=1)

# Save the retrained model
model.save("eng-fra-transformer-re.h5")
#%%
# Print the history keys to debug
print("Available keys in history.history:", history.history.keys())

# Adjust the x-axis length based on the available history data
epoch_range = list(range(initial_epoch + 1, new_epochs + 1))
epoch_range = list(range(initial_epoch + 1, new_epochs + 1))

# Plotting the results
fig, axs = plt.subplots(2, figsize=(6, 8), sharex=True)
fig.suptitle('Updated Training History')

# Check if 'loss' and 'val_loss' exist in the history
if 'loss' in history.history and 'val_loss' in history.history:
    axs[0].plot(epoch_range, history.history["loss"], alpha=0.5, label="loss")
    axs[0].plot(epoch_range, history.history["val_loss"], alpha=0.5, label="val_loss")
    axs[0].set_ylabel("Loss")
    axs[0].legend(loc="upper right")
else:
    print("Loss keys not found in history.")

# Check if 'masked_accuracy' and 'val_masked_accuracy' exist in the history
if 'masked_accuracy' in history.history and 'val_masked_accuracy' in history.history:
    axs[1].plot(epoch_range, history.history["masked_accuracy"], alpha=0.5, label="masked_accuracy")
    axs[1].plot(epoch_range, history.history["val_masked_accuracy"], alpha=0.5, label="val_masked_accuracy")
    axs[1].set_ylabel("Accuracy")
    axs[1].legend(loc="upper right")
else:
    print("Accuracy keys not found in history.")

plt.xlabel("Epoch")
plt.show()