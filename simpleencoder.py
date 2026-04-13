import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# -----------------------------
# 1. Load dataset
# -----------------------------
(x_train, _), (x_test, _) = mnist.load_data()

# -----------------------------
# 2. Normalize data (0 to 1)
# -----------------------------
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# -----------------------------
# 3. Reshape (28x28 → 784)
# -----------------------------
x_train = x_train.reshape((x_train.shape[0], 784))
x_test = x_test.reshape((x_test.shape[0], 784))

print(x_train.shape, x_test.shape)

# -----------------------------
# 4. Build Autoencoder
# -----------------------------
input_img = Input(shape=(784,))

# Encoder
encoded = Dense(32, activation='relu')(input_img)

# Decoder
decoded = Dense(784, activation='sigmoid')(encoded)

# Models
autoencoder = Model(input_img, decoded)
encoder = Model(input_img, encoded)

# -----------------------------
# 5. Compile model
# -----------------------------
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# -----------------------------
# 6. Train model
# -----------------------------
history = autoencoder.fit(
    x_train, x_train,
    epochs=10,
    validation_data=(x_test, x_test)
)

# -----------------------------
# 7. Plot loss
# -----------------------------
plt.figure()
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.legend()
plt.show()

# -----------------------------
# 8. Encode & Decode
# -----------------------------
encoded_imgs = encoder.predict(x_test)
decoded_imgs = autoencoder.predict(x_test)

# -----------------------------
# 9. Display images
# -----------------------------
n = 5

# Original Images
print("Original Images")
for i in range(n):
    plt.subplot(1, n, i+1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.axis('off')
plt.show()

# Encoded Images
print("Encoded Images")
for i in range(n):
    plt.subplot(1, n, i+1)
    plt.imshow(encoded_imgs[i].reshape(8, 4))  # 32 → (8x4)
    plt.axis('off')
plt.show()

# Decoded Images
print("Decoded Images")
for i in range(n):
    plt.subplot(1, n, i+1)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.axis('off')
plt.show()