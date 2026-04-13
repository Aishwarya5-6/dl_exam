import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Input data (samples, timesteps, features)
x = np.array([
    [1, 2, 3],
    [2, 3, 4],
    [3, 4, 5]
], dtype=np.float32)

# Reshape to 3D (samples, timesteps, features)
x = x.reshape((3, 3, 1))

# Output
y = np.array([4, 5, 6], dtype=np.float32)

# Build model
model = Sequential()
model.add(SimpleRNN(10, activation='relu', input_shape=(3, 1)))
model.add(Dense(1))

# Compile
model.compile(optimizer='adam', loss='mse')

# Train
model.fit(x, y, epochs=20)

# Predict
pred = model.predict(x)
print("Predictions:", pred)