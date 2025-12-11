import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression

st.title("🔬 Activation Function Comparison: ReLU vs LeakyReLU vs ELU")

st.write("""
This app compares the performance of **ReLU**, **LeakyReLU**, and **ELU**  
activation functions on the same neural network and dataset.
""")

# Generate synthetic regression dataset
X, y = make_regression(n_samples=500, n_features=10, noise=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

activation_choice = st.selectbox(
    "Select activation function:",
    ["relu", "leaky_relu", "elu"]
)

# Build model based on selection
def create_model(act):
    model = Sequential()
    if act == "leaky_relu":
        model.add(Dense(64, input_dim=10))
        model.add(tf.keras.layers.LeakyReLU(alpha=0.1))
        model.add(Dense(32))
        model.add(tf.keras.layers.LeakyReLU(alpha=0.1))
    elif act == "elu":
        model.add(Dense(64, activation="elu", input_dim=10))
        model.add(Dense(32, activation="elu"))
    else:  # relu
        model.add(Dense(64, activation="relu", input_dim=10))
        model.add(Dense(32, activation="relu"))

    model.add(Dense(1))  # output layer
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

model = create_model(activation_choice)

st.write(f"### Training model with **{activation_choice.upper()}** activation...")
history = model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

loss = model.evaluate(X_test, y_test, verbose=0)

st.write(f"### 📊 Test Mean Absolute Error (MAE): `{loss[1]:.3f}`")
st.write(f"### 📉 Test Loss (MSE): `{loss[0]:.3f}`")

# Plot training curves
fig, ax = plt.subplots()
ax.plot(history.history["loss"])
ax.set_title(f"Training Loss Curve ({activation_choice.upper()})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
st.pyplot(fig)

# Compare activation curves
st.write("### 🔍 Activation Function Curves")

x = np.linspace(-5, 5, 500)
relu = np.maximum(0, x)
leaky_relu = np.where(x > 0, x, 0.1 * x)
elu = np.where(x > 0, x, (np.exp(x) - 1))

fig2, ax2 = plt.subplots()
ax2.plot(x, relu, label="ReLU")
ax2.plot(x, leaky_relu, label="LeakyReLU")
ax2.plot(x, elu, label="ELU")
ax2.legend()
ax2.set_title("Activation Function Shapes")
ax2.set_xlabel("Input")
ax2.set_ylabel("Output")
st.pyplot(fig2)
