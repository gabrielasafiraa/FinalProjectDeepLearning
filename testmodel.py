import numpy as np
from tensorflow.keras.models import load_model

# load model
model = load_model("hand_lstm.keras")

# buat input dummy
x_dummy = np.random.rand(1, 12288)  # reshape jadi 1D sesuai model

# prediksi
pred = model.predict(x_dummy)
print("Prediksi:", pred)
