import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -----------------------------------
# SETTINGS
# -----------------------------------
IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 5

# -----------------------------------
# DATA PREPROCESSING
# -----------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Training Data
train_generator = train_datagen.flow_from_directory(
    "dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

# Validation Data
validation_generator = train_datagen.flow_from_directory(
    "dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# -----------------------------------
# CNN MODEL
# -----------------------------------
model = Sequential()

# First CNN Layer
model.add(
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
)

model.add(
    MaxPooling2D(pool_size=(2,2))
)

# Second CNN Layer
model.add(
    Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(
    MaxPooling2D(pool_size=(2,2))
)

# Flatten
model.add(Flatten())

# Dense Layer
model.add(
    Dense(
        128,
        activation='relu'
    )
)

# Output Layer
model.add(
    Dense(
        4,
        activation='softmax'
    )
)

# -----------------------------------
# COMPILE MODEL
# -----------------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------------
# MODEL SUMMARY
# -----------------------------------
model.summary()

# -----------------------------------
# TRAIN MODEL
# -----------------------------------
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS
)

# -----------------------------------
# SAVE MODEL
# -----------------------------------
model.save(
    "weather_model.h5"
)

print("Model Training Completed")
print("Model Saved as weather_model.h5")