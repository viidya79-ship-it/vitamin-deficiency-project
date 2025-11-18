# vitamin_classifier.py
# Complete code for 6-class vitamin deficiency detection

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import numpy as np
from tensorflow.keras.preprocessing import image

# -----------------------------
# STEP 3: Prepare the images
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    'dataset/',              # your dataset folder
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    'dataset/',
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# -----------------------------
# STEP 4: Build the CNN Model
# -----------------------------
num_classes = 6  # vitamin_A, B, B12, C, D, normal

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------------
# STEP 5: Train the model
# -----------------------------
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=20,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)

# -----------------------------
# STEP 6: Test on a new image
# -----------------------------
# Example usage: replace 'test_image.jpg' with your own image path
classes = ['vitamin_A', 'vitamin_B', 'vitamin_B12', 'vitamin_C', 'vitamin_D', 'normal']

# Load a test image
test_img_path = 'test_image.jpg'  # put your test image here
try:
    img = image.load_img(test_img_path, target_size=(224,224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = classes[np.argmax(prediction)]
    print("Predicted class:", predicted_class)
except:
    print(f"Put a test image at {test_img_path} to run predictions")
