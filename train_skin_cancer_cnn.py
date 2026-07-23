import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
# Paths
train_path = "data/train"
val_path = "data/validation"
# Image preprocessing
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)
# Data generators
train_gen = train_datagen.flow_from_directory(
    train_path, target_size=(128, 128), batch_size=32, class_mode='binary'
)
val_gen = val_datagen.flow_from_directory(
    val_path, target_size=(128, 128), batch_size=32, class_mode='binary', shuffle=False
)

# Class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))

# CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(train_gen, epochs=15, validation_data=val_gen, class_weight=class_weights)


# Save model
model.save('skin_cancer_model.keras')

# Evaluate
val_gen.reset()
pred_probs = model.predict(val_gen)
pred_classes = (pred_probs > 0.5).astype("int32").reshape(-1)
true_classes = val_gen.classes

# Results
print("\nConfusion Matrix:")
print(confusion_matrix(true_classes, pred_classes))
 
print("\nClassification Report:")
print(classification_report( true_classes, pred_classes, target_names=['non-melanoma', 'melanoma']))

