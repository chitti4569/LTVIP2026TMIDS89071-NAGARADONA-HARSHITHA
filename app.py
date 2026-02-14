from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img
from tensorflow.keras.applications.xception import Xception, preprocess_input
from glob import glob
import numpy as np
import matplotlib.pyplot as plt

train_datagen = ImageDataGenerator(rescale = 1./255,
                                   shear_range = 0.2,
                                   zoom_range = 0.2,
                                   horizontal_flip = True)

test_datagen = ImageDataGenerator(rescale = 1./255)

training_set = train_datagen.flow_from_directory(
    r'C:\LT Project\data\preprocessed dataset\training',
    target_size=(299, 299),
    batch_size=32,
    class_mode='categorical'
)

test_set = test_datagen.flow_from_directory(
    r'C:\LT Project\data\preprocessed dataset\testing',
    target_size=(299, 299),
    batch_size=32,
    class_mode='categorical'
)

xception = Xception(
    input_shape=(299, 299, 3),
    weights='imagenet',
    include_top=False
)

# Freeze pretrained layers
for layer in xception.layers:
    layer.trainable = False

x = Flatten()(xception.output)

# imports
from tensorflow.keras.applications.xception import Xception
from tensorflow.keras.layers import Flatten
import os

# define image size FIRST
imageSize = [299, 299]

# create model
xception = Xception(
    input_shape=imageSize + [3],
    weights='imagenet',
    include_top=False
)

# freeze layers
for layer in xception.layers:
    layer.trainable = False

# add custom layer
x = Flatten()(xception.output)

prediction = Dense(5, activation='softmax')(x)

# create a model object
model = Model(inputs=xception.input, outputs=prediction)

# view structure
model.summary()

# tell the model what cost and optimization method to use
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# fit the model
r = model.fit(
    training_set,
    validation_data=test_set,
    epochs=30
)

model.save('Updated-Xception-diabetic-retinopathy.h5')

