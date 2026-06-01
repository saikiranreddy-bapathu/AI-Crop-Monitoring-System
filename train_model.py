import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5

(ds, info) = tfds.load(
    "plant_village",
    split="train",
    as_supervised=True,
    with_info=True
)

label_names = info.features["label"].names

def to_binary_label(label):
    name = tf.gather(label_names, label)
    return tf.cond(
        tf.strings.regex_full_match(name, ".*healthy.*"),
        lambda: tf.constant(0, dtype=tf.int32),
        lambda: tf.constant(1, dtype=tf.int32)
    )

def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    label = to_binary_label(label)
    return image, label

ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
ds = ds.shuffle(2000)

dataset_size = info.splits["train"].num_examples
train_size = int(0.8 * dataset_size)
val_size = int(0.1 * dataset_size)

train_ds = ds.take(train_size).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_test_ds = ds.skip(train_size)
val_ds = val_test_ds.take(val_size).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = val_test_ds.skip(val_size).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

loss, acc = model.evaluate(test_ds)
print(f"Test Accuracy: {acc:.4f}")

model.save("saved_model/crop_health_model.keras")
print("Model saved to saved_model/crop_health_model.keras")