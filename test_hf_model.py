from transformers import MobileNetV2ImageProcessor, MobileNetV2ForImageClassification
from PIL import Image
import torch

model_path = r"C:\Users\shiva\OneDrive\crop_health_project\models\tflite_model"
image_path = r"C:\Users\shiva\OneDrive\crop_health_project\disease_leaf.jpg"

processor = MobileNetV2ImageProcessor.from_pretrained(model_path)
model = MobileNetV2ForImageClassification.from_pretrained(model_path)

image = Image.open(image_path).convert("RGB")
inputs = processor(images=image, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    predicted_class_idx = outputs.logits.argmax(-1).item()

label = model.config.id2label[predicted_class_idx]
print("Predicted class:", label)

if "healthy" in label.lower():
    print("Final Status: Healthy")
else:
    print("Final Status: Diseased")