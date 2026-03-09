from PIL import Image
from model.image_classifier import ImageClassifier

image_path = input("Enter your image path here:")
image = Image.open(image_path)
try:
    image = Image.open(image_path)
except IOError:
    print(f"Error: Cannot open image file.")
    
model = ImageClassifier()
predicitions = model.predict(image)
print(predicitions)
