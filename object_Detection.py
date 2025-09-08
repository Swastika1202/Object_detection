import torch
import cv2
import matplotlib.pyplot as plt
from collections import Counter

# Load YOLOv5 model (pre-trained on COCO dataset)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Load image
image_path = 'dog.jpg'  # Replace with your image path
img = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Run inference
results = model(img_rgb)

# Parse results
detections = results.pandas().xyxy[0]  # Bounding boxes with labels
labels = detections['name'].tolist()

# Count objects
object_counts = Counter(labels)

# Display results
print("Detected objects and counts:")
for obj, count in object_counts.items():
    print(f"{obj}: {count}")

# Optional: Show image with bounding boxes
results.render()  # Draw boxes on image
plt.imshow(results.ims[0])
plt.axis('off')
plt.title("Detected Objects")
plt.show()
