import rasterio
import matplotlib.pyplot as plt
import cv2
import numpy as np

# Open GeoTIFF image
dataset = rasterio.open("data/raw/o41078a5.tif")

# Read image
image = dataset.read(1)

# Normalize image
normalized = cv2.normalize(
    image,
    None,
    0,
    255,
    cv2.NORM_MINMAX
)

normalized = normalized.astype(np.uint8)

# Blur image
blurred = cv2.GaussianBlur(normalized, (5,5), 0)

# Thresholding
_, threshold = cv2.threshold(
    blurred,
    100,
    255,
    cv2.THRESH_BINARY
)

# Find contours
contours, _ = cv2.findContours(
    threshold,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Convert to color
output = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

# Draw contours
cv2.drawContours(
    output,
    contours,
    -1,
    (0,255,0),
    2
)

# Show results
plt.figure(figsize=(18,5))

# Original
plt.subplot(1,4,1)
plt.imshow(normalized, cmap='gray')
plt.title("Original")

# Threshold
plt.subplot(1,4,2)
plt.imshow(threshold, cmap='gray')
plt.title("Threshold")

# Contours
plt.subplot(1,4,3)
plt.imshow(output)
plt.title("Contours")

# Heatmap
plt.subplot(1,4,4)
plt.imshow(normalized, cmap='jet')
plt.title("Heatmap")

plt.colorbar()

plt.show()