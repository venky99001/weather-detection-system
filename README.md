# LK-SatData Images  
Hourly Satellite Image Crops over Sri Lanka (2018–2025)

## Overview
LK-SatData Images is a curated collection of **hourly satellite image crops** covering Sri Lanka, derived from geostationary satellite imagery accessed via *wet.info.lk*.  

The dataset spans **August 2018 to December 2025** and is designed for:
- Rainfall and extreme weather analysis
- Temporal deep learning (RNN / LSTM / GRU)
- Anomaly detection in satellite time series
- Climate and monsoon pattern research

All images are preprocessed to ensure temporal consistency and suitability for machine learning.

---

## Spatial Coverage
- Region: **Sri Lanka**
- Cropping removes surrounding ocean and irrelevant regions
- Fixed spatial extent across all samples

---

## Temporal Resolution
- **1 image per hour**
- Hour-aligned timestamps (UTC)
- Missing hours may exist and are intentionally preserved
- Suitable for irregular time-series modelling

---

## Image Characteristics
- Format: JPEG
- Resolution: **128 × 128 pixels**
- Channels: RGB
- Derived from higher-resolution satellite products
- Cropped and resized for regional focus and efficiency

---

## Files in this Dataset

### `sample_images.zip`
Contains the full collection of hourly 128×128 satellite image crops over Sri Lanka.

Each filename corresponds to an **hour-aligned UNIX timestamp**, representing the atmospheric state for that hour.

Example:
