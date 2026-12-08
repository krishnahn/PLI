FRONT/BACK TRAINING

This folder is reserved for the FRONT/BACK model training pipeline.

Recommended dataset:

dataset/
  raw/
    front/
    back/

After collection, split by physical lid, not by adjacent frames.

Recommended initial target:
- 500-1000 unique FRONT images
- 500-1000 unique BACK images

The model must learn only FRONT vs BACK.

Ovality is NOT trained here. Ovality is handled by classical CV.
