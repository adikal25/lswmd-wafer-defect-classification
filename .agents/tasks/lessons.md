# Lessons

- Verify legacy pickle loading in a fresh project environment. The original LSWMD pickle references `pandas.indexes`, which pandas 2.x remaps and pandas 3.x cannot load.

- Treat a class-imbalance experiment as a sampling problem when requested. Use training class counts to identify majority and rare classes, and apply both undersampling and augmentation before comparing with the baseline.

- Look at a UI in a browser before calling it done. API checks and a JS syntax check missed an all-zero Grad-CAM overlay, a broken upload box, and a gallery that pushed the review queue off screen.
- Classic Grad-CAM (channel-averaged gradients) collapses to zero on heads with location-specific weights, such as the CNN's 4x4 pool + linear. Use the element-wise variant (HiResCAM), which equals Grad-CAM for global-average-pool heads.
