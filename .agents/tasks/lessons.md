# Lessons

- Verify legacy pickle loading in a fresh project environment. The original LSWMD pickle references `pandas.indexes`, which pandas 2.x remaps and pandas 3.x cannot load.

- Treat a class-imbalance experiment as a sampling problem when requested. Use training class counts to identify majority and rare classes, and apply both undersampling and augmentation before comparing with the baseline.
