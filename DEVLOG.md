# Development log

I worked on this on my own computer and put it on GitHub at the end, so the commit dates
do not show the real timeline. This log does.

| Date (2026) | What happened |
|---|---|
| 19 Dec | Set up the project and downloaded the first 2 patients |
| 21 Dec | Viewed the scans. Wrote the patient split and the slice maker |
| 22 Dec | Moved from PyTorch to TensorFlow/Keras. Wrote the U-Net, training and test code |
| 23 Dec | Finished the dataset (45 patients, 152 scans). Wrote the false-alarm filter, measuring and comparing |
| 24 Dec | First dashboard. First Kaggle training **collapsed** to "never tumour"; found out why and fixed it |
| 25 Dec | Second training worked (Dice 0.342). Tuned the filter and volume correction. Restyled the dashboard |
| 26 Dec | Improved model (Dice 0.401). Better filter (9 features), 10 mm measurable rule, scan upload |
| 28 Dec | Doctor review, confidence per tumour, PDF report, README |

**28 Dec 2026: online version**
- The online app shows 2 of the 7 test patients (CC BY 4.0, with the full dataset citation).
- The U-Net output for the sample scans is saved, because the U-Net takes minutes on a small server.
  Uploaded scans still run every step live.
