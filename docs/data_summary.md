# Data Summary

**By:** Ayham (Data Lead) | **Branch:** `Data-preprocessing`

## What I did
Our project is to classify lung sounds into three classes: Asthma, COPD and Normal. I worked on finding the datasets, checking them, and merging them into one table.

## Datasets

**1. KAUH dataset** (Mendeley Data, Fraiwan et al., 2021)
- 112 patients and 336 recordings. Each patient has 3 recordings (one for each filter: Bell, Diaphragm, Extended).
- The diagnosis is in the Excel annotation file. Some labels were written in different ways (like `Asthma` and `asthma`), so I cleaned them.
- It was recorded with a Littmann 3200 stethoscope (from the dataset description).

**2. ICBHI 2017 dataset** (I used the Kaggle copy by vbookshelf)
- 126 patients and 920 recordings, recorded with 4 different devices.
- The diagnosis is in `patient_diagnosis.csv`.

## How I merged them
1. I kept only 3 classes (Asthma, COPD, Normal). I removed the other diseases and the mixed cases like "Heart Failure + COPD".
2. "Healthy" in ICBHI and "N" in KAUH both became `Normal`.
3. Patient numbers overlap between the two datasets (for example, patient 105 exists in both and they are different people). So I made a new ID called `patient_uid` (like `KAUH_105` and `ICBHI_105`).
4. I checked the KAUH patient numbers by comparing the age in the Excel file with the age in the filename. There were 0 mismatches.

The final table is saved as `combined_index.csv` (6 columns: filename, path, patient_uid, source, device, label).

## Problems I noticed
- Almost all Asthma patients are from KAUH, and most COPD patients are from ICBHI. The model might learn the dataset or the device instead of the disease, so we need to test this.
- All Normal recordings in ICBHI were recorded with one device (Meditron).
- KAUH has very few COPD patients, so the results may change a lot between folds.
- A KAUH patient has 3 recordings, but an ICBHI patient can have many more.
- I wrote the KAUH device name by hand from the dataset description, and I assumed it is the same as ICBHI's `Litt3200`.
- The `path` column only works on Kaggle.
