# OncoTrack Lite

Finds brain metastases on MRI, measures them, and shows whether they grew or shrank between scans.
A doctor can review every tumour, and download a PDF report.

> **Research prototype.** It supports doctors. It does not diagnose or recommend treatment.

Built 19 to 28 December 2026 on my own computer and uploaded at the end. See the [development log](DEVLOG.md).

## How it works

```mermaid
flowchart LR
    A[MRI scan] --> B[2D U-Net<br>draws tumours]
    B --> C[Random Forest<br>removes false alarms]
    C --> D[Measure<br>count, width, cm³]
    D --> E[Compare scans<br>grew / shrank / unclear]
    E --> F[Dashboard<br>doctor review + PDF]
```

- **Dashboard:** 3D brain built from the MRI, slice viewer, volume over time, before/after view.
- **Doctor review:** untick a wrong spot and the count, volume, 3D view and result update.
- **Confidence:** each tumour is High, Medium or Low, checked against the expert on test patients.
- **New scans:** upload one or two T1-contrast MRI files (NIfTI, skull already removed). CT is refused.
  No scan? Pick a sample.

## Data

[UCSD-BMETS-Longitudinal](https://doi.org/10.7937/5ejb-9g94) from The Cancer Imaging Archive (CC BY 4.0).
I used 45 patients and 152 scans, split **by patient**: 31 train, 7 validation, 7 test.
All settings were chosen on validation patients. The names and faces were already removed by the dataset authors.
Only 2 of the test patients are in this repo ([`online/`](online/README.md)), so the app also works online.

## Results on 7 unseen test patients (20 scans, 314 tumours)

| | First model (v1) | Improved (v2) |
|---|---|---|
| Dice, U-Net only | 0.342 | **0.401** |
| Dice, after false-alarm filter | 0.354 | **0.433** |
| Tumours found by the U-Net | 76 / 314 | **117 / 314** |
| Typical volume error (median) | 47.7% | **44.5%** |
| Same grew/shrank/unclear call as the expert | **9 / 13** | 8 / 13 |

![Tumours found by size](docs/tumours_found.png)

The false-alarm filter removes 88.5% of false alarms, but keeps only 42.5% of the real spots.

| Confidence shown | Really a tumour (test) |
|---|---|
| High | 78% |
| Medium | 44% |
| Low | 32% |

## What failed, and what I learned

- **The first training collapsed.** The model learned to say "never tumour". My score hid it, because
  empty batches counted as perfect. I balanced the batches and fixed the score.
- **Small tumours are still missed:** 35 of 207 found, against 42 of 49 large ones.
- **v2 finds more but is less precise** (precision 0.568 to 0.459), and its change calls did not improve.
- **One change call was the wrong way round:** the model said grew, the expert outlines said shrank.
- **The filter's raw score was too confident,** so I corrected it on validation patients before showing it.
- **7 test patients is a small test.** These numbers could move a lot on other hospitals' scans.

## Try the app

Shows 2 of the test patients and uses the real trained model (Python 3.12).

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repeat the study

```bash
pip install -r requirements-train.txt
python split_data.py          # split patients (scans go in data/raw)
python make_slices.py         # 3D scans to 2D slices
python train.py 15            # train the U-Net (I used a free Kaggle GPU)
python test.py                # score it on the test patients
python false_alarm_check.py   # train the false-alarm filter
python measure.py             # count and measure
python compare.py             # grew / shrank / unclear
python tumour_confidence.py   # confidence per tumour
python shrink_model.py        # small copy of the U-Net for the app
streamlit run app.py          # dashboard
```

## Next

Train the 3-slice version (`CHANNELS = 3` in `dataset.py`), so the model can tell a blood vessel
from a small tumour. The code is ready but not trained.

## Credits

**Dataset:** Correia de Verdier, M., Saluja, R., Gupta, D., Hattangadi-Gluth, J., Beaumont, T., Seibert, T., Dale, A.,
Farid, N., Gagnon, L., Rudie, J. (2026). *The University of California San Diego Longitudinal Brain Metastases
Annotated Multimodal MRI Dataset (UCSD-BMETS-Longitudinal)* (version 1) [Dataset]. The Cancer Imaging Archive.
https://doi.org/10.7937/5ejb-9g94. Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Anyone using these scans must follow the
[TCIA Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/)
and never try to identify a patient.

Line figures use [Hairline](static/HAIRLINE_LICENSE.txt) by Lucas Marques (MIT).
