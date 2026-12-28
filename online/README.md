# Scans in this folder

Two of the study's test patients (BMETS0002 and BMETS0016), so the app also works online.

**Source:** Correia de Verdier, M., Saluja, R., Gupta, D., Hattangadi-Gluth, J., Beaumont, T., Seibert, T.,
Dale, A., Farid, N., Gagnon, L., Rudie, J. (2026). The University of California San Diego Longitudinal Brain
Metastases Annotated Multimodal MRI Dataset (UCSD-BMETS-Longitudinal) (version 1) [Dataset].
The Cancer Imaging Archive. https://doi.org/10.7937/5ejb-9g94

**Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use these files, give the same credit.

**What is changed:**
- `raw/BMETS*.nii.gz`: the original contrast T1 files, not changed.
- `scans/*.npz`: the scans cut into 256 x 256 slices with adjusted brightness, the expert's tumour masks at the
  same size, and the tumour masks drawn by my own model.
- `unet_output/*.npz`: my U-Net's output on the two `raw/` scans, so the samples open quickly online.
- `raw/made_up_ct.nii.gz`: not from the dataset. A made-up box, to show that the app refuses CT scans.

**Privacy:** the dataset authors removed names and faces. Never try to find out who a patient is. Follow the
[TCIA Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).
