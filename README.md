# 🧠 Brain MRI Tumor Segmentation

🚀 **Live App:** [brain-mri-tumor-segmentation-lsv9.onrender.com](https://brain-mri-tumor-segmentation-lsv9.onrender.com)

## 📌 Project Overview

This project is a PyTorch U-Net that outlines lower-grade glioma (the abnormal area seen on FLAIR MRI) on brain MRI slices, pixel by pixel. It was trained on 110 patients from The Cancer Imaging Archive, with tumor masks drawn by a radiologist. A Flask web app lets anyone upload a slice, or pick a test patient's slice, and see the outline the model draws next to the radiologist's. The system is part of Bimar Health AI, named after the bimaristan, the hospital of the medieval Islamic world.

Segmentation results are often reported on a handful of validation patients that were also used to choose the model. I wanted a number I could stand behind, so every patient's slices stay in one set, a separate group of 16 test patients was scored only after every choice was made on validation, and each result is broken down by patient, by slice, and by tumor size. **The final model reached a mean Dice of 0.757 (median 0.844) on the 16 unseen test patients**, and the analysis shows exactly where it fails.

## 🎯 Key Features

✅ Dataset Audit: Patient, slice, and mask counts, institutions, image and mask formats, and tumor counts per slice and per patient.<br>
✅ Faster Preprocessing: Masks are converted to 0 and 1 in a visible step, slices are stored in half precision, and the result is cached so the notebook reruns without the 10-minute preprocessing step.<br>
✅ Patient-Level Split: 78 / 16 / 16 patients for training, validation, and test, balanced across institutions, with no patient in more than one set.<br>
✅ Modular PyTorch Code: Separate files for the dataset, augmentation, U-Net, loss functions, logger, training, and inference, updated for current Python and the Apple Silicon GPU.<br>
✅ Careful Details: Augmentation fills new borders with the true background, Dice counts a slice as a perfect match when both masks are empty, and training progress is logged to a simple CSV file.<br>
✅ Fuller Evaluation: Dice, IoU, sensitivity, and precision per patient, plus tumor detection by slice with a confusion matrix.<br>
✅ Error Analysis: Dice against tumor size, predicted against true tumor size, results by institution, and a close look at the worst patients.<br>
✅ Experiments: Dice loss vs Dice plus binary cross-entropy, largest-region cleanup on vs off, and 10 vs 20 epochs, all chosen on validation only.<br>
✅ Genomic Associations: Tumor size compared across genomic subtype clusters with Kruskal-Wallis tests and a hand-written Benjamini-Hochberg correction.<br>
✅ Half-Size Model: The final model saved in half precision (15.6 MB instead of 31.1 MB) with an identical test score.<br>
✅ Reproducible Notebook: One seed for everything, and `REPROCESS` and `RETRAIN` switches so the whole notebook reruns without preprocessing or training again.<br>
✅ Web App: Flask app with upload, three test-patient examples, the radiologist's outline, and a Dice score for each example, under the Bimar Health AI brand.<br>
✅ Live Deployment: Hosted on Render with gunicorn and CPU-only PyTorch.

## 📂 Repository Files

| File | Description |
|---|---|
| `Brain_MRI_Segmentation.ipynb` | Notebook with the dataset audit, preprocessing, split, training, evaluation, experiments, and genomic associations |
| `utils.py` | Reading, cropping, padding, resizing, and normalizing each patient, caching, and the Dice score |
| `dataset.py` | PyTorch dataset that serves one slice at a time, favoring slices with more tumor during training |
| `transform.py` | Random zoom, rotation, and left-right flip applied to each slice and its mask |
| `unet.py` | U-Net with batch normalization (7,763,041 parameters) |
| `loss.py` | Dice loss and Dice plus binary cross-entropy loss |
| `logger.py` | Saves training progress to CSV |
| `train.py` | Training and evaluation loops |
| `inference.py` | Rebuilds each patient's volume, largest-region cleanup, metrics, and the Dice chart |
| `mri_engine.py` | Segments one slice for the web app |
| `app.py` | Flask web app |
| `templates/index.html` | App page |
| `static/style.css`, `static/script.js` | Page design and upload behavior |
| `static/samples/` | Three test-patient slices and their radiologist masks |
| `outputs/unet_final_fp16.pt` | Final model used by the app (half precision) |
| `outputs/*.csv` | Patient split, training histories, test metrics, and tumor size by subtype |
| `figures/` | Charts saved from the notebook |
| `requirements.txt` | Packages for the notebook (Apple Silicon Mac) |
| `.gitignore` | Keeps the dataset, the preprocessing cache, and extra model files out of the repository |
| `requirements-app.txt`, `.python-version` | Packages and Python version for deployment |

## 🧹 Data Preparation

- Used the `kaggle_3m` folder of the Kaggle dataset: **110 patients, 3,929 slices, each with a radiologist's mask**. Each slice is 256 x 256 pixels with three MRI sequences stored as color channels: pre-contrast, FLAIR, and post-contrast.
- **1,373 slices (34.9%) contain tumor**, and every patient has at least 3 tumor slices.
- Patients come from five institutions: CS (16), DU (45), EZ (1), FG (14), and HT (34).
- For each patient: dropped the first and last slice, cropped to the brain, padded to square, resized to 256 x 256, and normalized each channel. This kept **3,668 slices (1,371 with tumor)**.
- Split by patient, 15% to validation and 15% to test within each institution (the single EZ patient stays in training):

| Set | Patients | Slices | Tumor slices |
|---|---:|---:|---:|
| Training | 78 | 2,502 | 948 (37.9%) |
| Validation | 16 | 610 | 224 (36.7%) |
| Test | 16 | 556 | 199 (35.8%) |

- Training slices are drawn at random, favoring slices with more tumor (94% of sampled slices had tumor), and get a random zoom of up to 5%, rotation of up to 15 degrees, and a left-right flip.
- Trained with Adam (learning rate 0.0001, batch size 16) and kept the epoch with the highest mean validation Dice per patient. One epoch took about 2.4 minutes on an Apple Silicon GPU.
- To rerun the notebook, download the dataset from Kaggle and place the `kaggle_3m` folder inside a folder called `MRI Scans` next to the notebook. The first run builds the preprocessing cache (about 10 minutes); after that, `REPROCESS = False` and `RETRAIN = False` load the saved results.

![Example slices with the radiologist's outline](figures/example_slices.png)

![Augmentation examples](figures/augmentation_examples.png)

## 🛠️ Skills & Tools Applied

- **Language and Environment:** Python, Visual Studio Code, Jupyter Notebook, Apple Silicon GPU (MPS)
- **Libraries:** PyTorch, NumPy, pandas, scikit-image, SciPy, scikit-learn, Matplotlib, Pillow, Flask
- **Deep Learning:** U-Net segmentation, custom PyTorch datasets, data augmentation, Dice and cross-entropy losses, model selection on validation
- **Software Design:** Splitting a project into reusable modules, caching, reproducible runs, half-precision model export
- **Model Evaluation:** Patient-level splitting, Dice, IoU, sensitivity, precision, confusion matrices, error analysis
- **Statistics:** Spearman and Pearson correlation, Kruskal-Wallis tests, Benjamini-Hochberg correction
- **Web and Deployment:** Flask, HTML, CSS, JavaScript, gunicorn, GitHub, Render
- **Clinical Knowledge:** FLAIR abnormality in lower-grade glioma, reading axial brain MRI, safe wording for a non-diagnostic tool

## 📈 Business Questions Answered

This project provides insights into:

- How well does the model outline tumors on patients it has never seen?
- Which patients does it fail on, and why?
- How reliably does it tell slices with tumor from slices without?
- Do common tweaks (a different loss, a cleanup step, longer training) actually help?
- Is tumor size associated with genomic subtype?

## 💡 Key Insights

### Training
- With Dice loss, the best validation Dice was **0.734 after 10 epochs**. Training was still improving, so a 20-epoch run was added. It peaked at **0.764 at epoch 16**, after which training loss kept falling while validation Dice slipped (the start of overfitting).
- Dice plus binary cross-entropy gave smoother curves but a lower best validation Dice (**0.684**), so it was not used.

![Training curves, 20 epochs](figures/training_curves_dice_20ep.png)

### Final Model (chosen on validation)

| Option | Validation mean Dice |
|---|---:|
| 10 epochs | 0.734 |
| 10 epochs + cleanup | 0.747 |
| 20 epochs | 0.764 |
| **20 epochs + cleanup** | **0.785** |

- On the 16 test patients, the final model scored **mean Dice 0.757, median 0.844**, IoU 0.652, sensitivity 0.73, and precision 0.81. **9 of 16 patients scored above 0.80**, and the best reached 0.950.
- **One patient scored 0.000.** CS_5395 has a small tumor (2,356 pixels in total), and the model drew larger false alarms on nearby slices. The cleanup step keeps only the largest region, so it kept a false alarm and removed the real tumor. Without this patient, the mean Dice is 0.808.
- The cleanup step raised validation Dice but slightly lowered test Dice for the 10-epoch model (0.752 to 0.747). The choice stayed with validation, as decided before testing.

![Test Dice per patient](figures/test_dsc_final.png)

![Best, middle, and worst test patients](figures/test_outlines_final.png)

### Tumor Detection by Slice (10-epoch model)
- **91.0% of tumor slices were caught** (181 of 199) and **90.5% of clear slices were left clear** (323 of 357).
- Over half of the slices with false alarms (18 of 34) came from just two patients, including CS_5395.

![Tumor detection confusion matrix](figures/test_slice_confusion_dice.png)

### Error Analysis (10-epoch model)
- Predicted and true tumor size per patient were closely related (**Pearson r = 0.96**).
- Dice had no clear link with tumor size (Spearman rho = 0.26, p = 0.34). The weakest patients included both the smallest and one of the largest tumors.
- Institutions with only 2 test patients (CS and FG) had lower averages, but groups this small cannot support a comparison.

![Error analysis](figures/test_error_analysis_dice.png)

### Tumor Size and Genomic Subtypes (all 110 patients, radiologist masks)
- Tumor size differed across **RPPA clusters (p = 0.001), copy number clusters (p = 0.004), and methylation clusters (p = 0.004)**, and all three stayed below 0.05 after correcting for 10 tests.
- No clear difference was found by tumor grade, histological type, RNA sequencing cluster, or survival status.
- These are associations in this dataset, not evidence that a subtype causes larger tumors. One methylation group has only 4 patients.

![Tumor size by subtype](figures/tumor_size_by_subtype.png)

### Web App
- On the three examples in the app, the model's outline matches the radiologist's with a Dice of 0.973 (large tumor), 0.831 (small tumor), and 1.000 (no tumor).
- The app sees one slice at a time, so it normalizes each slice on its own instead of using the whole scan. Scored the same way on the original test slices, it reaches a **mean Dice of 0.730**, slightly below the notebook's 0.757. The cleanup step lowered validation Dice in this setting, so the app does not use it.

*Data limits: 110 patients with lower-grade glioma from five institutions in The Cancer Genome Atlas, with masks drawn by one radiologist. The test set has 16 patients, so a single patient moves the mean noticeably. Tumor size is measured in pixels, because physical pixel size is not part of the dataset. Results show associations in this data and are not clinical accuracy. This is not a medical device.*

## ✅ Recommendations

- Split medical images by patient, and keep a test set that plays no part in choosing the model.
- Report the median and the worst cases alongside the mean, since one patient can pull the mean down sharply.
- Test postprocessing steps on validation data before using them, because a step that helps on average can fail badly on small tumors.
- Check whether a model trained on whole scans still works when it sees one slice at a time.
- Treat links between tumor features and genomic subtypes as leads for further study, not conclusions.

## 🚀 Learning Outcomes

Building this project strengthened my skills in:

📌 Building and deploying my first image segmentation model, from notebook to live web app<br>
📌 Organizing a PyTorch project into reusable modules: dataset, augmentation, model, loss, training, and inference<br>
📌 Designing a patient-level evaluation and choosing models on validation only<br>
📌 Reading segmentation results by patient, by slice, and by tumor size<br>
📌 Testing statistical associations with a correction for multiple tests<br>
📌 Deploying a PyTorch model with Flask, gunicorn, GitHub, and Render

## 🔮 Next Steps

- Use all slices of a scan at once (a 3D model, or neighboring slices as extra input) so the app can use whole-scan context.
- Replace the largest-region cleanup with a rule that protects small tumors, such as removing only very small spots.
- Train longer with a learning rate schedule and early stopping.
- Test on scans from other institutions and on high-grade gliomas.
- Study tumor shape, not just size, against genomic subtypes.

## 🙌 Acknowledgment

This project taught me that a segmentation score is only as meaningful as the patients behind it. Keeping a separate test set and looking at every patient turned one average into a clear picture of what the model does well and where it still fails.

Dataset: [Brain MRI segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) on Kaggle, and the [Brain segmentation PyTorch notebook](https://www.kaggle.com/code/mateuszbuda/brain-segmentation-pytorch) on Kaggle as the starting point for the U-Net code. Images come from [The Cancer Imaging Archive (TCGA-LGG)](https://www.cancerimagingarchive.net/collection/tcga-lgg/) and genomic clusters from The Cancer Genome Atlas. Buda, M., Saha, A., and Mazurowski, M. A., "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm," *Computers in Biology and Medicine* 109 (2019). Model: Ronneberger, O., Fischer, P., and Brox, T., ["U-Net: Convolutional Networks for Biomedical Image Segmentation"](https://arxiv.org/abs/1505.04597), MICCAI 2015.

## 👨‍💻 Author

**Omar Shazley**: Data Analyst | Python, Excel, SQL, and healthcare data analytics

💼 [LinkedIn](https://www.linkedin.com/in/omar-shazley-914a16b1/)<br>
💻 [GitHub Portfolio](https://github.com/Bromar95)<br>
📧 Email: [omarshazley@gmail.com](mailto:omarshazley@gmail.com)

✨ If you like this project, don't forget to ⭐ star the repo!
