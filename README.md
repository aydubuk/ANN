# Brain tumor classification from MRI images

COM4573 Artificial Neural Networks semester project. Given one contrast-enhanced T1 MRI slice, the models classify the tumor as **meningioma, glioma or pituitary tumor**. The dataset has no healthy class. The task does not cover tumor detection or clinical diagnosis.

The study asks whether deeper CNNs outperform shallower networks with similar parameter counts and whether class-specific auxiliary losses help three parallel branches specialize.

## Main results

Each notebook runs one architecture. All five use the same [preprocessing and training code](on_isleme/). The [HOG-SVM baseline](on_isleme/modeller/svm.py) uses the same patient partitions.

| Model | Trainable parameters | Slice macro-F1 | Patient-group macro-F1 |
|---|---:|---:|---:|
| HOG + RBF SVM | — | 81.50% | 82.14% |
| [Shallow CNN](notebooklar/01_sig.ipynb) | 421,603 | 83.66% | 85.75% |
| [Deep CNN](notebooklar/02_derin.ipynb) | 1,205,923 | 87.22% | 88.44% |
| [Wide shallow CNN](notebooklar/03_genis_sig.ipynb) | 1,208,403 | 84.33% | 86.19% |
| [Three-expert CNN, V2](notebooklar/04_uc_uzman.ipynb) | 1,203,852 | **89.22%** | **89.79%** |
| [Three-branch control](notebooklar/05_uc_dal_kontrol.ipynb) | 1,203,657 | 88.45% | 89.68% |

The deep CNN gained 2.89 percentage points over the similarly sized wide shallow model (95% paired patient bootstrap interval 1.37 to 4.61). The three experts exceeded the control by 0.76 points (−0.20 to 1.80). That interval includes zero, so the experiment does not establish that specialization caused the gain. The three auxiliary heads add 195 parameters during training and are removed at inference.

## Code map

The [five notebooks](notebooklar/) share three data preparation steps. Each notebook selects one architecture and calls the same training code.

| Step | Responsibility |
|---|---|
| [Clean](on_isleme/clean.py) | Inventory the MRI files, check for exact and near duplicates, and optionally check shifted copies. |
| [Prepare data](on_isleme/veri.py) | Create patient folds, check for leakage, normalize and resize images, then build data loaders. |
| [Augmentation](on_isleme/augmentation.py) | Apply seeded flips and rotations to training images and preview their effects. |

[Settings](on_isleme/ayarlar.py) define the paths, seeds and training parameters. [Models](on_isleme/modeller/) contains the CNNs, training loop, SVM and expert variants. [Evaluation](on_isleme/degerlendirme/) contains the metrics, figures and comparisons. [Tests](on_isleme/testler/) check each stage.

## Data and evaluation

[Jun Cheng, Brain Tumor Dataset, Figshare v8](https://doi.org/10.6084/m9.figshare.1512427.v8) contains 3,064 slices from 233 patient identifiers. The class counts are 708 meningioma, 1,426 glioma and 930 pituitary tumor slices. Grouping identifiers that differ only by a trailing letter yields 209 patient groups.

- Five stratified folds keep each group together. Each round uses three folds for training, one for validation and one for testing. Each slice appears in a test fold once per seed.
- Intensities are clipped at the first and 99th percentiles per slice, scaled to [0, 1] and resized to 128 × 128. Training data alone determine normalization and class weights. Flips and rotations up to 10° apply only to training images. Masks and patient identifiers are excluded from model inputs.
- The CNNs use AdamW, batch size 32, an initial learning rate of 0.001 and up to 80 epochs. Validation macro-F1 selects checkpoints. The SVM uses 1,764 HOG features and 24 candidate configurations per fold.
- The [evaluation code](on_isleme/degerlendirme/rapor.py) averages CNN metrics across three seeds (42, 1337, 2026) within each fold, then across folds. Patient-group predictions average class probabilities or SVM decision scores across slices. Paired bootstrap intervals use 2,000 resamples of patient groups within folds.

## Reproduce the experiments

Use Python 3.12. Run commands from the repository root. The examples use a Linux shell. A CUDA GPU is recommended for the full experiment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract the four image archives from Figshare into `data/mat/` so that it directly contains `1.mat` through `3064.mat`. Alternatively set `TUMOR_MAT` to an absolute directory before starting Python or Jupyter.

```bash
python -m on_isleme.clean
python -m unittest discover -s on_isleme -v
```

Preparation checks for duplicate images, builds the local inventory and verifies the original fold assignments by checksum. For the additional shifted-duplicate audit, run `python -m on_isleme.clean --kayma` with the appropriate input directory. Keep generated metadata and logs private because they may contain patient identifiers.

### Quick check

Open the five notebooks in VS Code or Jupyter with the virtual environment selected. The explanations in the notebooks are in Turkish. Keep `MOD = "pilot"` for two epochs on 36 training and 12 validation slices. The following commands run the same pilot without a notebook interface.

```bash
python -c 'from on_isleme.modeller.egitim import deney_calistir, PARAMETRE; [deney_calistir(m) for m in PARAMETRE]'
python -m on_isleme.modeller.svm
python -m on_isleme.degerlendirme.degerlendir
```

### Full training and evaluation

```bash
python -m on_isleme.modeller.egitim
python -m on_isleme.modeller.svm --tam
python -m on_isleme.degerlendirme.degerlendir --test
```

The first command runs all 75 CNN fits. Setting `MOD = "tam"` in one notebook runs its 15 fits. Checkpoints created before the module reorganization have a different code signature. Keep those runs separate. Completed runs from the current version are reused and interrupted runs resume from the last saved epoch. Evaluation requires all CNN fits and five selected SVMs. It writes metrics, predictions, timing and Grad-CAM arrays to `kosular/v2/tam/test/`.

## Exploratory follow-ups

Meningioma had the lowest recall in V2. V3 emphasized missed meningiomas and used confident, correct predictions from the matching V2 teacher. V4 fine-tuned V2 with hard negatives, supervised contrastive loss and dynamic weighting. Both revisions were informed by earlier test results, so these comparisons are exploratory. Independent external validation is still needed.

| Version | Meningioma recall | Meningioma precision | Slice macro-F1 | Patient-group macro-F1 |
|---|---:|---:|---:|---:|
| V2 | 79.70% | 82.69% | 89.22% | 89.79% |
| V3 | 83.33% | 77.75% | 88.37% | 88.41% |
| V4 | 81.64% | 83.10% | 89.80% | 91.26% |

After the full baseline evaluation, run these commands in order. The V4 report uses the predictions saved by the V3 comparison.

```bash
python -m on_isleme.modeller.uzman_v3 --tam
python -m on_isleme.degerlendirme.uzman_karsilastir --test
python -m on_isleme.modeller.uzman_v4 --tam
python -m on_isleme.degerlendirme.uzman_v4_rapor --test
```

The repository contains source code and aggregate results. Downloaded MRI scans, patient records, model weights, cached arrays and individual predictions stay local.
