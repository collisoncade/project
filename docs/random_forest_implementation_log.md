# Implementation and repository audit

> **Historical implementation log.** This describes the initial audit and superseded split procedure. The frozen current manifest is `random_forest_results/dataset_splits_v2.csv`; current model selection, results, and limitations are in `docs/model_selection_protocol_v2.md` and `docs/random_forest_validation_report.md`.

The initial Git working tree was clean. The repository contained `main.py`, `Perceptron.py`, `PerceptronBoosting.py`, `SVMBoosting.py`, `test.ipynb`, and four historical result JSON files. No Random Forest, HOG, LBP, or CNN source was present. The six dataset folders are `yes` (155), `no` (98), `yes_cleaned` (143), `no_cleaned` (95), `yes_shaped` (150), and `no_shaped` (96). The shaped folders are the midterm inputs. Among their 246 images, 244 decode as JPEG and 2 as PNG; dimensions vary. There are 16 identical-pixel pairs. No patient identifiers were found in the folder scheme or filenames.

Confirmed midterm issues, preserved without editing the original files:

1. `main.py` builds `np.array(augmented + x_1 + x_2).reshape((len(x_1), 3))`. This interleaves blocks of separate features into unrelated rows instead of stacking columns, breaking image/label alignment and invalidating direct interpretation of the historical metrics.
2. `THRESHOLD_TO_ZERO` and `BOOST_DISCOURAGE_THRESHOLD` assign new arrays locally and neither return nor mutate the input. Calls in the feature functions therefore have no intended threshold effect. The `boost_add` branch also adds `discourage_sub` instead of `boost_add`.
3. `int(bottom_of_brain-top_of_brain/3)` and `int(right_of_brain-left_of_brain/2)` are not thirds/halves of the brain span. Several regional slices consequently can be empty or misplaced, distorting the second descriptor.
4. `main.py` shuffles with no fixed seed, does not stratify, and repeatedly uses a held-out split during threshold and model selection. Some historical experiments call `perceptron.accuracy(X, y)`, which evaluates training samples as well as held-out ones.
5. `SVMBoosting.py` multiplies every sample weight by the same factor and never normalizes or resamples by the weights. Its weak learner is trained repeatedly on one fixed bootstrap sample, so it is not effective boosting. `PerceptronBoosting.py` does update misclassified weights in the intended direction but can loop indefinitely when weighted error is at least 0.5; its zero-error branch calls `.append` on NumPy arrays. `Perceptron.py` can likewise fail if no misclassified point remains before its fixed iteration count.

The new baselines use corrected scikit-learn Perceptron/SVM implementations and a bounded weighted-resampling boosting routine. They are methodological comparisons, not faithful reproductions of the historical result JSON files. All new results are stored separately under `random_forest_results/`.

Environment: system Python 3.14.0; repository `proj_env` is a macOS Python 3.9 environment and not usable on this Windows host. Existing system packages included NumPy, pandas, scikit-learn, Pillow, Matplotlib, and joblib. scikit-image and pytest were installed for this run. No GPU dependency is used.
