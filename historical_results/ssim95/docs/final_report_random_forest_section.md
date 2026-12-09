# Random Forest contribution — report-ready draft

*This section is intended for integration into an approximately eight-page joint report. Figure and table numbers should be assigned after the CNN section is added. Results refer to the SSIM ≥0.95 split. A subsequent visual audit confirmed one train–test duplicate in that split, so its numerically verified test results are exploratory and cannot be presented as leakage-free final estimates. The earlier exact-duplicate-only test results are superseded.*

## Related work

Random Forests aggregate decision trees trained with bootstrap sampling and randomized feature choices, reducing the dependence of an ensemble on any single training sample or tree structure [1]. This makes them a useful nonlinear reference for a small set of engineered MRI descriptors. Histogram of Oriented Gradients (HOG) summarizes local gradient directions and was introduced for visual object detection [2]. Local Binary Patterns (LBP) encode intensity comparisons around a pixel and summarize local texture [3]. These descriptors represent different aspects of image appearance: HOG emphasizes edge organization, whereas LBP emphasizes local intensity patterns. Traditional MRI machine-learning studies have combined intensity, shape, and texture features with classifiers such as support vector machines [4]. Their clinical tasks, acquisition protocols, and patient-level datasets differ from the present image-level tumor/no-tumor exercise, so their reported performance is not directly comparable.

## Methodology

We extended the midterm's two handcrafted descriptors with HOG and LBP and trained a Random Forest to classify a single MRI image as tumor-positive or no-tumor. A forest provides a nonlinear comparison to the midterm Perceptron and SVM models without requiring a fitted feature-scaling stage. It also complements the partner's CNN by testing a compact, explicit feature representation.

For each of (B) trees, the classifier draws a bootstrap sample from the training images. At each node it considers a random subset of feature coordinates and chooses the split that minimizes Gini impurity,

\[
G(S)=1-\sum_{c\in\{-1,+1\}}\hat p(c\mid S)^2.
\]

The forest averages tree probabilities for the tumor class and predicts tumor when the average reaches the fixed decision threshold (t=0.5):

\[
\hat p(+1\mid x)=\frac{1}{B}\sum_{b=1}^{B}\hat p_b(+1\mid x),\qquad
\hat y(x)=\begin{cases}+1,&\hat p(+1\mid x)\ge t,\\-1,&\text{otherwise.}\end{cases}
\]

The dataset contains 246 images from the midterm's `yes_shaped` and `no_shaped` folders: 150 tumor-positive and 96 no-tumor. All images were converted to grayscale and bilinearly resized to (128\times128). This fixed transformation is applied independently to each image. The original descriptors are corrected implementations of the midterm's intended ideas: (i) the absolute difference between left- and right-half intensity variances, divided by (255^2), and (ii) the range of mean intensity over a (3\times2) grid of the nonblack brain bounding box, divided by 255. They retain the concepts of symmetry and regional contrast but are not numerically equivalent to the midterm's faulty feature code.

HOG uses nine orientation bins, (16\times16)-pixel cells, (2\times2)-cell blocks, and L2-Hys normalization, giving 1,764 coordinates. Uniform LBP uses eight neighbors at radius one; its normalized histogram has ten bins. The original features contribute two coordinates. Seven predetermined feature sets were evaluated: original only, HOG only, LBP only, HOG+LBP, original+HOG, original+LBP, and all three. Each image's features were concatenated by columns in the manifest's row order, preserving feature–label alignment. The forest was fitted only on training rows; image-local extraction before splitting required no learned normalization.

Before training, decoded-pixel hashes identified exact copies. A second screening step compared 64-pixel grayscale thumbnails by structural similarity (SSIM) and grouped pairs with SSIM at least 0.95. Each group was assigned wholly to one split. This correction reduced leakage from the earlier exact-copy-only manifest. The resulting stratified manifest has 167 training images (99 tumor, 68 no-tumor), 37 validation images (24, 13), and 42 test images (27, 15). A later audit found that `Y61.jpg` (test, tumor) and `Y71.JPG` (train, tumor) have SSIM 0.8919 but show the same anatomy and lesion at different image sizes. This confirmed duplicate crossed the threshold-defined groups. The saved manifest and model were not changed in this follow-up so the original experiment remains traceable; a repaired split and reevaluation are required before a leakage-free final comparison. The source lacks patient identifiers, so similarity grouping also cannot establish patient independence.

We fitted all seven feature sets with a 100-tree default forest and selected by tumor-positive validation F1, breaking ties by the predetermined feature-set order. We then varied one parameter at a time: 50/100/200/500 trees, maximum depth 5/10/20/unrestricted, minimum leaf size 1/2/4, and `sqrt`/`log2` feature subsampling. The first-tested candidate won F1 ties. Class weights were balanced, the random seed was 42, and minimum split size was two. The held-out test set was evaluated after the model and threshold were fixed. The tuning design is limited and does not claim global optimality.

Tumor was the positive class. With true positives (TP), false positives (FP), true negatives (TN), and false negatives (FN), the key metrics were

\[
\mathrm{precision}=\frac{TP}{TP+FP},\quad
\mathrm{sensitivity}=\frac{TP}{TP+FN},\quad
\mathrm{specificity}=\frac{TN}{TN+FP},\quad
F_1=\frac{2TP}{2TP+FP+FN}.
\]

We also report accuracy, balanced accuracy (the mean of sensitivity and specificity), and ROC-AUC calculated from tumor-class prediction scores. All comparisons in this section use the corrected manifest. The historical midterm JSON files used a feature matrix that misaligned images and features and therefore serve only as project history.

## Experimental results and discussion

**Feature ablation.** With the common 100-tree configuration and saved validation split, F1 was 0.667 for original descriptors, 0.852 for HOG, 0.873 for LBP, 0.873 for HOG+LBP, 0.852 for original+HOG, 0.868 for original+LBP, and 0.852 for all three. The prespecified tie rule selected LBP alone. These results show that enhanced descriptors improved this forest over the corrected original pair on this split; they do not establish that LBP is generally superior. HOG had validation ROC-AUC 0.862 with 100 trees, compared with 0.679 for LBP at that tree count. In five similarity-group-safe partitions restricted to the 167 training images, original+LBP achieved mean F1 **0.8623**, balanced accuracy **0.8022**, and ROC-AUC **0.8893**, versus LBP alone at **0.8002**, **0.7046**, and **0.7495**. The original asymmetry and regional-intensity descriptors may add information that LBP omits, but the experiments do not establish a causal mechanism or stable ordering. These robustness fits and internal evaluations did not use any held-out test image for selection. Original+LBP was not selected under the external validation F1 rule, and no retrospective switch was made. Combining HOG and LBP did not raise external validation F1 above LBP alone. All ablation forests fit training perfectly, so adding dimensions did not demonstrate a generalization benefit and may increase susceptibility to artifacts.

**Hyperparameters and cost.** The four tree counts all tied at validation F1 0.873. The 50-tree forest was chosen by the predetermined tie rule; recorded fit times rose from approximately 0.075 s for 50 trees to 1.060 s for 500 trees, without an observed F1 gain. The tested depth and maximum-feature choices also tied on validation F1. Minimum leaf size four lowered F1 to 0.830. The selected 50-tree LBP forest fitted in approximately 0.098 s in the verified run, excluding image loading and feature extraction. Its ten-coordinate input is much smaller than HOG's 1,764-coordinate vector. Short fit-time measurements vary with system load.

**Recorded performance.** At the fixed threshold 0.5, the selected model achieved validation F1 0.873 and test F1 0.814 on the saved split. Its test accuracy was 0.738, precision 0.750, sensitivity 0.889, specificity 0.467, balanced accuracy 0.678, and ROC-AUC 0.651. The test confusion matrix was TN=7, FP=8, FN=3, TP=24. These counts give F1 (48/(48+8+3)=0.814). Training accuracy **100.00%** versus test accuracy **73.81%** is a **26.19 percentage-point gap** consistent with overfitting; it does not isolate the cause. The result is numerically reproducible but affected by the confirmed cross-split duplicate.

**Class prevalence and threshold behavior.** Tumor prevalence is 64.9% in validation and 64.3% in test. A majority-class classifier that always predicts tumor obtains validation F1 0.787 with zero specificity; thus F1 alone can appear high without useful no-tumor recognition. The forest improves validation F1 by 0.086 and balanced accuracy from 0.500 to 0.731. On the already-inspected test set, the majority rule would yield F1 0.783 and balanced accuracy 0.500, compared with the forest's 0.814 and 0.678. This is a real improvement on these images, especially in rejecting no-tumor cases, but the F1 margin is small and the test set contains only 42 images. The forest still predicts tumor for 32 of 42 test images, leading to a false-positive rate of 0.533.

An exploratory validation-only sweep over all distinct prediction thresholds found that 0.5 maximized both F1 and balanced accuracy under the prespecified tie preference. At 0.5, validation sensitivity was 1.000 and specificity 0.462. Raising the threshold to 0.6 lowered sensitivity to 0.875 without improving specificity, reducing F1 to 0.808. At 0.7, specificity improved to 0.615 but sensitivity fell to 0.667 and F1 to 0.711. The positive and negative validation score distributions overlap: seven of 13 no-tumor images have tumor scores at least 0.5. This explains how F1 can be high while specificity and score-based ROC-AUC remain modest. We did not change the verified threshold or report a newly optimized test result.

**Model comparison and errors.** On the corrected validation split using the original descriptors, Perceptron F1 was 0.760, boosted Perceptron 0.723, RBF SVM 0.636, boosted SVM 0.700, and Random Forest 0.667. The enhanced forest's F1 0.873 represents a better complete pipeline than these original-feature baselines. It does not prove Random Forest is the strongest classifier: with the same selected LBP features, Perceptron reached validation F1 0.902 and RBF SVM 0.889. Those same-feature comparisons are exploratory because the feature set was selected on that validation set. The forest's 11 held-out errors comprise eight false positives and three false negatives. The error images vary in brightness, contrast, and anatomical appearance, so a single failure mechanism cannot be inferred from the panel.

## Limitations and conclusion

This is an image-level study on one small, curated dataset. Patient identities, scanner information, MRI sequences, and acquisition protocols are missing. One visibly duplicated slice remains across training and test. Class means differ for image width (330.35 no tumor versus 360.01 tumor pixels), height (341.32 versus 414.63), width/height aspect ratio (0.983 versus 0.864), border-black fraction (0.901 versus 0.772), global grayscale mean (0.187 versus 0.264), and global black-pixel fraction (0.448 versus 0.319). A training-only artifact probe achieved mean internal F1 0.797 using technical cues alone. These are potential dataset biases; they do not show that the selected forest relied on a particular artifact. Class prevalence inflates positive-class F1, while no-tumor specificity and test ROC-AUC are modest. The dataset was not externally validated, and no clinical reliability claim is warranted.

The contribution demonstrates a reproducible Random Forest workflow with corrected feature alignment, duplicate-aware splitting, seven feature ablations, limited hyperparameter selection, independent refitting, and explicit error and threshold analyses. Enhanced handcrafted features improved this forest over the corrected midterm-inspired descriptors on the saved validation split. The selected 50-tree LBP-only forest and its fixed-threshold metrics remain the frozen, traceable experiment; the newly confirmed leak prevents treating its test metrics as an independent final estimate. Before final comparison, repair the split, reevaluate the fixed configuration without test-based reselection, seek patient-level provenance, and examine acquisition artifacts. A truly independent dataset remains necessary for confirmatory generalization claims.

## References

1. Breiman, L. (2001). “Random Forests.” *Machine Learning*, 45, 5–32. [doi:10.1023/A:1010933404324](https://link.springer.com/article/10.1023/A:1010933404324).
2. Dalal, N., & Triggs, B. (2005). “Histograms of Oriented Gradients for Human Detection.” *Proceedings of CVPR*, 886–893. [doi:10.1109/CVPR.2005.177](https://mlanthology.org/cvpr/2005/dalal2005cvpr-histograms/).
3. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). “Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 24(7), 971–987. [doi:10.1109/TPAMI.2002.1017623](https://ieeexplore.ieee.org/document/1017623).
4. Zacharaki, E. I., et al. (2009). “Classification of Brain Tumor Type and Grade Using MRI Texture and Shape in a Machine Learning Scheme.” *Magnetic Resonance in Medicine*, 62(6), 1609–1618. [doi:10.1002/mrm.22147](https://pmc.ncbi.nlm.nih.gov/articles/PMC2863141/).
