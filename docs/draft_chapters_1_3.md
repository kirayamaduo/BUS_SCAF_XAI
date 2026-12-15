# Working Draft: Chapters 1 & 3 + Reference Key Map

- Project Title: Explainable Deep Learning for Medical Image Segmentation and Disease Classification
- Student Major: BSc (Hons) Software Engineering (CDUT-OBU, 2023 Cohort)
- Supervisor: Dr. Collins Sey
- Submission Date: 13 November 2026
- Target Datasets: BUS-BRA (primary, 5-fold CV) & BUSI (external cross-dataset validation)

---

## Reference Library (25 Verified Entries in `references_proposal.ris` / `.bib`)
1. Bray et al. (2024) — Global cancer statistics 2022 (*CA: A Cancer Journal for Clinicians*), DOI: `10.3322/caac.21834`
2. Gómez-Flores et al. (2023/2024) — BUS-BRA dataset (*Medical Physics*), DOI: `10.1002/mp.16812`
3. Al-Dhabyani et al. (2020) — BUSI dataset (*Data in Brief*), DOI: `10.1016/j.dib.2019.104863`
4. Ning et al. (2022) — SMU-Net (*IEEE TMI*), DOI: `10.1109/TMI.2021.3116087`
5. Fiasam, Rao, **Collins Sey** et al. (2023) — SCAF-DG (*IEEE PRAI*), DOI: `10.1109/PRAI59366.2023.10332061`
6. Shu et al. (2024) — CSCA U-Net (*Artificial Intelligence in Medicine*), DOI: `10.1016/j.artmed.2024.102800`
7. Fu et al. (2024) — TSCA-Net (*Computers in Biology and Medicine*), DOI: `10.1016/j.compbiomed.2024.107938`
8. Chen & Kim (2024) — Multi-Convolutional Channel Residual Spatial Attention U-Net (*IEEE Access*), DOI: `10.1109/ACCESS.2024.3405957`
9. Zhang et al. (2025) — Advances in attention mechanisms for medical image segmentation (*Computer Science Review*), DOI: `10.1016/j.cosrev.2024.100721`
10. He et al. (2024) — ACSNet multi-task (*Computers in Biology and Medicine*), DOI: `10.1016/j.compbiomed.2024.108319`
11. Aumente-Maestro et al. (2025) — Multi-task framework + BUSI curation (*Computer Methods and Programs in Biomedicine*), DOI: `10.1016/j.cmpb.2024.108540`
12. Lu et al. (2025) — MTL-OCA (*Frontiers in Oncology*), DOI: `10.3389/fonc.2025.1567577`
13. Madhu et al. (2024) — UCapsNet (*Cancers*), DOI: `10.3390/cancers16223777`
14. Rodriguez et al. (2024) — Multi-Task Swin & VMamba (*IEEE PRAI*), DOI: `10.1109/PRAI62207.2024.10827729`
15. Wang et al. (2025) — TEBLS (*Applied Sciences*), DOI: `10.3390/app15031295`
16. Jiao et al. (2025) — BS-Mamba (*IJPRAI*), DOI: `10.1142/S0218001425400026`
17. Nasiri-Sarvi et al. (2025) — Vision Mamba for BUS Classification (*LNCS / MICCAI Workshop*), DOI: `10.1007/978-3-031-77789-9_15`
18. Wei et al. (2025) — Mamba breast tumor segmentation (*Frontiers in Oncology*), DOI: `10.3389/fonc.2025.1672274`
19. Hameed & Sim (2026) — Explainable AI in breast cancer ultrasound imaging (*Frontiers in Digital Health*), DOI: `10.3389/fdgth.2026.1846763`
20. Salahuddin et al. (2022) — Transparency of DNNs (*Computers in Biology and Medicine*), DOI: `10.1016/j.compbiomed.2021.105111`
21. Rheude et al. (2024) — CAM Algorithms for Medical Semantic Segmentation (*MELBA*), DOI: `10.59275/j.melba.2024-ebd3`
22. Suara et al. (2024) — Is Grad-CAM Explainable in Medical Images? (*Springer CVIP*), DOI: `10.1007/978-3-031-58181-6_11`
23. Woo et al. (2018) — CBAM (*ECCV*), DOI: `10.1007/978-3-030-01234-2_1`
24. Lin et al. (2018/2020) — Focal Loss (*IEEE TPAMI*), DOI: `10.1109/TPAMI.2018.2858826`
25. Selvaraju et al. (2019/2020) — Grad-CAM (*IJCV*), DOI: `10.1007/s11263-019-01228-7`

---

## Chapter 1. Introduction (From Claude — needs minor citation polish for Bray 2024 & BUSI check)

This chapter sets out the clinical and technical context of the project, states its aim and objectives, defines its scope and audience, and outlines the structure of the final report.

### 1.1 Background of Study
Breast cancer is one of the most commonly diagnosed cancers in women [Bray 2024]. Ultrasound is widely used for screening and diagnosis because it is inexpensive, portable and free of ionising radiation. Its images are hard to interpret, though. Speckle noise, acoustic shadowing and blurred tumour margins reduce the contrast between a lesion and the tissue around it, and image appearance varies between scanners and operators [Gómez-Flores 2023]. Deep learning has performed well on this data, but most published systems are single-task classifiers. They return a benign or malignant label without showing which region drove the decision, and a radiologist has little reason to trust a label that comes with no explanation [Hameed 2026]. Two lines of work suggest a better approach. Multi-task models that segment and classify a lesion together let the predicted mask guide the diagnosis [He 2024]. Spatial-channel attention fusion has also proved effective at suppressing noise in images from different sites [Fiasam/Sey 2023]. This project is motivated by the opportunity to combine these ideas with explainable AI (XAI).

### 1.2 Project Aim
The aim of this project is to design, implement and evaluate an explainable multi-task deep learning framework for breast ultrasound. The framework will combine spatial-channel attention fusion (SCAF) with mask-guided classification so that each lesion is segmented, classified and visually explained, and it will be developed and tested on the BUS-BRA and BUSI datasets.

### 1.3 Project Objectives
1. To curate and preprocess the BUS-BRA and BUSI datasets through standardised resizing, intensity normalisation, mask verification and leakage-free data splits, using patient-level splits on BUS-BRA and image-level duplicate auditing on BUSI.
2. To design and implement a multi-task network that embeds SCAF modules in a U-Net-style encoder–decoder and passes the predicted lesion mask to the classification head.
3. To integrate and quantitatively validate Grad-CAM-based explanations by measuring how well they overlap with ground-truth lesion masks and how faithful they remain under deletion and insertion tests.
4. To conduct rigorous ablation and cross-dataset generalisation experiments, training on BUS-BRA and testing on BUSI, and reporting Dice, IoU, HD95, accuracy, F1-score and ROC-AUC against attention baselines such as CSCA U-Net [Shu 2024].

### 1.4 Project Overview
This section sets the boundaries of the work and identifies who is expected to benefit from it. It clarifies what the project will deliver, what it leaves out, and how its outcomes might be used.

#### 1.4.1 Scope
The project covers two-dimensional B-mode breast ultrasound images only. BUS-BRA, which was collected on several scanners [Gómez-Flores 2023], is the primary development set, and BUSI [Al-Dhabyani 2020] is held out for external validation. The project matters because it treats segmentation accuracy, malignancy classification and faithful explanation as linked outputs of one model rather than as separate problems. Three-dimensional volumes, cine sequences and prospective clinical evaluation are out of scope.

#### 1.4.2 Audience
The primary audience is radiologists and clinicians who need computer-aided diagnosis tools whose outputs they can check against visible evidence. The secondary audience is medical imaging researchers studying attention mechanisms and multi-task architectures for noisy data drawn from several sources.

### 1.5 Proposed Structure of the Report
The final dissertation will have five chapters, as shown in Figure 1-1. Chapter 1 introduces the problem, aim and objectives. Chapter 2 reviews the literature on breast ultrasound analysis, attention mechanisms and XAI. Chapter 3 describes the proposed methodology. Chapter 4 presents the implementation and experimental results, and Chapter 5 concludes with limitations and directions for future work.

*(Insert Figure 1-1. Proposed structure of the project report)*

---

## Chapter 3. Methodology (From Codex — note: replace inline URL citations with IEEE keys & align XAI citations with our BibTeX)

This chapter proposes a multi-task framework for segmenting breast lesions in ultrasound images and classifying them as benign or malignant. The study will use five-fold cross-validation on BUS-BRA and external validation on BUSI. It will evaluate segmentation accuracy, malignancy discrimination, and whether the regions highlighted by Grad-CAM align with the annotated lesion and influence the model’s outputs.

### 3.1 Problem Statement
Given a breast ultrasound image $X_i$, the model will estimate a pixelwise lesion probability map and an image-level malignancy probability. Let $\Omega$ denote the image grid, $M_i:\Omega\to\{0,1\}$ the reference lesion mask, and $y_i\in\{0,1\}$ the reference class, with $0$ denoting benign and $1$ denoting malignant. The study will test whether spatial–channel attention improves delineation in the presence of speckle and indistinct boundaries, and whether predicted lesion probabilities improve classification when used to aggregate deep features.

### 3.2 Approach
#### 3.2.1 Mathematical Basis
**Spatial-Channel Attention Fusion.** Let $S_{i\ell}\in\mathbb R^{C_\ell\times H_\ell\times W_\ell}$ be the encoder skip tensor at level $\ell$, with level $1$ at the highest skip resolution. Let $\Omega_\ell$ be its spatial grid. The proposed SCAF module computes channel and spatial gates in parallel. The pooling descriptors follow the channel and spatial attention construction of Woo et al. [Woo 2018]. The parallel branches and learned fusion below define the proposed implementation.

The channel branch pools over $\Omega_\ell$ and applies the same bottleneck MLP $g_\ell:\mathbb R^{C_\ell}\to\mathbb R^{C_\ell}$ to both descriptors. With $\sigma$ denoting the sigmoid, the channel gate is
$$a_{i\ell} =\sigma\!\left( g_\ell\!\left(\operatorname{Avg}_{\Omega_\ell} S_{i\ell}\right) + g_\ell\!\left(\operatorname{Max}_{\Omega_\ell} S_{i\ell}\right) \right). \tag{3-1}$$

The spatial branch pools across channels at each location. It concatenates the two resulting maps and applies a padded $7\times 7$ convolution $K_\ell$ with one output channel. Brackets denote channel-wise concatenation.
$$b_{i\ell} =\sigma\!\left( K_\ell * \left[ \operatorname{Avg}_{\mathrm{ch}} S_{i\ell}, \operatorname{Max}_{\mathrm{ch}} S_{i\ell} \right]\right). \tag{3-2}$$

A learned scalar $\theta_\ell$ controls the relative contribution of the two gates at each skip level. For channel $k$ and location $u\in\Omega_\ell$,
$$\begin{aligned} \rho_\ell &= \sigma(\theta_\ell),\\ \widetilde S_{i\ell,k}(u) &= S_{i\ell,k}(u) \left[\rho_\ell a_{i\ell,k}+(1-\rho_\ell)b_{i\ell}(u)\right]. \end{aligned} \tag{3-3}$$

The fused multiplier lies in $(0,1)$. It allows the decoder to receive relatively more of the features assigned high gate values and less of those assigned low values. The ablation study will test whether this selective attenuation improves lesion overlap and boundary accuracy.

**Mask-guided feature aggregation.** Let $F_i\in\mathbb R^{C_F\times H_F\times W_F}$ be the shared encoder bottleneck with spatial grid $\Omega_F$, and let $D_{i1}$ be the final decoder feature tensor. The segmentation head $h_{\mathrm{seg}}$ produces logits $Z_i$ aligned to $\Omega$ and lesion probabilities $P_i$.
$$Z_i=h_{\mathrm{seg}}(D_{i1}), \qquad P_i(u)=\sigma\!\left(Z_i(u)\right),\quad u\in\Omega. \tag{3-4}$$

Area resampling maps $P_i$ to $\Omega_F$, producing $q_i$. A small constant $\varepsilon_g>0$ gives every location a positive weight. Normalizing these weights yields a weighted spatial average for each channel.
$$\begin{aligned} q_i &= \operatorname{Resize}_{\Omega_F}^{\mathrm{area}}(P_i),\\ w_i(v) &= q_i(v)+\varepsilon_g,\qquad v\in\Omega_F,\\ r_{ik} &= \frac{\sum_{v\in\Omega_F}w_i(v)F_{ik}(v)} {\sum_{v\in\Omega_F}w_i(v)},\qquad k=1,\ldots,C_F. \end{aligned} \tag{3-5}$$

The MLP $h_{\mathrm{cls}}$ produces two logits $z_{i0}$ and $z_{i1}$. The malignancy score $p_i$ is the softmax probability for class $1$.
$$\begin{aligned} (z_{i0},z_{i1}) &= h_{\mathrm{cls}}(r_i),\\ \pi_{ic} &= \frac{\exp(z_{ic})}{\exp(z_{i0})+\exp(z_{i1})}, \qquad c\in\{0,1\},\qquad p_i=\pi_{i1}. \end{aligned} \tag{3-6}$$

Uniform weights recover global average pooling. Holding $F_i$ fixed, differentiation of the normalized weighted average gives
$$\frac{\partial r_{ik}}{\partial q_i(v)} =\frac{F_{ik}(v)-r_{ik}}{\sum_{v'\in\Omega_F}w_i(v')}. \tag{3-7}$$

Increasing the weight of a location therefore shifts the pooled vector towards that location’s feature vector. The proposed head uses the soft predicted mask during both training and inference. The mask path remains differentiable, so classification loss can update the segmentation branch through $q_i$, while the segmentation loss directly supervises $P_i$.

**Multi-task composite loss.** Let $\mathcal B$ be a training mini-batch and $n_{\mathcal B}=|\mathcal B|$. The soft Dice loss averages per-image overlap and uses $\varepsilon_d>0$ for numerical stability.
$$\mathcal L_{\mathrm{Dice}} =\frac{1}{n_{\mathcal B}}\sum_{i\in\mathcal B} \left(1- \frac{2\sum_{u\in\Omega}P_i(u)M_i(u)+\varepsilon_d} {\sum_{u\in\Omega}P_i(u)+\sum_{u\in\Omega}M_i(u)+\varepsilon_d} \right). \tag{3-8}$$

Pixelwise binary cross-entropy supplies supervision at each location. Its numerically stable logit form is
$$\mathcal L_{\mathrm{BCE}} =\frac{1}{n_{\mathcal B}|\Omega|} \sum_{i\in\mathcal B}\sum_{u\in\Omega} \left[\operatorname{softplus}\!\left(Z_i(u)\right)-M_i(u)Z_i(u)\right], \qquad \operatorname{softplus}(a)=\log(1+e^a). \tag{3-9}$$

For classification, focal loss downweights examples that already have high probability for their reference class [Lin 2018]. Let $n_c^{\mathrm{tr}}$ be the number of training images in class $c$ for the current fit. Use $\gamma=2$ and normalized inverse-frequency weights $\alpha_c$ computed from those training images.
$$\begin{aligned} \alpha_c &=\frac{n_{1-c}^{\mathrm{tr}}}{n_0^{\mathrm{tr}}+n_1^{\mathrm{tr}}},\\ \mathcal L_{\mathrm{Focal}} &=-\frac{1}{n_{\mathcal B}}\sum_{i\in\mathcal B} \alpha_{y_i}(1-\pi_{i,y_i})^\gamma\log \pi_{i,y_i}. \end{aligned} \tag{3-10}$$

The total loss uses $\eta$ to balance the two segmentation terms and $\lambda_{\mathrm{seg}},\lambda_{\mathrm{cls}}$ to balance the tasks.
$$\begin{aligned} \mathcal L_{\mathrm{seg}} &=\eta\mathcal L_{\mathrm{Dice}}+(1-\eta)\mathcal L_{\mathrm{BCE}},\\ \mathcal L &=\lambda_{\mathrm{seg}}\mathcal L_{\mathrm{seg}} +\lambda_{\mathrm{cls}}\mathcal L_{\mathrm{Focal}},\\ &\quad 0<\eta<1,\qquad \lambda_{\mathrm{seg}},\lambda_{\mathrm{cls}}\ge 0,\qquad \lambda_{\mathrm{seg}}+\lambda_{\mathrm{cls}}=1. \end{aligned} \tag{3-11}$$

The proposed protocol sets $\eta=0.5$. Within each outer fold, the joint task weights are selected using E3 on an inner BUS-BRA validation split, with the mean of validation Dice and ROC-AUC as the selection criterion. The resulting weights are held fixed across E3–E6 for that fold. Single-task controls assign weight $1$ to their active task.

#### 3.2.2 Overview of Model Architecture
The U-Net encoder produces the bottleneck $F_i$ and skip tensors $S_{i\ell}$. Starting at $D_{i,L+1}=F_i$, each decoder block upsamples the coarser decoder tensor to the corresponding skip resolution and processes their concatenation.
$$D_{i\ell}=\operatorname{Dec}_{\ell}\!\left( \left[\operatorname{Up}_{\Omega_\ell}(D_{i,\ell+1}),\widetilde S_{i\ell}\right] \right), \qquad \ell=L,\ldots,1. \tag{3-12}$$

The decoder produces $P_i$ through (3-4). The classification head uses $P_i$ to pool $F_i$ through (3-5) and (3-6). The ablation study will hold the encoder family fixed. The proposed default is ResNet-34. *(See Figure 3-1)*

#### 3.2.3 Dataset and Data Processing
**BUS-BRA.** The primary dataset provides breast ultrasound images, reference lesion masks, pathology labels, and published five-fold partitions [Gómez-Flores 2023]. The study will use these partitions after verifying that all images from each patient belong to one outer fold. If that check fails, the study will create and document a patient-grouped, class-stratified split. Each outer fold is held out for evaluation. Checkpoint selection and hyperparameter tuning use patient-disjoint validation data drawn from the other four folds.

**BUSI.** External evaluation will use benign and malignant images with valid lesion masks [Al-Dhabyani 2020]. The normal category falls outside the binary lesion-classification task. The study will audit duplicates and image–mask pairing, combine multiple valid lesion masks for the same image by pixelwise union, and report the final eligible counts. Each frozen BUS-BRA fold model will be evaluated on the same BUSI cohort using the preprocessing, thresholds, and explanation settings fixed on BUS-BRA.

Images and masks will be aligned on the common grid $\Omega$. Images will use bilinear interpolation and masks will use nearest-neighbor interpolation. Spatial augmentation will be applied jointly to each training image and its mask. Segmentation and explanation metrics will be averaged over images. Classification metrics will be computed from image-level scores within each held-out fold. The report will give the mean and standard deviation across BUS-BRA folds and describe BUSI variability across the five models evaluated on the shared external cohort.

#### 3.2.4 Evaluation Metrics
**Segmentation.** At the fixed segmentation threshold $\tau_{\mathrm{seg}}=0.5$, define the reference and predicted foreground sets as
$$G_i=\{u\in\Omega:M_i(u)=1\},\qquad \widehat G_i=\{u\in\Omega:P_i(u)\ge\tau_{\mathrm{seg}}\}. \tag{3-13}$$
Let $TP_i^{\mathrm{seg}}=|G_i\cap\widehat G_i|$, $FP_i^{\mathrm{seg}}=|\widehat G_i\setminus G_i|$, $FN_i^{\mathrm{seg}}=|G_i\setminus\widehat G_i|$, and $TN_i^{\mathrm{seg}}=|\Omega\setminus(G_i\cup\widehat G_i)|$. Dice and intersection over union (IoU) quantify region overlap.
$$\mathrm{Dice}_i=\frac{2|G_i\cap\widehat G_i|}{|G_i|+|\widehat G_i|}, \qquad \mathrm{IoU}_i=\frac{|G_i\cap\widehat G_i|}{|G_i\cup\widehat G_i|}. \tag{3-14}$$
$$\begin{aligned} \mathrm{Precision}^{\mathrm{seg}}_i &=\frac{TP_i^{\mathrm{seg}}}{TP_i^{\mathrm{seg}}+FP_i^{\mathrm{seg}}},& \mathrm{Recall}^{\mathrm{seg}}_i &=\frac{TP_i^{\mathrm{seg}}}{TP_i^{\mathrm{seg}}+FN_i^{\mathrm{seg}}},\\ \mathrm{Specificity}^{\mathrm{seg}}_i &=\frac{TN_i^{\mathrm{seg}}}{TN_i^{\mathrm{seg}}+FP_i^{\mathrm{seg}}}. \end{aligned} \tag{3-15}$$

Let $\partial G$ denote the foreground boundary pixels under four-neighbor connectivity, and let $d(u,B)=\min_{v\in B}\|u-v\|_2$. The 95th-percentile Hausdorff distance takes the larger of the two directed boundary-distance quantiles.
$$\mathrm{HD95}_i= \max\!\left\{ Q_{0.95}\!\left(\{d(u,\partial G_i):u\in\partial\widehat G_i\}\right), Q_{0.95}\!\left(\{d(u,\partial\widehat G_i):u\in\partial G_i\}\right) \right\}. \tag{3-16}$$
Here $Q_{0.95}$ is the empirical 95th percentile over the collection of distances, retaining repeated values. HD95 is measured in pixels on $\Omega$. For a missed lesion with an empty prediction, Dice, IoU, precision, and recall are scored as zero, and HD95 is assigned the grid diagonal as a fixed penalty. The report will also give the number of empty predictions.

**Classification.** Malignancy is the positive class. The fixed operating threshold $\tau_{\mathrm{cls}}=0.5$ gives
$$\widehat y_i=\mathbf 1[p_i\ge\tau_{\mathrm{cls}}]. \tag{3-17}$$
Let $TP,FP,FN,TN$ be the image-level counts obtained from $(y_i,\widehat y_i)$ on the evaluation set.
$$\begin{aligned} \mathrm{Accuracy}&=\frac{TP+TN}{TP+FP+FN+TN},& \mathrm{Sensitivity}&=\frac{TP}{TP+FN},\\ \mathrm{Specificity}&=\frac{TN}{TN+FP},& \mathrm{Precision}&=\frac{TP}{TP+FP},\\ \mathrm{F1}&=\frac{2TP}{2TP+FP+FN},& \mathrm{Balanced\ Accuracy} &=\frac{\mathrm{Sensitivity}+\mathrm{Specificity}}{2}. \end{aligned} \tag{3-18}$$
Precision is scored as zero if the model makes no positive predictions. For threshold-independent evaluation, let $\mathcal I_+$ and $\mathcal I_-$ be the malignant and benign image sets. ROC-AUC is the probability that a randomly selected malignant image ranks above a benign image, with half credit for a tie.
$$\mathrm{ROC\!-\!AUC} =\frac{ \sum_{i\in\mathcal I_+}\sum_{j\in\mathcal I_-} \left(\mathbf 1[p_i>p_j]+\tfrac12\mathbf 1[p_i=p_j]\right) }{|\mathcal I_+||\mathcal I_-|}. \tag{3-19}$$
Average precision (AP) summarizes the precision–recall curve. Index the distinct score thresholds in descending order by $j=1,\ldots,J$, group tied scores at each threshold, and set $\mathrm{Recall}_0=0$.
$$\mathrm{AP} =\sum_{j=1}^{J} (\mathrm{Recall}_j-\mathrm{Recall}_{j-1})\,\mathrm{Precision}_j. \tag{3-20}$$

**Dual-level Grad-CAM.** Classification Grad-CAM targets the predicted-class logit at the shared, pre-gating bottleneck $V_i^{(\mathrm{cls})}=F_i$. Segmentation Grad-CAM targets the mean foreground logit over a fixed region $R_i$ at the penultimate decoder tensor $V_i^{(\mathrm{seg})}=D_{i2}$. Set $R_i=\widehat G_i$ when the prediction is nonempty. Otherwise, use the single pixel of maximum $P_i$, with ties broken in raster order. Fix $R_i$ and $\widehat y_i$ from the original forward pass before computing gradients or perturbing the input [Selvaraju 2019].
$$s_i^{(\mathrm{cls})}=z_{i,\widehat y_i}, \qquad s_i^{(\mathrm{seg})} =\frac{1}{|R_i|}\sum_{u\in R_i}Z_i(u). \tag{3-21}$$
For task $t\in\{\mathrm{seg},\mathrm{cls}\}$, let $\Omega_t$ be the spatial grid of $V_i^{(t)}$. Grad-CAM spatially averages the target gradients for each channel, takes a rectified weighted sum of the feature maps, and upsamples it to $\Omega$.
$$\begin{aligned} \beta_{ik}^{(t)} &=\frac{1}{|\Omega_t|}\sum_{v\in\Omega_t} \frac{\partial s_i^{(t)}}{\partial V_{ik}^{(t)}(v)},\\ C_i^{(t)} &=\operatorname{Up}_{\Omega}\!\left( \operatorname{ReLU}\!\left(\sum_k\beta_{ik}^{(t)}V_{ik}^{(t)}\right) \right). \end{aligned} \tag{3-22}$$

**Explanation localization.** The mask-based Energy-based Pointing Game (EPG) measures the fraction of positive CAM energy inside $G_i$. CAM-IoU measures overlap after thresholding at $\tau_{\mathrm{CAM}}=0.5$ of the per-image CAM maximum. The reference mask enters both metrics only during scoring.
$$B_i^{(t)} =\left\{u\in\Omega: C_i^{(t)}(u)>0,\quad C_i^{(t)}(u)\ge\tau_{\mathrm{CAM}}\max_{v\in\Omega}C_i^{(t)}(v) \right\}. \tag{3-23}$$
$$\begin{aligned} \mathrm{EPG}_i^{(t)} &= \begin{cases} \displaystyle \frac{\sum_{u\in G_i} C_i^{(t)}(u)} {\sum_{u\in\Omega} C_i^{(t)}(u)},& \displaystyle\sum_{u\in\Omega} C_i^{(t)}(u)>0,\\[6pt] 0,&\text{otherwise}, \end{cases}\\ \mathrm{CAM\!-\!IoU}_i^{(t)} &=\frac{|B_i^{(t)}\cap G_i|}{|B_i^{(t)}\cup G_i|}. \end{aligned} \tag{3-24}$$
Both scores are higher for better localization. A positive uniform heatmap has EPG equal to the lesion area fraction $|G_i|/|\Omega|$. Report this baseline and the frequency of all-zero heatmaps alongside the observed scores.

**Explanation faithfulness.** Deletion and insertion measure how the model’s output responds when pixels ranked highly by Grad-CAM are removed or restored. Let $X_i^{\mathrm{blur}}$ be a Gaussian-blurred baseline with the same blur setting for all models. Let $T_{ij}^{(t)}$ be a binary mask selecting the highest-ranked pixels of the original CAM at step $j=0,\ldots,K$. Use $K=20$ equal-fraction steps and a fixed tie-breaking order. Write $r_{ij}^{(t)}$ for the actual selected fraction of pixels.
$$\begin{aligned} X_{ij}^{(t,\mathrm{del})} &=(1-T_{ij}^{(t)})\odot X_i+T_{ij}^{(t)}\odot X_i^{\mathrm{blur}},\\ X_{ij}^{(t,\mathrm{ins})} &=T_{ij}^{(t)}\odot X_i+(1-T_{ij}^{(t)})\odot X_i^{\mathrm{blur}}. \end{aligned} \tag{3-25}$$
Run the full model on each perturbed image, including recomputing the predicted mask used by the classification head. Let $f_{ij}^{(t,a)}$ denote the resulting probability for the original predicted class when $t=\mathrm{cls}$, or the mean lesion probability over the original $R_i$ when $t=\mathrm{seg}$. For $a\in\{\mathrm{del},\mathrm{ins}\}$, integrate the resulting curve by the trapezoidal rule.
$$\mathrm{AUC}_{i}^{(t,a)} =\sum_{j=1}^{K} \left(r_{ij}^{(t)}-r_{i,j-1}^{(t)}\right) \frac{f_{ij}^{(t,a)}+f_{i,j-1}^{(t,a)}}{2}. \tag{3-26}$$
A lower deletion AUC indicates that removing highly ranked pixels causes a faster decline in the target score. A higher insertion AUC indicates that restoring them recovers the score faster. Compare both with random pixel rankings on the same images and blur baseline. EPG and CAM-IoU quantify agreement with the annotation, while deletion and insertion quantify model response under the specified perturbation.

#### 3.2.5 Ablation Study Design
Table 3-1. Ablation study design
| Experiment | Configuration | Scientific Purpose |
| :--- | :--- | :--- |
| E1 | Segmentation-only U-Net with standard skips. Dice + BCE loss. | Establish the segmentation baseline and measure the effect of joint training by comparing with E3. |
| E2 | Classification-only encoder with global average pooling and the same MLP. Focal loss. | Establish the classification baseline and measure the effect of joint training by comparing with E3. |
| E3 | Joint model with standard skips and global average pooling. Composite loss. | Provide the common multi-task baseline for both architectural changes. |
| E4 | E3 with SCAF on the skip connections. | Estimate the effect of SCAF under standard pooling, especially on segmentation Dice and HD95. Compare E4 with E3. |
| E5 | E3 with predicted-mask-guided pooling. | Estimate the effect of mask guidance under standard skips on classification performance and explanation metrics. Compare E5 with E3. |
| E6 | Full joint model with SCAF and predicted-mask-guided pooling. | Estimate the incremental contribution of SCAF by comparing with E5, and the incremental contribution of mask guidance by comparing with E4. |

E3–E6 form a $2\times 2$ factorial comparison. For any metric measured on the same evaluation cases in all four rows, let $m_k$ be its value in experiment $\mathrm{E}k$. The interaction contrast is
$$\Delta_{\mathrm{int}}=(m_6-m_5)-(m_4-m_3). \tag{3-27}$$
Compute the contrast within each fold. Use the same partitions, encoder initialization, preprocessing, augmentation protocol, optimization budget, and evaluation settings across rows. Apply Grad-CAM and its evaluation wherever the corresponding task head is present.

### 3.3 Technology
The proposed implementation will use Python and PyTorch for training, gradient extraction, and evaluation. The final report will record the software versions and compute hardware used for the experiments.

### 3.4 Project Version Management Plan
Source code and experiment configurations will be versioned in Git. Each reported result will identify the code revision, dataset release, fold assignments, random seed, and model checkpoint used to produce it.

### 3.5 Summary
The protocol will measure the individual and combined effects of SCAF and mask-guided pooling on lesion segmentation and malignancy classification. BUSI will test cross-dataset generalization, and the explanation evaluation will quantify both lesion localization and model response to perturbation.
