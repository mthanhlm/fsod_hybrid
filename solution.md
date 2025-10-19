FEW-SHOT OBJECT DETECTION FOR AERIAL IMAGES: A HYBRID APPROACH


1. INTRODUCTION

Object detection in aerial and satellite imagery is critical for applications including urban planning, disaster response, and environmental monitoring. However, traditional deep learning approaches require thousands of labeled examples per class [1], which is prohibitively expensive for aerial imagery. Few-shot object detection (FSOD) addresses this by enabling models to detect novel classes with only 5-30 labeled examples [2].

Aerial imagery presents unique challenges: (1) extreme scale variation as objects range from 10 to 200+ pixels, (2) small objects with limited texture, (3) highly cluttered backgrounds with complex patterns, and (4) significant domain gap between pretrained models on natural images and top-down aerial views [3]. These challenges necessitate a solution that learns effectively from few examples while handling multi-scale objects and complex backgrounds.

This work proposes a hybrid approach combining meta-learning and transfer learning. I leverage pretrained backbone and Region Proposal Network (RPN) from Faster R-CNN for localization, while employing Prototypical Networks for few-shot classification. Key innovations include explicit background modeling through a learned prototype and progressive backbone fine-tuning to bridge the domain gap between natural and aerial images.


2. BACKGROUND

2.1 Meta-Learning for Few-Shot Learning

Meta-learning trains models to quickly adapt to new tasks using limited data by learning transferable representations across tasks [4]. The episodic training paradigm is central: during training, episodes consist of a support set (K examples from N classes) and query set (unlabeled examples from the same classes). The model learns to predict query labels based solely on the support set, directly mimicking few-shot testing [5].

Prototypical Networks [6] learn a metric space where classification is performed by computing distances to class prototypes. For class k, the prototype is the mean of embedded support examples: c_k = (1/|S_k|) * sum(f_θ(x_i)). Classification uses softmax over similarities between query embeddings and prototypes. This approach works for few-shot scenarios because it learns a general-purpose embedding function across many classes during meta-training, requiring only prototype computation (simple averaging) for novel classes at test time.

For aerial FSOD, meta-learning offers rapid generalization to new classes and class-agnostic feature learning. However, it faces challenges: (1) requires large diverse base classes for effective episodic training, (2) struggles with extreme scale variations, and (3) difficulty learning from small objects with limited spatial information.

2.2 Transfer Learning from Pretrained Detectors

Transfer learning leverages models pretrained on large datasets (ImageNet, COCO) as feature extractors for tasks with limited data [7]. Faster R-CNN [8] with ResNet-50 [9] backbone and Feature Pyramid Network (FPN) [10] provides strong pretrained features. FPN creates multi-scale representations by combining high-resolution spatial features with semantically-rich high-level features, crucial for detecting objects at varying scales.

The hierarchical nature of CNNs enables effective transfer: lower layers learn generic features (edges, textures) that transfer well across domains, while higher layers learn task-specific features benefiting from adaptation [11]. For aerial FSOD, transfer learning provides strong generic features, high-quality region proposals through pretrained RPN, and multi-scale representations via FPN.

However, limitations exist: (1) significant domain gap between natural ground-level images and aerial top-down views, (2) pretrained features optimized for large textured objects rather than small texture-less aerial objects, and (3) orientation preferences from natural images inappropriate for aerial imagery where objects have arbitrary orientations.


3. PROPOSED SOLUTION

3.1 Overall Architecture

The solution decouples localization and classification into two stages, leveraging the optimal learning paradigm for each:

Stage 1 - Region Proposal Generation: Pretrained backbone (ResNet-50 + FPN) and RPN generate class-agnostic object proposals at multiple scales, leveraging transfer learning for localization.

Stage 2 - Prototype-based Classification: ROI features are projected into a learned embedding space and classified by computing cosine similarity to class prototypes from the support set, employing meta-learning for few-shot classification.

This design exploits that localization relies on low-level features (edges, contrast) that transfer well, while classification requires learning from few examples where metric learning excels.

3.2 Feature Extraction with Backbone and RPN

The FeatureExtractor module extracts components from pretrained Faster R-CNN: (1) ResNet-50 + FPN backbone for multi-scale features, (2) RPN for class-agnostic proposals, (3) ROI pooling for extracting fixed-size features from proposals, and (4) box head (two fully-connected layers) producing 1024-d object features. Critically, I do NOT use the original Faster R-CNN classification head; instead, I add a custom projection head for metric learning.

The FPN architecture is essential for aerial imagery where objects span vastly different scales. It combines bottom-up feature extraction with top-down semantic enrichment and lateral connections, ensuring large objects are detected at coarse feature maps (large receptive fields) while small objects are detected at fine-resolution maps (high spatial precision).

The pretrained RPN works well for aerial imagery despite domain gap because it performs class-agnostic objectness prediction ("is there something here?") rather than semantic classification. This relies on low-level features (contrast, edges) that transfer well across domains.

3.3 Metric Learning with Prototypical Networks

After the box head produces 1024-d ROI features, a custom projection head transforms them into a 128-d embedding space. The projection head architecture:
- Linear(1024→512) → BatchNorm → ReLU → Dropout(0.3) → Linear(512→128) → BatchNorm → L2 Normalize

This architecture reduces dimensionality through a bottleneck forcing compact representations, uses batch normalization for training stability, applies dropout for regularization against overfitting to base classes, and L2-normalizes embeddings so classification depends on angular distance rather than magnitude.

The PrototypicalNetwork module orchestrates few-shot classification. For each class in the support set, I compute prototypes as the mean of all support embeddings, then normalize to unit length. During inference, query proposals are classified by computing cosine similarity to all prototypes, converted to probabilities via temperature-scaled softmax: p(y=k|x) = exp(sim(x,c_k)/τ) / sum_k' exp(sim(x,c_k')/τ). Low temperature (τ=0.1) produces sharp predictions, beneficial for decisive classification in cluttered aerial scenes.

This approach works for few-shot scenarios because the embedding function learns "how to compare" across many base classes during meta-training. For novel classes, I only compute prototype locations through averaging—no gradient updates needed.

3.4 Background Class Handling

Aerial scenes contain highly complex backgrounds where standard few-shot methods produce high false positive rates. I address this through a learned background prototype: a trainable 128-d parameter initialized with small random values (normal distribution, mean=0, std=0.01). During episodic training with both foreground and background examples, cross-entropy loss positions this prototype to have high similarity with background embeddings and low similarity with foreground embeddings.

To train the background prototype effectively, I employ hard negative mining: for each ground truth box, I generate spatially jittered versions (±15% shifts and scale changes). Jittered boxes with low overlap (IoU < 0.5) are labeled as background. These hard negatives contain visual features similar to actual objects (partial objects, nearby roads), forcing the model to learn fine-grained distinctions crucial for cluttered aerial scenes [12].

During inference, proposals are classified as background if background prototype has highest similarity or if maximum foreground similarity falls below threshold. This explicit background modeling addresses a critical limitation where models without it must force-choose among foreground classes for background regions.

3.5 Progressive Backbone Fine-Tuning

To bridge the domain gap while avoiding overfitting, I employ two-phase training:

Phase 1 (Epochs 1-5): Frozen backbone, RPN, and box head with pretrained weights. Only the projection head (0.7M parameters) and background prototype (128 parameters) are trainable. This allows metric learning components to adapt to fixed pretrained features without the instability of simultaneously changing features. The model learns how to project pretrained features into an effective metric space.

Phase 2 (Epochs 6+): Unfreeze all components but apply differential learning rates:
- Backbone, RPN, box head: 0.1× base LR (e.g., 0.0001)  
- Projection head, background prototype: 1.0× base LR (e.g., 0.001)

This strategy preserves pretrained knowledge (25+ million parameters of generic visual features) through low learning rates while allowing domain adaptation. The backbone gradually adjusts to aerial characteristics: emphasizing shape over texture, handling smaller objects, and adapting to aerial image statistics. These adaptations occur slowly, guided by the already-learned metric space from Phase 1, preventing catastrophic forgetting [13].

3.6 Training Protocol

Episodic meta-training simulates few-shot scenarios. Each episode: (1) samples N classes from base classes, (2) samples K images per class for support and Q images for query, (3) extracts bounding boxes for all N classes, and (4) generates hard negatives through jittering for query images. The forward pass computes class prototypes from support embeddings, classifies query embeddings via cosine similarity, and applies cross-entropy loss. Gradient clipping (max norm=1.0) ensures stability, and Adam optimizer with step decay learning rate schedule enables effective meta-learning [14].

This episodic training directly optimizes for few-shot generalization by forcing the model to learn a general-purpose similarity metric rather than class-specific features. Random sampling of different N-way K-shot tasks ensures the embedding function generalizes to novel classes.

3.7 Why This Solution is Feasible

The hybrid approach succeeds by leveraging complementary strengths:

Transfer learning provides: robust low/mid-level features transferring across domains, high-quality proposals through pretrained RPN, and multi-scale representations via FPN. However, it struggles with domain gap in semantic features and learning new classes with few examples.

Meta-learning provides: explicit few-shot optimization, flexible classification without class-specific parameters, and immediate novel class inference. However, it struggles with localization on limited data and handling extreme scale variations.

By using transfer learning for localization (where pretrained low-level features excel) and meta-learning for classification (where metric learning naturally handles few-shot scenarios), I exploit each approach where it excels while mitigating weaknesses.

For aerial imagery specifically: FPN and configured anchors handle scale variation, explicit background modeling with hard negatives addresses cluttered scenes, progressive fine-tuning bridges domain gap while preserving generic features, and the metric learning embedding learns scale-invariant representations through episodic training.

Practical feasibility: Only 5-30 examples per novel class needed, frozen backbone phase reduces memory and computation, prototype computation requires single forward pass per support image, no test-time optimization needed, and existing aerial datasets (DOTA with 15 classes [15], DIOR with 20 classes [16], xView with 60 classes [17]) provide sufficient base classes for meta-training.

Limitations exist: requires 10-20+ diverse base classes for effective meta-training, performance bounded by RPN proposal quality (very small objects <10 pixels may not be proposed), classification quality depends on support set quality, and cross-dataset generalization (satellite to drone imagery) may require adaptation. Despite these, the hybrid approach represents a practical solution for few-shot aerial object detection enabling deployment where traditional fully-supervised methods are infeasible.


4. REFERENCES

[1] Deng, J., Dong, W., Socher, R., Li, L. J., Li, K., and Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. Proceedings of CVPR, pp. 248-255.

[2] Wang, Y. X., Ramanan, D., and Hebert, M. (2019). Meta-learning to detect rare objects. Proceedings of ICCV, pp. 9925-9934.

[3] Xia, G. S., et al. (2018). DOTA: A large-scale dataset for object detection in aerial images. Proceedings of CVPR, pp. 3974-3983.

[4] Finn, C., Abbeel, P., and Levine, S. (2017). Model-agnostic meta-learning for fast adaptation of deep networks. Proceedings of ICML, pp. 1126-1135.

[5] Vinyals, O., Blundell, C., Lillicrap, T., and Wierstra, D. (2016). Matching networks for one shot learning. Advances in Neural Information Processing Systems, pp. 3630-3638.

[6] Snell, J., Swersky, K., and Zemel, R. (2017). Prototypical networks for few-shot learning. Advances in Neural Information Processing Systems, pp. 4077-4087.

[7] Pan, S. J., and Yang, Q. (2010). A survey on transfer learning. IEEE Transactions on Knowledge and Data Engineering, 22(10), 1345-1359.

[8] Ren, S., He, K., Girshick, R., and Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. Advances in Neural Information Processing Systems, pp. 91-99.

[9] He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. Proceedings of CVPR, pp. 770-778.

[10] Lin, T. Y., Dollár, P., Girshick, R., He, K., Hariharan, B., and Belongie, S. (2017). Feature pyramid networks for object detection. Proceedings of CVPR, pp. 2117-2125.

[11] Yosinski, J., Clune, J., Bengio, Y., and Lipson, H. (2014). How transferable are features in deep neural networks? Advances in Neural Information Processing Systems, pp. 3320-3328.

[12] Shrivastava, A., Gupta, A., and Girshick, R. (2016). Training region-based object detectors with online hard example mining. Proceedings of CVPR, pp. 761-769.

[13] Azizpour, H., Razavian, A. S., Sullivan, J., Maki, A., and Carlsson, S. (2016). Factors of transferability for a generic ConvNet representation. IEEE Transactions on Pattern Analysis and Machine Intelligence, 38(9), 1790-1802.

[14] Kingma, D. P., and Ba, J. (2015). Adam: A method for stochastic optimization. International Conference on Learning Representations.

[15] Xia, G. S., et al. (2018). DOTA: A large-scale dataset for object detection in aerial images. Proceedings of CVPR, pp. 3974-3983.

[16] Li, K., Wan, G., Cheng, G., Meng, L., and Han, J. (2020). Object detection in optical remote sensing images: A survey and a new benchmark. ISPRS Journal of Photogrammetry and Remote Sensing, 159, 296-307.

[17] Lam, D., et al. (2018). xView: Objects in context in overhead imagery. arXiv preprint arXiv:1802.07856.

[18] Yan, X., Chen, Z., Xu, A., Wang, X., Liang, X., and Lin, L. (2019). Meta R-CNN: Towards general solver for instance-level low-shot learning. Proceedings of ICCV, pp. 9577-9586.

[19] Wang, X., Huang, T. E., Darrell, T., Gonzalez, J. E., and Yu, F. (2020). Frustratingly simple few-shot object detection. Proceedings of ICML, pp. 9919-9928.

[20] Cheng, G., and Han, J. (2016). A survey on object detection in optical remote sensing images. ISPRS Journal of Photogrammetry and Remote Sensing, 117, 11-28.
