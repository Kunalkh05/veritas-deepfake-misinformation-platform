# Research screening notes

These are supplied leads, not a fresh peer-review audit. Verify primary texts before use. See sources.json for URLs and access status.

**S01 · FaceForensics: A Large-scale Video Dataset for Forgery Detection in Human Faces**  
 FaceForensics uses more than 1,000 videos to study face editing under compression. Use it to define a compression test and keep all frames from one source video in the same split. FaceForensics++ is a later, distinct study.

**S02 · Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics**  
 Celeb-DF contains 5,639 synthesized celebrity videos. Its improved face swaps make a useful external test after training on a different source. Celebrity footage alone cannot establish reliability on everyday phone videos.

**S03 · The DeepFake Detection Challenge (DFDC) Dataset**  
 The DFDC authors collected more than 100,000 clips from 3,426 consenting actors. Use actor-disjoint splits and report how often face detection fails. Keep the full dataset separate from the smaller preview release.

**S04 · DeeperForensics-1.0: A Large-Scale Dataset for Real-World Face Forgery Detection**  
 DeeperForensics introduces 60,000 videos with varied distortions and a hidden test set. Compare the same clips before and after compression to isolate the effect of degradation on predictions.

**S05 · WildDeepfake: A Challenging Real-World Dataset for Deepfake Detection**  
 WildDeepfake collects 7,314 face sequences from 707 internet videos. Several sequences may come from the same video. Count independent videos when estimating uncertainty so that long clips do not dominate.

**S06 · ForgeryNet: A Versatile Benchmark for Comprehensive Forgery Analysis**  
 ForgeryNet labels spatial regions and manipulated time intervals as well as whole items. Evaluate a highlighted region or timestamp against annotations before presenting it as evidence of manipulation.

**S07 · DF40: Toward Next-Generation Deepfake Detection**  
 DF40 spans 40 forgery techniques and multiple evaluation protocols. Hold out entire manipulation families to measure transfer. Report results for edited faces separately from fully generated images.

**S08 · DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection**  
 DeepfakeBench compares 15 detectors across nine datasets under common protocols. Adopt one face-cropping procedure, frame budget and scoring rule before comparing two model architectures.

**S09 · Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024**  
 Deepfake-Eval-2024 draws media from 88 sites across 52 languages. Its authors report a sharp AUC decline for open models versus older benchmarks. Reserve a separate real-world sample to quantify that gap locally.

**S10 · Celeb-DF++: A Large-scale Challenging Video DeepFake Benchmark for Generalizable Forensics**  
 Celeb-DF++ covers 22 methods across face swaps, reenactment and talking faces. Evaluate each category individually. A model that handles swaps may miss a manipulated mouth on an otherwise unchanged face.

**S11 · A Large-scale Universal Evaluation Benchmark For Face Forgery Detection**  
 DeepFaceGen covers facial images and videos and evaluates transfer across synthesis techniques. Check a detector on both full synthesis and local edits. The ACM record has a different lead author from the supplied arXiv version.

**S12 · Towards Real-World Deepfake Detection: A Diverse In-the-wild Dataset of Forgery Faces**  
 RedFace uses commercial generation services to approximate the variety of online tools. Hold out one service and record when the files were produced. Service output can change as models are updated.

**S13 · Face X-ray for More General Face Forgery Detection**  
 Face X-ray estimates the boundary where an altered face blends into its background. Compare it on boundary-based edits and fully generated faces, which may contain no such boundary.

**S14 · Detecting Deepfakes with Self-Blended Images**  
 Self-blended images simulate subtle boundary and statistical artifacts using a single authentic image. Split identities before synthesizing training examples to prevent near-duplicates entering the test set.

**S15 · GM-DF: Generalized Multi-Scenario Deepfake Detection**  
 GM-DF reports that directly pooling datasets can hurt detection when recording conditions differ. Compare single-source, pooled and domain-aware training with identical held-out sources.

**S16 · WMamba: Wavelet-based Mamba for Face Forgery Detection**  
 WMamba uses wavelet features to capture fine facial contours. Test whether its advantage survives resizing and compression, which can remove the details the method depends on.

**S17 · MAVOS-DD: Multilingual Audio-Video Open-Set Deepfake Detection Benchmark**  
 MAVOS-DD holds out languages and generators across eight languages. Vary one factor at a time to diagnose errors. The arXiv record reports IEEE Big Data 2026 acceptance. Confirm the proceedings before citing a final edition.

**S18 · Mega-MMDF and DeepfakeBench-MM: Benchmarking Multimodal Deepfake Detection Across Diverse Forgery Pipelines**  
 Mega-MMDF and DeepfakeBench-MM cover 22 forgery pipelines, including joint audio and video changes. Test audio-only, visual-only and joint cases separately. This is the revised title of seed 18.

**S19 · GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image**  
 GenImage supports two useful tests, transfer to new generators and robustness to image degradation. Match the real and synthetic files by encoding and resolution so a detector cannot rely on file format alone.

**S20 · Towards Universal Fake Image Detectors That Generalize Across Generative Models**  
 Ojha and colleagues use pretrained visual features with simple classifiers to detect unseen generators. Compare a nearest-neighbor baseline and a linear classifier on the same frozen features before fine-tuning a network.

**S21 · Online Detection of AI-Generated Images**  
 Online Detection orders generators by release date and tests transfer to later ones. Use a chronological split to estimate how a detector might age. Include small inpainted regions as a separate challenge.

**S22 · Towards the Detection of AI-Synthesized Human Face Images**  
 Lu and Ebrahimi study frequency representations for entirely synthesized faces. Compare RGB and frequency features under identical JPEG settings to distinguish generator artifacts from compression artifacts.

**S23 · Diffusion Facial Forgery Detection**  
 DiFF contains over half a million face images from 13 diffusion methods and explores edge-based regularization. Use this as a dedicated test for synthetic faces alongside a general image benchmark.

**S24 · Bi-LORA: A Vision-Language Approach for Synthetic Image Detection**  
 Bi-LORA adapts a vision-language model with low-rank updates to express the image class as text. Measure the benefit against a frozen embedding model and record memory needs and inference time.

**S25 · Any-Resolution AI-Generated Image Detection by Spectral Learning**  
 This spectral method models recurring patterns of real images at multiple resolutions. Evaluate native-size images alongside standardized crops to see which preprocessing steps change the verdict.

**S26 · RealHD: A High-Quality Dataset for Robust Detection of State-of-the-Art AI-Generated Images**  
 RealHD targets high-quality synthetic imagery and diverse prompts. Test high-resolution material separately from social-media copies. Its arXiv posting follows the reported ACM conference year.

**S27 · Diversity Matters: Dataset Diversification and Dual-Branch Network for Generalized AI-Generated Image Detection**  
 Diversity Matters combines varied training data with a dual-branch model. Hold data volume constant while changing source variety, then remove one branch to separate the two effects.

**S28 · The Cat and Mouse Game: The Ongoing Arms Race Between Diffusion Models and Detection Methods**  
 This review examines the changing relationship between diffusion systems and detectors. Use it to organize failure modes and trace technical claims back to original experiments before quoting scores.

**S29 · Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection**  
 Fakeddit offers two-, three- and six-class labels derived through distant supervision. Its fine-grained categories help explore false connections and satire. Audit label quality before treating individual items as verified factual claims.

**S30 · NewsCLIPpings: Automatic Generation of Out-of-Context Multimodal Media**  
 NewsCLIPpings pairs unchanged images and text from different contexts. Compare the same image with a matched caption and a plausible mismatch. Only the context assessment should change.

**S31 · COSMOS: Catching Out-of-Context Misinformation with Self-Supervised Learning**  
 COSMOS grounds two captions in one image to identify conflicting uses. A single uploaded image needs another caption or source for this comparison. The AAAI publication uses a revised title.

**S32 · SNIFFER: Multimodal Large Language Model for Explainable Out-of-Context Misinformation Detection**  
 SNIFFER combines image-text analysis with external evidence to explain contextual misuse. Check whether the explanation identifies the wrong person, place or date and whether each correction has a supporting source.

**S33 · Multimodal Automated Fact-Checking: A Survey**  
 This survey maps automated fact-checking across text, images, audio and video. Use its task distinctions to organize the review and identify which stages need evidence, annotations or human review.

**S34 · Multimodal Fake News Detection**  
 The supplied version reports 87% accuracy for a combined CNN and 78% for text-only BERT on Fakeddit. Both model and modality change. Repeat with a fixed backbone to isolate the contribution of images.

**S35 · Multimodal Fake News Detection: MFND Dataset and Shallow-Deep Multitask Learning**  
 MFND covers 11 manipulation types and includes localization. Decide whether the product needs a document-level warning or a marked phrase and image region. The latter requires location annotations.

**S36 · SpotFake+: A Multimodal Framework for Fake News Detection via Transfer Learning (Student Abstract)**  
 SpotFake+ combines article text and images through transfer learning on FakeNewsNet. Its two-page AAAI student abstract is a baseline lead. Check the available experimental detail before attempting a replication.

**S37 · Event-Radar: Event-driven Multi-View Learning for Multimodal Fake News Detection**  
 Event-Radar examines event-level inconsistency. A person may appear in both the caption and photo but be described as doing something different. Include such examples when assessing context errors.

**S38 · MiRAGeNews: Multimodal Realistic AI-Generated News Detection**  
 MiRAGeNews contains 12,500 genuine and generated image-caption pairs. Holding out both a publisher and a generator can expose reliance on source-specific formatting or generation style.

**S39 · How does fake news use a thumbnail? CLIP-based Multimodal Detection on the Unrepresentative News Image**  
 This CLIP study tests how well thumbnails represent a story. A generic stock photo can be weakly related to a true article. Route low similarity to review instead of automatically rejecting the claim.

**S40 · RAMA: Retrieval-Augmented Multi-Agent Framework for Misinformation Detection in Multimodal Fact-Checking**  
 RAMA generates search queries, aggregates evidence and compares multiple agents. Benchmark a single retrieval pipeline against the ensemble and track whether apparently separate sources repeat one original report.

**S41 · Evidence-Grounded Multimodal Misinformation Detection with Attention-Based GNNs**  
 This graph approach connects captions, images and retrieved context. Compare evidence selection with a simple ranked list. For incorrect verdicts, inspect whether the relevant source was ever retrieved.

**S42 · E-FreeM2: Efficient Training-Free Multi-Scale and Cross-Modal News Verification via MLLMs**  
 E-FreeM2 uses pretrained models and retrieval without task-specific training. Consider it as a baseline when labeled data is scarce. Record the search date and sources so that results can be revisited.

**S43 · Fact or Fake? Assessing the Role of Deepfake Detectors in Multimodal Misinformation Detection**  
 On MMFakeBench and DGM4, Sagar and colleagues report a 0.04–0.08 F1 loss when adding detector predictions to their verifier. Compare independent and combined outputs on paired examples before adopting fusion.

**S44 · What's Left Unsaid? Detecting and Correcting Misleading Omissions in Multimodal News Previews**  
 MM-Misleading compares how readers may interpret a preview and the full article. Extract omitted qualifications and test whether adding them corrects the impression without altering supported facts.

**S45 · Unveiling Fake News with Adversarial Arguments Generated by Multimodal Large Language Models**  
 This study trains a model to judge competing arguments generated about multimodal news. Require independent evidence for each argument. A persuasive generated counterargument can still contain unsupported details.

**S46 · Multimodal Fake News Detection Combining Social Network Features with Images and Text**  
 The model combines article content with comment trees. Compare it with content alone and simulate a newly uploaded post that lacks comments. This determines whether social features are useful at upload time.

**S47 · Multimodal misinformation detection across diverse languages using RAG and LLMs**  
 Harris and colleagues study multilingual retrieval and reasoning, including Urdu. Measure evidence retrieval in the claim language and across languages before attributing errors to the final classifier.

**S48 · Explainable multilingual and multimodal fake-news detection: toward robust and trustworthy AI for combating misinformation**  
 HEMT-Fake combines language, image and relational features and includes Hindi and Marathi. Check whether the data and labels can be obtained, then report results by language and test mixed-language posts separately.

**S49 · “Liar, Liar Pants on Fire”: A New Benchmark Dataset for Fake News Detection**  
 LIAR uses short political statements with graded truthfulness labels and metadata. Compare text alone with metadata and hold out speakers. Prior speaker history may let a model guess without checking the claim.

**S50 · FEVER: a Large-scale Dataset for Fact Extraction and VERification**  
 FEVER contains 185,445 claims paired with Wikipedia-based judgments. Evaluate evidence retrieval separately from supported, refuted and insufficient-evidence decisions. Missing evidence alone cannot establish falsity.

**S51 · MultiFC: A Real-World Multi-Domain Dataset for Evidence-Based Fact Checking of Claims**  
 MultiFC gathers claims from 26 fact-checking sites. Label definitions differ across publishers. Document every mapping to common labels and hold out a publisher to test transfer.

**S52 · Fact or Fiction: Verifying Scientific Claims**  
 SciFact links 1,400 expert-written scientific claims to abstracts and rationale sentences. Use it to test citation precision, including whether a selected sentence actually addresses the claim’s scope.

**S53 · SciFact-Open: Towards open-domain scientific claim verification**  
 SciFact-Open expands the search space beyond a small candidate collection. Compare performance with supplied evidence and retrieved evidence to measure the cost of searching a larger corpus.

**S54 · Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence**  
 VitaminC uses revisions to test sensitivity to small factual changes. Build paired examples that change one date, quantity or name and check whether conclusions change only when the evidence warrants it.

**S55 · X-Fact: A New Benchmark Dataset for Multilingual Fact Checking**  
 X-Fact includes real claims in 25 languages. Separate performance in a new language from performance on a new topic. Report the sample size for each language to make differences interpretable.

**S56 · The Fact Extraction and VERification Over Unstructured and Structured information (FEVEROUS) Shared Task**  
 FEVEROUS requires evidence from text, lists and tables. When verifying a statistic, keep row labels, column headers and units with the value so that a correct number cannot support the wrong assertion.

**S57 · The Automated Verification of Textual Claims (AVeriTeC) Shared Task**  
 The AVeriTeC task rewards a correct verdict only when the evidence also meets its quality criterion. Use joint scoring to expose correct guesses that would otherwise appear reliable.

**S58 · The 2nd Automated Verification of Textual Claims (AVeriTeC) Shared Task: Open-weights, Reproducible and Efficient Systems**  
 The second AVeriTeC task tested open-weight systems under a one-minute budget and a single 23 GB GPU constraint. Measure retrieval and inference separately on your own hardware before promising response times.

**S59 · UnifEE: Unified Evidence Extraction for Fact Verification**  
 UnifEE connects table cells and prose in a shared evidence graph. Evaluate it on claims where one passage identifies the relevant entity and a table provides its numerical value.

**S60 · Enhancing Structured Evidence Extraction for Fact Verification**  
 This study targets missed table evidence on FEVEROUS. Track recall at every step, from document selection through table retrieval to individual cells, to locate the first failure.

**S61 · A Fact Checking and Verification System for FEVEROUS Using a Zero-Shot Learning Approach**  
 The zero-shot FEVEROUS pipeline combines retrieval, question answering and inference. It reports 0.39 label accuracy and a 0.06 FEVEROUS score, illustrating the extra difficulty of providing correct evidence.

**S62 · Where is Your Evidence: Improving Fact-checking by Justification Modeling**  
 The authors add justifications to LIAR claims. Use those explanations as supervision or evaluation references. Providing the fact-checker’s final explanation as input would leak information about the verdict.

**S63 · Multilingual Previously Fact-Checked Claim Retrieval**  
 This study links multilingual posts to previously checked claims across 27 languages. Retrieve candidate fact-checks, then compare entities, dates and quantities before carrying a prior verdict forward.

**S64 · SemEval-2025 Task 7: Multilingual and Crosslingual Fact-Checked Claim Retrieval**  
 SemEval Task 7 benchmarks retrieval within and across languages. Measure the rank of the correct match separately from verdict quality, especially when the available fact-check is in another language.

**S65 · ViClaim: A Multilingual Multilabel Dataset for Automatic Claim Detection in Videos**  
 ViClaim labels sentences in 1,798 English, German and Spanish video transcripts for check-worthiness and opinion. Use it to select claims before verification. Test transcription errors separately for Hindi and Marathi.

**X01 · FaceForensics++: Learning to Detect Manipulated Facial Images**  
 Separate FaceForensics++ from S01. Split by original video.

**X02 · Lips Don't Lie: A Generalisable and Robust Approach To Face Forgery Detection**  
 Test mouth motion under compression and occlusion.

**X03 · CNN-Generated Images Are Surprisingly Easy to Spot... for Now**  
 Hold out a whole generator family.

**X04 · DIRE for Diffusion-Generated Image Detection**  
 Compare reconstruction error, cost and generalization.

**X05 · Detecting and Grounding Multi-Modal Media Manipulation**  
 Separate box and token supervision from whole-image scores.

**X06 · Open-Domain, Content-Based, Multi-Modal Fact-Checking of Out-of-Context Images via Online Resources**  
 Evaluate provenance reconstruction from dated external resources.

**X07 · AVeriTeC: A Dataset for Real-world Claim Verification with Evidence from the Web**  
 Use time-bounded evidence, provenance and answerable subquestions.

**X08 · A Survey on Automated Fact-Checking**  
 Separate evidence retrieval, reasoning and explanation measures.

**X09 · RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors**  
 Stress-test AI authorship separately from truth.

**X10 · DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature**  
 Compare authorship baselines only where logits and compute permit.

**X11 · M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection**  
 Test unseen domains and languages for authorship.

**N01 · M4FC: a Multimodal, Multilingual, Multicultural, Multitask Real-World Fact-Checking Dataset**  
Uses six tasks including fake-image detection, context reconstruction and final verification. On the English-only imbalanced evaluation, raw web evidence helped more than predicted image context. Keep original evidence passages and measure what is lost when a model summarizes them. Report results by language separately.

**N02 · ShortCheck: Checkworthiness Detection of Multilingual Short‐Form Videos**  
Combines speech, screen text, object and deepfake detection with claim checking. Its two video sets measure whether a clip is worth checking. Use as a platform comparison. Check-worthiness scores cannot stand in for accuracy at resolving a claim.

**N03 · Is a Picture Worth a Thousand Words? Adaptive Multimodal Fact-Checking with Visual Evidence Necessity**  
On MOCHEG, adding retrieved images reduced Llama-3.2-V macro-F1 from 0.495 to 0.393. The authors study when visual information is necessary. Test a rule for selecting evidence. Images used as evidence and scores from a forgery detector are different experimental inputs.

**N04 · MMFakeBench: A Mixed-Source Multimodal Misinformation Detection Benchmark for LVLMs**  
Separates problems in the written assertion, visual content and image-text relationship into 12 subcategories. Break out test errors by manipulation type. Pair this benchmark with the earlier S43 study.

**N05 · When Seeing Is Not Believing—A Benchmark for Search-Grounded Video Misinformation Detection**  
The best evaluated system attained 61.43% accuracy on individual points and 43.24% on entire videos across 222 challenging examples. Report performance at the claim and video levels. The benchmark deliberately selects hard cases, so these scores do not estimate everyday prevalence.

**N06 · Detecting and Explaining Fake News Short Videos with Multimodal Content and Real-World Evidence**  
On FakeTT, removing the evidence-based language model lowered macro-F1 from 0.8505 to 0.7493. The architecture also selects frames using changes in on-screen text and visuals. Compare evenly spaced frames with frames chosen at changes in captions or scenes. Hold the number of frames constant.

**N07 · The Automatic Verification of Image-Text Claims (AVerImaTeC) Shared Task**  
This shared task evaluates image-text claims and makes correctness depend on evidence quality. The winning score was 0.5455 under its own metric. Evaluate whether the cited source supports the verdict. Keep the shared-task score distinct from accuracy.

**N08 · COVE: COntext and VEracity prediction for out-of-context images**  
Predicts original image context first, then assesses the proposed caption. Its human study examines whether context can be reused. Cache verified context for recurring images. Re-evaluate the caption each time the media is reposted.

**N09 · “Image, Tell me your story!” Predicting the original meta-context of visual misinformation**  
Introduces 1,676 fact-checked images with question-answer annotations for reconstructing original context. Ask when, where and by whom a picture was made. Leave unknown fields empty instead of generating a plausible story.

**N10 · Similarity over Factuality: Are we Making Progress on Multimodal Out-of-Context Misinformation Detection?**  
The MUSE baseline shows how similarity patterns can lead to strong scores without resolving factual contradictions. Use plausible but incorrect locations and dates to test whether the model merely recognizes matching topics.

**N11 · Support or Refute: Analyzing the Stance of Evidence to Detect Out-of-Context Mis- and Disinformation**  
Models whether evidence supports or contradicts a claim, including named entity relations. Record the stance of each retrieved item. Retain credible contradictory evidence and check names independently.

**N12 · Twitter-COMMs: Detecting Climate, COVID, and Military Multimodal Misinformation**  
Examines miscaptioned posts about climate, COVID-19 and military topics using artificial mismatches and human-created examples. Evaluate real reposts separately from automatically mismatched captions.

**N13 · Multimodal Claim Extraction for Fact-Checking**  
Studies how memes, screenshots and informal language affect extraction of the intended factual assertion. Score claim extraction independently. A verifier can accurately answer the wrong question.

**N14 · Selective Multimodal Retrieval for Automated Verification of Image–Text Claims**  
Uses visual information selectively while relying on text evidence for the final reasoning step in the shared task. Compare a low-cost text retrieval route against an image search route. Log missed sources and response time.

**N15 · REVEAL: Retrieval-Enhanced Verification for Multimodal Fact-Checking**  
Combines sparse and dense retrieval with iterative queries to find evidence that refutes a claim. Measure Recall@5 for contradictory evidence and supported claims separately.

**N16 · VeriTaS: The First Dynamic Benchmark for Multimodal Automated Fact-Checking**  
Introduces a changing benchmark of 25,000 claims across 54 languages and describes quarterly additions. Freeze a dated release for replication and reserve a later release as a test for drift.

**N17 · Not all Fake News is Written: A Dataset and Analysis of Misleading Video Headlines**  
VMH annotates whether headlines accurately represent videos and examines annotators’ explanations for their judgments. Separate headline fit from whether the depicted event occurred. Record disagreements among annotators.

**N18 · COVID-VTS: Fact Extraction and Verification on Short Video Platforms**  
Combines real and automatically constructed short video posts with explanations of cross-media inconsistencies. Test which word or event detail is responsible for a mismatch. Check transfer beyond the original topic.

**N19 · Images and misinformation in political groups: Evidence from WhatsApp in India**  
Old images recirculated with a new context made up roughly 34% of the misinformation images in the sampled political groups around the 2019 Indian election. Include reused real photographs, memes and image edits. Do not generalize the percentage to all Indian WhatsApp traffic.

**N20 · IndicClaimBuster: A Multilingual Claim Verification Dataset**  
About 9,000 claims cover English, Hindi, Bengali and Hindi-English code-mixing. Each claim has one curated and two generated evidence items. Label evidence origin explicitly. Use an independent human-verified evaluation set and include insufficient-evidence examples.

**N21 · Sifting Truth From Spectacle! A Multimodal Hindi Dataset for Misinformation Detection With Emotional Cues and Sentiments**  
The authors pair 6,544 Hindi articles with images and affective annotations. They remove obvious label cues. Compare image and text features with and without emotion features. Tone alone cannot establish a claim’s truth.

**N22 · MMM: An Emotion and Novelty-aware Approach for Multilingual Multimodal Misinformation Detection**  
Combines novelty and emotion with multilingual multimodal inputs and background knowledge. Test whether a breaking but accurate story draws a false alarm because the event is unfamiliar.

**N23 · Claim Matching Beyond English to Scale Global Fact-Checking**  
Uses WhatsApp messages and checked claims in English, Hindi, Bengali, Malayalam and Tamil to study whether a previous fact-check applies. Retrieve candidate debunks, then confirm that time, place and participants match before transferring the verdict.

**N24 · Investigating Language and Retrieval Bias in Multilingual Previously Fact-Checked Claim Detection**  
Shows how repeated high-frequency matches can inflate multilingual retrieval performance. Compare common and rare claims. Report scores per language and per unique claim.

**N25 · D3: Training-Free AI-Generated Video Detection Using Second-Order Features**  
Studies changes in temporal features for detecting generated video without additional training. Compare a short sequence model with per-frame averages. Use full synthetic videos in addition to face swaps.

**N26 · Leveraging Real Talking Faces via Self-Supervision for Robust Forgery Detection**  
Learns facial behavior from unlabeled talking-face videos to generalize beyond familiar forgery techniques. Compare performance before and after compression. Record missing faces as a separate outcome.

**N27 · Self-Supervised Video Forensics by Audio-Visual Anomaly Detection**  
Learns patterns of natural speech and synchronized facial movement from real video. Test dubbed but authentic interviews and delayed sound as controls for false alarms.

**N28 · Implicit Identity Leakage: The Stumbling Block to Improving Deepfake Detection Generalization**  
Analyzes how learning a person’s identity can harm generalization to new subjects. Keep every clip and derivative of one identity in the same data split.

**N29 · A Bias-Free Training Paradigm for More General AI-generated Image Detection**  
Uses semantically aligned examples to reduce shortcuts based on image topic, resolution and file format. Balance JPEG settings and size across labels. Run a file-format-only baseline to expose leakage.

**N30 · FORGE: Forensic Reasoning with Grounded Evidence**  
Links forensic explanations to specific facial regions and evaluates how faithfully the text describes them. Measure whether highlights match real manipulation masks before presenting them as proof.

**N31 · A Browser-based Open Source Assistant for Multimodal Content Verification**  
Combines URL and media input with multiple automated services in a single interface for fact-checkers. Use as prior work on platform integration. Show unavailable modules and uncertainty explicitly.

**N32 · What Improves Multimodal Misinformation Detection? Answers from a Large-Scale Empirical Study**  
Reports more than 3,375 experiments on model and feature choices across three datasets. Compare simple fusion and separate decision rules using the same encoders, splits and preprocessing.

**N33 · D-SECURE: Dual-Source Evidence Combination for Unified Reasoning in Misinformation Detection**  
Combines the DEFAME retrieval pipeline with HAMMER manipulation analysis for uncertain cases. Compare conditional use of forensic analysis against always supplying the detector score. Confirm final publication before treating it as a proceedings paper.

**N34 · MMCFND: Multimodal Multilingual Caption-aware Fake News Detection for Low-resource Indic Languages**  
MMIFND has 28,085 examples across seven Indian languages including Hindi and Marathi. The system uses image captions to check alignment. Check data access and per-language counts before planning a Marathi test. This benchmark is for news classification, not dated evidence retrieval.

**P01 · Detecting and Grounding Semantic-Coordinated Multimodal Manipulations**  
 Investigate retrieval for coordinated manipulations. Distinguish RamDG++ from RamDG.

**P02 · AVoiD-DF: Audio-Visual Joint Learning for Detecting Deepfake**  
 Consider audio-visual disagreement and controls for authentic dubbing.
