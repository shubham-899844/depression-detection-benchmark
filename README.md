# Simple Beats Complex: A Benchmark of Self-Supervised Models for Speech-Based Depression Detection

**Author:** Shubham Thakur, IIT Delhi (jtm242078@iitd.ac.in)

We benchmark **16 configurations** for speech-based depression detection on the DAIC-WOZ corpus (189 clinical interviews), comparing 4 SSL models, 4 fusion strategies, MUSAN augmentation, and a hierarchical layer grouping approach under identical speaker-independent 5-fold cross-validation.

**Key finding: Simple partial fine-tuning of WavLM-Base beats everything else.**

## Results

| Method | 5-Fold CV F1 | Std |
|--------|:-----------:|:---:|
| HC-only (SVM) | 0.432 | 0.052 |
| WavLM-Base Frozen (SVM) | 0.524 | 0.077 |
| WavLM+HC Concatenation | 0.545 | 0.065 |
| WavLM+HC Concat+KL | 0.544 | 0.044 |
| Wav2Vec2-Base FT+MUSAN | 0.554 | 0.057 |
| WavLM+HC Gated Fusion | 0.560 | 0.070 |
| WavLM+HC Cross-Attention | 0.583 | 0.074 |
| Hierarchical Layer Grouping | 0.600 | 0.064 |
| Wav2Vec2-Base FT | 0.604 | 0.099 |
| WavLM-Large FT | 0.613 | 0.137 |
| HuBERT-Base FT | 0.622 | 0.052 |
| HuBERT-Base FT+MUSAN | 0.622 | 0.075 |
| WavLM-Base FT+MUSAN | 0.635 | 0.091 |
| **WavLM-Base FT** | **0.641** | **0.067** |

## Key Findings

1. **Partial fine-tuning is all you need** - Fine-tuning last 2 of 12 WavLM layers gives +11.7pp over frozen (p=0.009)
2. **Fusion with handcrafted features always hurts** - All 3 fusion methods score below SSL-only
3. **MUSAN augmentation does not help** - Hurts Wav2Vec2 by 5pp, no effect on others
4. **Smaller models beat larger ones** - WavLM-Base > WavLM-Large with 3.5x less variance
5. **Gender gap** - 71% female recall vs 44% male recall
6. **Severity matters** - Severe depression detected at 71%, mild at 59%

## Dataset

Uses [DAIC-WOZ](https://dcapswoz.ict.usc.edu/) (request access separately). Place audio files in `data/raw/daic_woz/`.

## Setup
```bash
pip install torch transformers librosa soundfile scikit-learn scipy numpy matplotlib
```

## Usage
```bash
# Full benchmark (16 configs, ~24 hours)
python src/benchmark_all.py

# Standard split evaluation
python src/standard_split.py

# Hierarchical layer grouping + t-SNE
python src/run_all_final.py

# Gender and severity analysis
python src/gender_analysis.py
```

## Hardware

NVIDIA RTX PRO 6000 (96 GB VRAM)

## Citation
```bibtex
@article{thakur2026simple,
  title={Simple Beats Complex: A Benchmark of Self-Supervised Models for Speech-Based Depression Detection},
  author={Thakur, Shubham},
  journal={arXiv preprint},
  year={2026}
}
```
