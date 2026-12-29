# DiaGnostix AI

**A multimodal system for skin disease assessment with LLM-based explanation.**

DiaGnostix AI takes a skin image and a short symptom list. It predicts one of 14 skin disease classes. Then a fine-tuned language model explains the result in simple words. The language model does not diagnose and does not prescribe.

> This is a final-year student research project. It is not a medical device and it does not replace a doctor.

---

## Results (test split)

| Model | Input | Test macro-F1 |
|---|---|---|
| Image branch | Skin image only (Swin-Tiny, 384 px) | 0.666 |
| Symptom branch | 8 symptoms + record flag + source | 0.7157 |
| **Fusion (C blend)** | 0.45 × image + 0.55 × symptom | **0.8404** |

- 14 classes, 7,525 rows.
- Patient-level split: 5,263 train / 1,135 validation / 1,127 test. Zero patient overlap between splits.
- Symptom branch test accuracy: 0.7125, top-2 accuracy: 0.8713.
- Fusion abstention at confidence 0.70: coverage 0.394, accuracy 1.000.

---

## Dataset

The dataset joins three public skin image sources:

| Source | Role |
|---|---|
| Fitzpatrick17k | Skin images and labels |
| PAD-UFES-20 | Skin images, labels and symptoms |
| SCIN | Skin images and labels |

Each row has: case id, image path, diagnosis label (14 classes), dataset source, 8 binary symptoms (`is_raised`, `is_fluid_filled`, `is_scaly`, `has_redness`, `has_itching`, `has_pain`, `has_bleeding`, `has_fever`), a symptom record flag, and a split name.

The 14 classes: Acne, Actinic Keratosis, Allergic Contact Dermatitis, Basal Cell Carcinoma, Eczema, Folliculitis, Lichen Planus, Melanoma, Nevus (Mole), Psoriasis, Scabies, Seborrheic Keratosis, Squamous Cell Carcinoma, Urticaria.

Data files are not in this repository. Image sources keep their own licences and terms of use.

---

## Pipeline

1. **Image branch**: Swin-Tiny network, 384 px input, 15 epochs, 14-class softmax output. Exports validation and test probabilities.
2. **Symptom branch**: histogram gradient boosting (`hist_gb`) on the symptom flags, the record flag and the source id.
3. **Fusion**: late fusion blend `0.45 × image probabilities + 0.55 × symptom probabilities`. Weights are tuned on the validation set.
4. **Inquirer (LLM)**: `Qwen/Qwen2.5-1.5B-Instruct` with LoRA. It asks one question when the prediction is uncertain.
5. **Explainer (LLM)**: `Qwen/Qwen2.5-1.5B-Instruct` with LoRA. It explains the fused prediction and the warning signs in simple words, under safety rules.

All models were trained on Google Colab. The repository holds the notebooks and the paper.

---

## Repository files

| File | What it is |
|---|---|
| `V8_swintiny384.ipynb` | Image branch: Swin-Tiny 384, 15 epochs. Includes run outputs. |
| `LLM_Explainer_SFT.ipynb` | Explainer LLM: data build and LoRA fine-tune. |
| `DiaGnostix_IEEE_Overleaf.zip` | IEEE conference paper source (`main.tex` + figure). |

Later notebooks (symptom + fusion V10, inquirer v3, interactive reassessment v11) are added as the team finishes them.

---

## How to run

1. Open the notebook in Google Colab.
2. Enable a GPU (T4 is enough for Swin-Tiny and the 1.5B LLM).
3. Mount Google Drive and set the data and output folders at the top of the notebook.
4. Run all cells.

---

## Team

Department of Data Science, University of Engineering and Technology (UET), Lahore, Pakistan.

- Hassan Ali
- Muhammad Arslan
- Muhammad Ahmad Mehmood
- Sharjeel Anjum
- Supervisor: Mam Manal Iftikhar

Session 2024-2028.

---

## Licence

MIT License. See [LICENSE](LICENSE).

---

## Disclaimer

This work is for research and study only. It is not a certified medical tool. It can be wrong. A doctor must confirm any result. If a condition looks serious, get medical care right away.
