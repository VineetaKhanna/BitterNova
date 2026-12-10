---
title: "BitterNova"
emoji: "🧪"
colorFrom: "yellow"
colorTo: "pink"
sdk: "gradio"
sdk_version: "6.19.0"
app_file: "app.py"
python_version: "3.10"
pinned: false
---


# BitterNova  - Hugging Face Spaces Edition

[![Launch BitterNova](https://img.shields.io/badge/Hugging%20Face-Launch%20BitterNova-FFD21E?style=for-the-badge&logo=huggingface)](https://huggingface.co/spaces/vineetakhanna/BitterNova)


**Advanced Bitter Compound Prediction using Machine Learning**

> Fast, production-ready molecule bitterness screening powered by XGBoost and RDKit.
> Deployed on Hugging Face Spaces with free CPU hardware.

## What is BitterNova?

BitterNova is a machine learning tool that predicts whether a chemical compound will taste bitter. It uses:

- **RDKit**: To compute 8 key molecular descriptors
- **Morgan Fingerprints**: To capture molecular structure (2048-bit)
- **XGBoost**: For fast, accurate classification
- **Isotonic Calibration**: To provide reliable probability estimates

**Training Data**: 8,008 compounds (3,702 bitter, 4,306 non-bitter)  
**Accuracy**: 91.31% • **ROC-AUC**: 0.9627

---

## 🚀 Features

### 1. **Single Prediction Tab**
- Enter a SMILES string and get instant predictions
- Manual parameter override for "what-if" analysis
- Molecular structure visualization
- Bitterness probability gauge
- Descriptor profile radar chart
- Pre-loaded example molecules

### 2. **Smart Search Tab**
- Search by compound name or SMILES
- Auto-detects input type
- PubChem fallback search
- Display matching compounds from training dataset
- One-click prediction for each match

### 3. **Model Info Tab**
- Live model statistics
- Feature importance breakdown
- Training dataset information
- Performance metrics

---

## 🔧 Installation & Usage

### Local Development

```bash
# Clone or download this repository
cd hosting_gradio

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

The app will launch at: `http://localhost:7860`

### Hugging Face Spaces

1. **Create a new Space**: [Create Space on HF](https://huggingface.co/new-space)
   - Space name: e.g., `bitternova`
   - Owner: Your username
   - License: MIT (or your choice)
   - SDK: **Gradio**
   - Space Hardware: **CPU basic** (free tier)

2. **Upload Files**:
   - Upload all files from this folder to your Space repository
   - Ensure `.gitignore` is included to avoid tracking large cache files

3. **Files Required**:
   ```
   hosting_gradio/
   ├── app.py                               (main entry point)
   ├── requirements.txt                     (dependencies)
   ├── model_utils.py                       (utility module)
   ├── final_bitter_xgb_model.pkl           (trained model)
   ├── final_bitter_xgb_scaler.pkl          (feature scaler)
   ├── final_bitter_model_metrics.json      (performance metrics)
   ├── merged_dataset_combined.csv          (training data + search)
   ├── README.md                            (this file)
   └── .gitignore                           (file exclusions)
   ```

4. **Deploy**: 
   - Spaces will auto-deploy on file push
   - Your app will be live at: `https://huggingface.co/spaces/{your-username}/bitterNova`

---

## 📊 How It Works

### 1. Molecular Descriptors

The model uses **8 key features** computed by RDKit:

| Feature | Description | Impact on Bitterness |
|---------|-------------|---------------------|
| **MolWt** | Molecular Weight | Heavier compounds often bitter |
| **LogP** | Lipophilicity | Affects taste perception |
| **HBDonors** | H-Bond Donor Count | Relates to receptor binding |
| **HBAcceptors** | H-Bond Acceptor Count | Influences interactions |
| **TPSA** | Topological Polar Surface Area | Membrane permeability indicator |
| **RotatableBonds** | Flexible bonds count | Conformational adaptability |
| **RingCount** | Aromatic rings | Aromatic = often bitter |
| **ValenceElectrons** | Total valence electrons | Electronic properties |

### 2. Prediction Categories

- 🟢 **Non-Bitter** (0-30%): Low/no bitterness
- 🟡 **Slightly Bitter** (30-60%): Mild bitterness
- 🟠 **Moderately Bitter** (60-80%): Clear bitterness
- 🔴 **Very Bitter** (80-100%): Strong bitterness

### 3. Input Formats

**SMILES Format Example**:
```
caffeine:       CN1C=NC2=C1C(=O)N(C(=O)N2C)C
glucose:        C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O
aspirin:        CC(=O)Oc1ccccc1C(=O)O
```

---

## 🧬 Example Predictions

| Molecule | SMILES | Probability | Category |
|----------|--------|-------------|----------|
| Caffeine | `CN1C=NC2=C1C(=O)N(C(=O)N2C)C` | 94.2% | 🔴 Very Bitter |
| Aspirin | `CC(=O)Oc1ccccc1C(=O)O` | 58.3% | 🟡 Slightly Bitter |
| Glucose | `C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O` | 8.1% | 🟢 Non-Bitter |
| Propranolol | `CC(C)NCC(COc1ccccc1)O` | 76.5% | 🟠 Moderately Bitter |

---

## 📈 Model Details

### Training Configuration

- **Algorithm**: XGBoost Classifier
- **Post-processing**: Isotonic Calibration for probability calibration
- **Train/Test Split**: 80/20
- **Cross-validation**: 5-fold
- **Feature Scaling**: StandardScaler (fitted on training data)

### Performance Metrics

```
Overall Accuracy:      91.31%
ROC-AUC Score:        0.9627

Per-Class Performance:
  Bitter:       F1=0.89, Precision=0.88, Recall=0.90
  Non-Bitter:   F1=0.93, Precision=0.94, Recall=0.92
```

### Known Limitations

- **Out-of-Domain Detection**: Model is trained on food/pharma compounds; highly unusual structures may be less reliable
- **Context Ignored**: No consideration for taste masking or formulation effects
- **Dataset Bias**: Reflects compounds commonly studied for bitterness; rare compounds may be under-represented

---

## 🛠️ Customization

### Modify Prediction Threshold

Edit `app.py` line 74:
```python
BITTER_THRESHOLD = 0.65  # Change to 0.50, 0.70, etc.
```

### Add Your Own Dataset

Replace `merged_dataset_combined.csv` with your compound list:
```csv
name,SMILES,label,source,source_group
caffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,bitter,example,food
glucose,C([C@@H]1...),non-bitter,example,food
```

### Use Your Own Model

Replace `.pkl` files with your trained model and scaler (must have same interface).

---

## 🐛 Troubleshooting

### Issue: Model not loading
**Solution**: Ensure all `.pkl` files are in the same directory as `app.py`

### Issue: SMILES parsing error
**Solution**: Verify SMILES format using online SMILES validators (e.g., PubChem)

### Issue: Slow predictions
**Solution**: HF Spaces CPU is limited; for production use, upgrade to GPU hardware

### Issue: Dataset search not working
**Solution**: Check that `merged_dataset_combined.csv` has columns: `name`, `SMILES`, `label`

---

## 📚 Resources

- **RDKit Documentation**: https://www.rdkit.org/
- **XGBoost**: https://xgboost.readthedocs.io/
- **Gradio**: https://gradio.app/
- **SMILES Format**: https://www.daylight.com/dayhtml/doc/theory/theory.smiles.html
- **PubChem**: https://pubchem.ncbi.nlm.nih.gov/

---

## 📄 License

This project is provided as-is for research and educational purposes.

---

## 👨‍💻 Authors

**BitterNova Development Team** (June 2026)

---

## 🙏 Acknowledgments

- Training data sourced from FoodDB, PubChem, and literature
- Built with open-source tools: RDKit, XGBoost, Scikit-learn, Gradio
- Deployed on Hugging Face Spaces

---

## 📞 Support

For issues or feature requests, please open an issue on the repository.

---

**Happy predicting! 🧪**
