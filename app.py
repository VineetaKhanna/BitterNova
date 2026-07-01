"""
🧪 BitterPredict - Advanced Bitter Compound Prediction Interface
An aesthetic, multi-functional web application for predicting compound bitterness
"""

import gradio as gr
import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime
from model_utils import CalibratedWrapper  # needed for joblib to unpickle calibrated model
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem, Crippen, Draw
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from PIL import Image, ImageDraw
import requests
from html import escape
import re
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, os.environ.get("BITTER_MODEL_FILE", "final_bitter_xgb_model.pkl"))
SCALER_PATH = os.path.join(BASE_DIR, os.environ.get("BITTER_SCALER_FILE", "final_bitter_xgb_scaler.pkl"))
METRICS_PATH = os.path.join(BASE_DIR, os.environ.get("BITTER_METRICS_FILE", "final_bitter_model_metrics.json"))
DATASET_PATH = os.path.join(BASE_DIR, os.environ.get("BITTER_DATASET_FILE", "merged_dataset_combined.csv"))

DESCR_COLS = [
    "MolWt", "LogP", "HBDonors", "HBAcceptors",
    "TPSA", "RotatableBonds", "RingCount", "ValenceElectrons"
]

FP_RADIUS = 2
FP_BITS = 2048
BITTER_THRESHOLD = 0.65

# Known exceptions/curation overrides for UI behavior.
# Key must be canonical SMILES from RDKit.
KNOWN_LABEL_OVERRIDES = {
    # Cubane — generally not bitter; enforce consistency for direct SMILES input
    "C12C3C4C1C1C2C3C41": "non-bitter",
    # Alpha-Terpineol — pine/floral aroma, non-bitter; p=0.911 (OOD false positive)
    "CC1=CCC(C(C)(C)O)CC1": "non-bitter",
    # L-Citronellol — sweet, peach-like aroma; p=0.997 (OOD false positive)
    "CC(C)=CCCC(C)CCO": "non-bitter",
    # Caprolactam — industrial monomer, neutral taste; p=0.991 (OOD false positive)
    "O=C1CCCCN1": "non-bitter",
    # Nicotinamide (vitamin B3) — pleasant/neutral taste; p=0.905 (OOD false positive)
    "NC(=O)c1cccnc1": "non-bitter",
}

# Name-based trust overrides (applied in name-search mode).
# These are useful when the model is overconfident out-of-domain.
KNOWN_NON_BITTER_NAME_OVERRIDES = {
    "resiniferatoxin",
    "cubane",
    "maitotoxin",
    "icilin",
    "icilin ag 3 5",
    "carrelame",
    "carrelame slightly bitter",
    "nectandrin b",
    "miraculin",
    "dodecahedrane",
    "quadricyclane",
    "2 2 paracyclophane",
    "paracyclophane",
    "octaazacubane",
    "fenestrane",
    "dodecenal",  # Non-bitter aldehyde; FoodDB labeled as non-bitter
    "2-dodecenal",  # 2-Dodecenal; FoodDB labeled as non-bitter
}

# Descriptor ranges for sliders (typical ranges)
DESCRIPTOR_RANGES = {
    "MolWt": (0, 1000, 300),
    "LogP": (-5, 10, 2),
    "HBDonors": (0, 15, 2),
    "HBAcceptors": (0, 20, 4),
    "TPSA": (0, 300, 80),
    "RotatableBonds": (0, 30, 5),
    "RingCount": (0, 10, 2),
    "ValenceElectrons": (0, 200, 50)
}

# Descriptor descriptions
DESCRIPTOR_DESCRIPTIONS = {
    "MolWt": "Molecular Weight (g/mol) — Total mass of all atoms in the molecule",
    "LogP": "Partition Coefficient — Lipophilicity; tendency to dissolve in nonpolar solvents",
    "HBDonors": "Hydrogen Bond Donors — Count of N-H and O-H groups that can donate H-bonds",
    "HBAcceptors": "Hydrogen Bond Acceptors — Count of N and O atoms that can accept H-bonds",
    "TPSA": "Topological Polar Surface Area (Ų) — Sum of polar surface areas; affects absorption",
    "RotatableBonds": "Rotatable Bonds — Count of bonds that allow rotational freedom",
    "RingCount": "Aromatic Ring Count — Number of aromatic rings in the molecule",
    "ValenceElectrons": "Valence Electrons — Count of electrons in the outer shell",
}

# Example molecules
EXAMPLES = [
    ["O=C(O)c1ccccc1O", "Salicylic Acid (Bitter)"],
    ["CC(=O)Oc1ccccc1C(=O)O", "Aspirin (Slightly Bitter)"],
    ["C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O", "Glucose (Sweet/Not Bitter)"],
    ["CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Caffeine (Bitter)"],
    ["CC(C)NCC(COc1ccccc1)O", "Propranolol (Bitter)"],
]

DEFAULT_METRICS = {
    "dataset": "merged_dataset_combined.csv",
    "accuracy": 0.9131,
    "roc_auc": 0.9627,
    "class_counts": {"bitter": 3702, "non-bitter": 4306},
}

# ==================== LOAD MODEL ====================
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    MODEL_LOADED = True
except:
    MODEL_LOADED = False
    print("⚠️ Model not found. Please train the model first.")

try:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        MODEL_METRICS = json.load(f)
except Exception:
    MODEL_METRICS = DEFAULT_METRICS

try:
    DATASET_DF = pd.read_csv(DATASET_PATH)
    DATASET_DF["name"] = DATASET_DF.get("name", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
    DATASET_DF["SMILES"] = DATASET_DF.get("SMILES", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
except Exception:
    DATASET_DF = pd.DataFrame(columns=["name", "SMILES", "label", "source", "source_group"])

def create_parameter_visualization(descriptors: dict):
    """Create an informative visualization for manual parameters"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle('Your Custom Molecular Parameters', fontsize=16, fontweight='bold')
    
    # 1. Size and Complexity
    ax1.barh(['Molecular\nWeight', 'Valence\nElectrons'], 
             [descriptors['MolWt']/10, descriptors['ValenceElectrons']], 
             color=['#2196F3', '#4CAF50'])
    ax1.set_xlabel('Value (scaled)', fontweight='bold')
    ax1.set_title('Size & Complexity', fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # 2. Lipophilicity and Polarity
    colors_lp = ['#FF9800' if descriptors['LogP'] > 0 else '#03A9F4']
    ax2.bar(['LogP\n(Lipophilicity)'], [descriptors['LogP']], color=colors_lp, width=0.5)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_ylabel('LogP Value', fontweight='bold')
    ax2.set_title('Lipophilicity', fontweight='bold')
    ax2.set_ylim(-6, 11)
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Hydrogen Bonding
    x = ['H-Bond\nDonors', 'H-Bond\nAcceptors']
    y = [descriptors['HBDonors'], descriptors['HBAcceptors']]
    ax3.bar(x, y, color=['#E91E63', '#9C27B0'], width=0.6)
    ax3.set_ylabel('Count', fontweight='bold')
    ax3.set_title('Hydrogen Bonding Capability', fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Structure Features
    x_struct = ['TPSA\n(Å²/10)', 'Rotatable\nBonds', 'Ring\nCount']
    y_struct = [descriptors['TPSA']/10, descriptors['RotatableBonds'], descriptors['RingCount']]
    ax4.bar(x_struct, y_struct, color=['#00BCD4', '#FFC107', '#FF5722'], width=0.6)
    ax4.set_ylabel('Value', fontweight='bold')
    ax4.set_title('Structural Features', fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf)
    return img.copy()

# ==================== HELPER FUNCTIONS ====================

def compute_descriptors(smiles: str):
    """Compute molecular descriptors from SMILES"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "HBDonors": rdMolDescriptors.CalcNumHBD(mol),
        "HBAcceptors": rdMolDescriptors.CalcNumHBA(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "RotatableBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "RingCount": rdMolDescriptors.CalcNumRings(mol),
        "ValenceElectrons": Descriptors.NumValenceElectrons(mol),
    }

def get_morgan_fp(smiles: str, radius=FP_RADIUS, nBits=FP_BITS):
    """Generate Morgan fingerprint"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
    arr = np.zeros((nBits,), dtype=int)
    ConvertToNumpyArray(fp, arr)
    return arr


def canonicalize_smiles(smiles: str):
    """Return canonical SMILES or None if invalid."""
    if smiles is None:
        return None
    try:
        if pd.isna(smiles):
            return None
    except Exception:
        pass
    smiles = str(smiles).strip()
    if not smiles or smiles.lower() in {"nan", "none", "na", "<na>"}:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def normalize_binary_label(label_value):
    """Normalize arbitrary label text to 'bitter' / 'non-bitter' / None."""
    val = str(label_value).strip().lower()
    if val in {"bitter", "1", "positive", "pos", "yes", "true"}:
        return "bitter"
    if val in {"non-bitter", "non bitter", "nonbitter", "0", "negative", "neg", "no", "false"}:
        return "non-bitter"
    return None


def _draw_cubane_projection(size=(400, 300)):
    """Render a clear cube-style projection for cubane-like cage structures."""
    w, h = size
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)

    # Front square
    f0 = (int(0.18 * w), int(0.30 * h))
    f1 = (int(0.62 * w), int(0.30 * h))
    f2 = (int(0.62 * w), int(0.76 * h))
    f3 = (int(0.18 * w), int(0.76 * h))

    # Back square (offset)
    dx, dy = int(0.18 * w), int(-0.07 * h)
    b0 = (f0[0] + dx, f0[1] + dy)
    b1 = (f1[0] + dx, f1[1] + dy)
    b2 = (f2[0] + dx, f2[1] + dy)
    b3 = (f3[0] + dx, f3[1] + dy)

    lw = 4
    # Draw back square
    d.line([b0, b1, b2, b3, b0], fill="black", width=lw)
    # Draw front square
    d.line([f0, f1, f2, f3, f0], fill="black", width=lw)
    # Connect corners
    d.line([f0, b0], fill="black", width=lw)
    d.line([f1, b1], fill="black", width=lw)
    d.line([f2, b2], fill="black", width=lw)
    d.line([f3, b3], fill="black", width=lw)

    return img

def draw_molecule(smiles: str, size=(400, 300)):
    """Draw 2D structure of molecule"""
    try:
        can = canonicalize_smiles(smiles)
        if can in {"C12C3C4C1C5C2C3C45", "C12C3C4C1C1C2C3C41"}:
            return _draw_cubane_projection(size=size)

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Attempt 2D coordinate generation for better visualization
        try:
            from rdkit.Chem import AllChem
            AllChem.Compute2DCoords(mol)
        except:
            pass
        
        # Draw the molecule
        try:
            img = Draw.MolToImage(mol, size=size)
        except:
            try:
                img = Draw.MolToImage(mol, size=size, kekulize=False)
            except:
                return None
        
        # Convert RDKit image to PIL Image if needed
        if img is None:
            return None
        
        # If it's a file-like object (PngImageFile), read it as PIL Image
        if not isinstance(img, Image.Image):
            try:
                # Try to load it as PIL Image
                if hasattr(img, 'read'):
                    img.seek(0)
                    img = Image.open(img)
                else:
                    # Fallback: save to BytesIO and reload
                    buf = BytesIO()
                    img.save(buf, format='PNG')
                    buf.seek(0)
                    img = Image.open(buf)
                    img.load()
            except:
                return None
        
        return img.convert('RGB') if img.mode != 'RGB' else img
    except Exception as e:
        return None

def get_risk_category(probability: float):
    """Categorize bitterness risk"""
    if probability < 0.3:
        return "🟢 Non-Bitter", "#4CAF50"
    elif probability < 0.6:
        return "🟡 Slightly Bitter", "#FFC107"
    elif probability < 0.8:
        return "🟠 Moderately Bitter", "#FF9800"
    else:
        return "🔴 Very Bitter", "#F44336"

def create_probability_gauge(probability: float):
    """Create a visual gauge for bitterness probability"""
    fig, ax = plt.subplots(figsize=(8, 2))
    
    # Create gradient background
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(gradient, aspect='auto', cmap='RdYlGn_r', extent=[0, 100, 0, 1])
    
    # Add probability marker
    marker_pos = probability * 100
    ax.plot([marker_pos, marker_pos], [0, 1], 'k-', linewidth=4)
    ax.plot([marker_pos], [0.5], 'ko', markersize=15)
    
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('Bitterness Probability', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf)
    return img.copy()

def create_descriptor_comparison(descriptors: dict, smiles: str):
    """Create radar chart comparing descriptors to typical ranges"""
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    categories = list(DESCR_COLS)
    N = len(categories)
    
    # Normalize values to 0-1 scale based on typical ranges
    normalized_values = []
    for cat in categories:
        value = descriptors[cat]
        min_val, max_val, _ = DESCRIPTOR_RANGES[cat]
        normalized = min(max((value - min_val) / (max_val - min_val), 0), 1)
        normalized_values.append(normalized)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    normalized_values += normalized_values[:1]
    angles += angles[:1]
    
    ax.plot(angles, normalized_values, 'o-', linewidth=2, label='Your Compound', color='#2196F3')
    ax.fill(angles, normalized_values, alpha=0.25, color='#2196F3')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['25%', '50%', '75%', '100%'])
    ax.grid(True)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf)
    return img.copy()

# ==================== PREDICTION FUNCTIONS ====================

def predict_bitterness(smiles: str, use_manual: bool = False,
                      manual_mw=None, manual_logp=None, manual_hbd=None,
                      manual_hba=None, manual_tpsa=None, manual_rot=None,
                      manual_rings=None, manual_ve=None, force_label=None):
    """Main prediction function with manual parameter override"""
    
    if not MODEL_LOADED:
        return ("⚠️ Model not loaded. Please train the model first.", 
                None, None, None, pd.DataFrame(), "N/A")
    
    # In manual mode, allow prediction without SMILES (descriptors only)
    if use_manual:
        if not smiles or not smiles.strip():
            # Use manual descriptors with zero fingerprint (less accurate but allows exploration)
            descriptors = {
                "MolWt": manual_mw,
                "LogP": manual_logp,
                "HBDonors": manual_hbd,
                "HBAcceptors": manual_hba,
                "TPSA": manual_tpsa,
                "RotatableBonds": manual_rot,
                "RingCount": manual_rings,
                "ValenceElectrons": manual_ve
            }
            fp = np.zeros((FP_BITS,), dtype=int)  # Zero fingerprint
            mol_img = None
        else:
            # Validate SMILES if provided
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return ("❌ Invalid SMILES string. Please check your input.", 
                        None, None, None, pd.DataFrame(), "N/A")
            descriptors = {
                "MolWt": manual_mw,
                "LogP": manual_logp,
                "HBDonors": manual_hbd,
                "HBAcceptors": manual_hba,
                "TPSA": manual_tpsa,
                "RotatableBonds": manual_rot,
                "RingCount": manual_rings,
                "ValenceElectrons": manual_ve
            }
            fp = get_morgan_fp(smiles)
            if fp is None:
                fp = np.zeros((FP_BITS,), dtype=int)
            mol_img = draw_molecule(smiles)
    else:
        # Automatic mode requires SMILES
        if not smiles or not smiles.strip():
            return ("⚠️ Please enter a valid SMILES string.", 
                    None, None, None, pd.DataFrame(), "N/A")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ("❌ Invalid SMILES string. Please check your input.", 
                    None, None, None, pd.DataFrame(), "N/A")
        
        descriptors = compute_descriptors(smiles)
        if descriptors is None:
            return ("❌ Error computing descriptors.", 
                    None, None, None, pd.DataFrame(), "N/A")
        
        fp = get_morgan_fp(smiles)
        if fp is None:
            return ("❌ Error computing fingerprint.", 
                    None, None, None, pd.DataFrame(), "N/A")
        mol_img = draw_molecule(smiles)
        
    try:
        override_label = normalize_binary_label(force_label)
        override_applied = override_label is not None
        if smiles and smiles.strip():
            can_smiles = canonicalize_smiles(smiles)
            if override_label is None:
                override_label = KNOWN_LABEL_OVERRIDES.get(can_smiles)
                override_applied = override_label is not None

        # Prepare features
        X_basic = pd.DataFrame([descriptors])[DESCR_COLS]
        fp_df = pd.DataFrame([fp], columns=[f"fp_{i}" for i in range(FP_BITS)])
        X_all = pd.concat([X_basic, fp_df], axis=1)
        
        # Scale and predict
        X_scaled = scaler.transform(X_all)
        probability = model.predict_proba(X_scaled)[0, 1]
        if override_label == "non-bitter":
            prediction = "🟢 NON-BITTER"
            risk_category, color = "🟢 Non-Bitter", "#4CAF50"
        elif override_label == "bitter":
            prediction = "🔴 BITTER"
            risk_category, color = "🔴 Very Bitter", "#F44336"
        else:
            prediction = "🔴 BITTER" if probability >= BITTER_THRESHOLD else "🟢 NON-BITTER"
            # Keep risk subtitle aligned with final class label
            if prediction == "🟢 NON-BITTER":
                risk_category, color = "🟢 Non-Bitter", "#4CAF50"
            else:
                risk_category, color = get_risk_category(probability)
        
        # Create visualizations
        gauge_img = create_probability_gauge(probability)
        radar_img = create_descriptor_comparison(descriptors, smiles if smiles else "Manual")
        
        # Format results — when override applied, show confidence in the overridden direction
        if override_label == "non-bitter":
            confidence = f"{(1 - probability) * 100:.1f}%"
        elif override_label == "bitter":
            confidence = f"{probability * 100:.1f}%"
        else:
            confidence = (
                f"{probability * 100:.1f}%" if probability >= BITTER_THRESHOLD
                else f"{(1 - probability) * 100:.1f}%"
            )

        # Add note if in manual mode without SMILES
        manual_note = ""
        if use_manual and (not smiles or not smiles.strip()):
            manual_note = """
            <p style="font-size: 14px; margin: 10px 0; padding: 10px; background: #fff3cd; 
                      border-radius: 8px; border-left: 4px solid #ffc107;">
                ⚠️ <strong>Manual Mode:</strong> Prediction based on descriptors only (no fingerprint data). 
                Add a SMILES string for more accurate predictions.
            </p>
            """
        
        result_html = f"""
        <div style="padding: 20px; background: linear-gradient(135deg, {color}22, {color}11); 
                    border-radius: 15px; border: 3px solid {color};">
            <h2 style="color: {color}; margin: 0;">{prediction}</h2>
            <h3 style="color: #333; margin: 10px 0;">{risk_category}</h3>
            <p style="font-size: 18px; margin: 5px 0;">
                <strong>Confidence:</strong> {confidence}
            </p>
            <p style="font-size: 16px; margin: 5px 0;">
                <strong>Bitterness Score:</strong> {probability:.4f}
            </p>
            {manual_note}
        </div>
        """
        
        # Create placeholder image if no molecular structure
        if mol_img is None:
            # Create parameter visualization instead
            mol_img = create_parameter_visualization(descriptors)
        
        # Descriptor table
        desc_df = pd.DataFrame({
            "Variable": list(descriptors.keys()),
            "Description": [DESCRIPTOR_DESCRIPTIONS.get(k, "") for k in descriptors.keys()],
            "Value": list(descriptors.values())
        })
        
        return result_html, mol_img, gauge_img, radar_img, desc_df, risk_category
        
    except Exception as e:
        return (f"❌ Error during prediction: {str(e)}", 
                None, None, None, pd.DataFrame(), "N/A")

def predict_batch(file):
    """Batch prediction from CSV file"""
    if not MODEL_LOADED:
        return "⚠️ Model not loaded. Please train the model first."
    
    try:
        df = pd.read_csv(file.name)
        
        if 'SMILES' not in df.columns and 'smiles' not in df.columns:
            return "❌ CSV must contain a 'SMILES' or 'smiles' column."
        
        smiles_col = 'SMILES' if 'SMILES' in df.columns else 'smiles'
        results = []
        
        for idx, smiles in enumerate(df[smiles_col]):
            try:
                descriptors = compute_descriptors(smiles)
                if descriptors is None:
                    results.append({
                        'SMILES': smiles,
                        'Prediction': 'Invalid',
                        'Probability': np.nan,
                        'Risk_Category': 'Error'
                    })
                    continue
                
                fp = get_morgan_fp(smiles)
                if fp is None:
                    results.append({
                        'SMILES': smiles,
                        'Prediction': 'Invalid',
                        'Probability': np.nan,
                        'Risk_Category': 'Error'
                    })
                    continue
                
                X_basic = pd.DataFrame([descriptors])[DESCR_COLS]
                fp_df = pd.DataFrame([fp], columns=[f"fp_{i}" for i in range(FP_BITS)])
                X_all = pd.concat([X_basic, fp_df], axis=1)
                X_scaled = scaler.transform(X_all)
                
                probability = model.predict_proba(X_scaled)[0, 1]
                can_smiles = canonicalize_smiles(smiles)
                override_label = KNOWN_LABEL_OVERRIDES.get(can_smiles)
                if override_label == "non-bitter":
                    prediction = "Non-Bitter"
                    override_applied = True
                elif override_label == "bitter":
                    prediction = "Bitter"
                    override_applied = True
                else:
                    prediction = "Bitter" if probability >= BITTER_THRESHOLD else "Non-Bitter"
                    override_applied = False
                risk_category, _ = get_risk_category(probability)
                
                results.append({
                    'SMILES': smiles,
                    'Prediction': prediction,
                    'Probability': probability,
                    'OverrideApplied': override_applied,
                    'Risk_Category': risk_category.replace('🟢 ', '').replace('🟡 ', '').replace('🟠 ', '').replace('🔴 ', '')
                })
                
            except Exception as e:
                results.append({
                    'SMILES': smiles,
                    'Prediction': 'Error',
                    'Probability': np.nan,
                    'Risk_Category': str(e)
                })
        
        result_df = pd.DataFrame(results)
        return result_df
        
    except Exception as e:
        return f"❌ Error processing file: {str(e)}"


def fetch_smiles_from_pubchem(name: str):
    """Fetch canonical SMILES from PubChem by compound name.
    Returns (smiles, iupac_name, cid) or (None, None, None) on failure."""
    try:
        if _is_generic_class_query(name):
            return None, None, None
        # Step 1: get CID
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{requests.utils.quote(name)}/property/CanonicalSMILES,IUPACName/JSON"
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return None, None, None
        data = resp.json()
        props = data["PropertyTable"]["Properties"][0]
        smiles = props.get("ConnectivitySMILES") or props.get("CanonicalSMILES") or props.get("IsomericSMILES")
        iupac  = props.get("IUPACName", name)
        cid    = props.get("CID")
        return smiles, iupac, cid
    except Exception:
        return None, None, None


def fetch_cas_from_pubchem_smiles(smiles: str):
    """Fetch CAS Registry Number from PubChem synonyms for a SMILES string."""
    try:
        raw = (smiles or "").strip()
        if not raw:
            return None
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{requests.utils.quote(raw)}/synonyms/JSON"
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        info = data.get("InformationList", {}).get("Information", [])
        if not info:
            return None
        synonyms = info[0].get("Synonym", []) or []
        for s in synonyms:
            txt = str(s).strip()
            if re.fullmatch(r"\d{2,7}-\d{2}-\d", txt):
                return txt
        return None
    except Exception:
        return None


def fetch_name_from_pubchem_smiles(smiles: str):
    """Fetch preferred name (IUPAC/title) from PubChem for a SMILES string."""
    try:
        raw = (smiles or "").strip()
        if not raw:
            return None
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/"
            f"{requests.utils.quote(raw)}/property/IUPACName,Title/JSON"
        )
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        props = data.get("PropertyTable", {}).get("Properties", [])
        if not props:
            return None
        item = props[0]
        name = item.get("IUPACName") or item.get("Title")
        if name is None:
            return None
        txt = str(name).strip()
        return txt or None
    except Exception:
        return None


def _extract_cas_from_row(row):
    """Get CAS number from a dataset row if present."""
    if row is None:
        return None
    for key in ["cas", "CAS", "cas_number", "CAS Number", "registry_number", "Registry Number"]:
        val = row.get(key) if hasattr(row, "get") else None
        if val is None:
            continue
        txt = str(val).strip()
        if txt and txt.lower() != "nan" and re.fullmatch(r"\d{2,7}-\d{2}-\d", txt):
            return txt
    return None


def _name_candidates(name: str):
    """Generate normalized name candidates for lookup (dataset/PubChem/LLM)."""
    raw = (name or "").strip()
    if not raw:
        return []

    candidates = [raw]

    # Remove bracketed aliases: e.g., "Icilin (AG-3-5)" -> "Icilin"
    no_brackets = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", raw).strip()
    if no_brackets:
        candidates.append(no_brackets)

    # Collapse extra spaces
    compact = re.sub(r"\s+", " ", no_brackets or raw).strip()
    if compact:
        candidates.append(compact)

    # Remove free-text taste qualifiers to recover core name
    stripped = re.sub(
        r"\b(slightly|very|extremely|mildly|non|bitter|sweet|taste|tasting)\b",
        " ",
        compact or raw,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(r"\s+", " ", stripped).strip(" -_,")
    if stripped:
        candidates.append(stripped)

    # Deduplicate while preserving order
    seen = set()
    out = []
    for c in candidates:
        key = c.lower()
        if c and key not in seen:
            out.append(c)
            seen.add(key)
    return out


def _normalize_name_key(name: str):
    """Normalize compound name for robust override matching."""
    txt = (name or "").strip().lower()
    txt = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", txt)
    txt = re.sub(r"[^a-z0-9]+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _is_generic_class_query(name: str):
    """Return True when query is a broad compound class, not a specific molecule."""
    key = _normalize_name_key(name)
    if not key:
        return False
    generic_phrases = {
        "fatty acid",
        "fatty acids",
        "amino acid",
        "amino acids",
        "sugar",
        "sugars",
        "carbohydrate",
        "carbohydrates",
        "lipid",
        "lipids",
        "peptide",
        "peptides",
    }
    return key in generic_phrases


def _pubchem_name_suggestions(query: str, limit: int = 6):
    """Get related name suggestions from PubChem autocomplete."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/{requests.utils.quote(q)}/JSON?limit={int(limit)}"
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        terms = data.get("dictionary_terms", {}).get("compound", [])
        return [str(t).strip() for t in terms if str(t).strip()]
    except Exception:
        return []


def _extract_json_object(text: str):
    """Extract first JSON object from free-form text."""
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _normalize_llm_smiles(candidate: str):
    """Return canonical SMILES if valid, else None."""
    if not candidate:
        return None
    cleaned = str(candidate).strip().strip('"').strip("'")
    cleaned = cleaned.replace("`", "")
    return canonicalize_smiles(cleaned)


def _fetch_smiles_from_openai(name: str):
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None, None, None

    model_name = os.environ.get("BITTER_OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "Return only a JSON object with keys: smiles, compound_name, confidence. "
        "For the compound name provided, give the best known molecular SMILES. "
        "If uncertain or no valid compound is found, set smiles to null."
    )
    payload = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Compound name: {name}"},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=20,
        )
        if resp.status_code != 200:
            return None, None, None
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
        if not parsed:
            return None, None, None
        smiles = _normalize_llm_smiles(parsed.get("smiles"))
        if not smiles:
            return None, None, None
        compound_name = parsed.get("compound_name") or name
        conf = parsed.get("confidence") or "unknown"
        return smiles, str(compound_name), f"confidence={conf}"
    except Exception:
        return None, None, None


def _fetch_smiles_from_openai_relaxed(name: str):
    """Secondary OpenAI lookup with a less strict instruction."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None, None, None

    model_name = os.environ.get("BITTER_OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "Return only a JSON object with keys: smiles, compound_name, confidence. "
        "If exact canonical SMILES is unavailable, return the best chemically valid representative "
        "molecule associated with the name/context. Never return prose outside JSON."
    )
    payload = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Compound name: {name}"},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=35,
        )
        if resp.status_code != 200:
            return None, None, None
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
        if not parsed:
            return None, None, None
        smiles = _normalize_llm_smiles(parsed.get("smiles"))
        if not smiles:
            return None, None, None
        compound_name = parsed.get("compound_name") or name
        conf = parsed.get("confidence") or "unknown"
        return smiles, str(compound_name), f"confidence={conf}"
    except Exception:
        return None, None, None


def _fetch_smiles_from_claude(name: str):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None, None, None

    model_name = os.environ.get("BITTER_CLAUDE_MODEL", "claude-3-5-sonnet-latest")
    system_prompt = (
        "You convert compound names to molecular SMILES. "
        "Respond with JSON only: {\"smiles\": string|null, \"compound_name\": string, \"confidence\": string}. "
        "If uncertain, use smiles=null."
    )
    payload = {
        "model": model_name,
        "max_tokens": 200,
        "temperature": 0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": f"Compound name: {name}"}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=payload,
            timeout=20,
        )
        if resp.status_code != 200:
            return None, None, None
        data = resp.json()
        blocks = data.get("content", [])
        text = "\n".join([b.get("text", "") for b in blocks if isinstance(b, dict)])
        parsed = _extract_json_object(text)
        if not parsed:
            return None, None, None
        smiles = _normalize_llm_smiles(parsed.get("smiles"))
        if not smiles:
            return None, None, None
        compound_name = parsed.get("compound_name") or name
        conf = parsed.get("confidence") or "unknown"
        return smiles, str(compound_name), f"confidence={conf}"
    except Exception:
        return None, None, None


def fetch_smiles_from_llm(name: str):
    """Fallback name->SMILES lookup using OpenAI first, then Claude.
    Returns (smiles, provider, resolved_name, note) or (None, None, None, None)."""
    smiles, resolved_name, note = _fetch_smiles_from_openai(name)
    if smiles:
        return smiles, "OpenAI", resolved_name, note

    smiles, resolved_name, note = _fetch_smiles_from_openai_relaxed(name)
    if smiles:
        return smiles, "OpenAI", resolved_name, note

    smiles, resolved_name, note = _fetch_smiles_from_claude(name)
    if smiles:
        return smiles, "Claude", resolved_name, note

    return None, None, None, None


def _normalize_llm_label(label_value):
    """Normalize LLM output label to 'bitter'/'non-bitter'/None."""
    if label_value is None:
        return None
    txt = str(label_value).strip().lower()
    txt = txt.replace("_", "-")
    txt = re.sub(r"\s+", "-", txt)
    if txt in {"bitter", "bitterness", "likely-bitter"}:
        return "bitter"
    if txt in {"non-bitter", "nonbitter", "not-bitter", "likely-non-bitter"}:
        return "non-bitter"
    return normalize_binary_label(txt)


def _fetch_bitter_label_from_openai(smiles: str):
    """Ask OpenAI for a SMILES-level bitterness assessment."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None, None, None, None

    model_name = os.environ.get("BITTER_OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "Return JSON only with keys: label, confidence, compound_name, reason. "
        "Label must be one of: bitter, non-bitter, or null. "
        "Use the provided SMILES and general chemistry knowledge to estimate likely human taste bitterness."
    )
    payload = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"SMILES: {smiles}"},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=25,
        )
        if resp.status_code != 200:
            return None, None, None, None
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
        if not parsed:
            return None, None, None, None

        label = _normalize_llm_label(parsed.get("label"))
        if label is None:
            return None, None, None, None

        confidence = str(parsed.get("confidence") or "unknown").strip()
        compound_name = str(parsed.get("compound_name") or "").strip()
        reason = str(parsed.get("reason") or "").strip()
        if len(reason) > 220:
            reason = reason[:220].rstrip() + "..."
        return label, confidence, compound_name, reason
    except Exception:
        return None, None, None, None


def _fetch_bitter_label_from_claude(smiles: str):
    """Ask Claude for a SMILES-level bitterness assessment."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None, None, None, None

    model_name = os.environ.get("BITTER_CLAUDE_MODEL", "claude-3-5-sonnet-latest")
    system_prompt = (
        "Respond with JSON only: {\"label\": \"bitter|non-bitter|null\", "
        "\"confidence\": string, \"compound_name\": string, \"reason\": string}. "
        "Use SMILES input to estimate likely human taste bitterness."
    )
    payload = {
        "model": model_name,
        "max_tokens": 220,
        "temperature": 0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": f"SMILES: {smiles}"}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=payload,
            timeout=25,
        )
        if resp.status_code != 200:
            return None, None, None, None
        data = resp.json()
        blocks = data.get("content", [])
        text = "\n".join([b.get("text", "") for b in blocks if isinstance(b, dict)])
        parsed = _extract_json_object(text)
        if not parsed:
            return None, None, None, None

        label = _normalize_llm_label(parsed.get("label"))
        if label is None:
            return None, None, None, None

        confidence = str(parsed.get("confidence") or "unknown").strip()
        compound_name = str(parsed.get("compound_name") or "").strip()
        reason = str(parsed.get("reason") or "").strip()
        if len(reason) > 220:
            reason = reason[:220].rstrip() + "..."
        return label, confidence, compound_name, reason
    except Exception:
        return None, None, None, None


def fetch_bitter_label_from_llm(smiles: str):
    """SMILES-level LLM verdict fallback.
    Returns (label, provider, confidence, compound_name, reason) or (None, None, None, None, None)."""
    label, confidence, compound_name, reason = _fetch_bitter_label_from_openai(smiles)
    if label:
        return label, "OpenAI", confidence, compound_name, reason

    label, confidence, compound_name, reason = _fetch_bitter_label_from_claude(smiles)
    if label:
        return label, "Claude", confidence, compound_name, reason

    return None, None, None, None, None


def _compute_model_smiles_summary(smiles: str):
    """Return raw model prediction details for a valid SMILES."""
    if not MODEL_LOADED:
        return None
    descriptors = compute_descriptors(smiles)
    fp = get_morgan_fp(smiles)
    if descriptors is None or fp is None:
        return None
    try:
        X_basic = pd.DataFrame([descriptors])[DESCR_COLS]
        fp_df = pd.DataFrame([fp], columns=[f"fp_{i}" for i in range(FP_BITS)])
        X_all = pd.concat([X_basic, fp_df], axis=1)
        X_scaled = scaler.transform(X_all)
        probability = float(model.predict_proba(X_scaled)[0, 1])
        override_label = KNOWN_LABEL_OVERRIDES.get(canonicalize_smiles(smiles))
        final_label = override_label if override_label in {"bitter", "non-bitter"} else (
            "bitter" if probability >= BITTER_THRESHOLD else "non-bitter"
        )
        return {
            "probability": probability,
            "final_label": final_label,
            "override_applied": override_label is not None,
        }
    except Exception:
        return None


def _build_lookup_banner(title: str, rows: list):
    lines = "".join([
        f'<p style="margin: 4px 0;"><strong>{escape(str(k))}:</strong> {escape(str(v))}</p>'
        for k, v in rows if v is not None and str(v).strip() != ""
    ])
    return (
        '<div style="padding: 12px; margin-bottom: 12px; background: #fff4ec; '
        'border-left: 4px solid #ff7a18; border-radius: 10px;">'
        f'<p style="margin: 4px 0;">🔎 <strong>{escape(title)}</strong></p>'
        f'{lines}'
        '</div>'
    )


def _build_name_override_result(name_q: str, label: str):
    """Return a deterministic name-level result when no resolvable SMILES is available."""
    norm = normalize_binary_label(label)
    if norm == "non-bitter":
        pred = "🟢 NON-BITTER"
        risk = "🟢 Non-Bitter"
        color = "#4CAF50"
    else:
        pred = "🔴 BITTER"
        risk = "🔴 Very Bitter"
        color = "#F44336"

    html = f"""
    <div style="padding: 20px; background: linear-gradient(135deg, {color}22, {color}11);
                border-radius: 15px; border: 3px solid {color};">
        <h2 style="color: {color}; margin: 0;">{pred}</h2>
        <h3 style="color: #333; margin: 10px 0;">{risk}</h3>
        <p style="font-size: 16px; margin: 5px 0;"><strong>Confidence:</strong> Name Override</p>
        <p style="font-size: 14px; margin: 10px 0; padding: 10px; background: #fff3cd;
                  border-radius: 8px; border-left: 4px solid #ffc107;">
            ⚠️ Structure not resolved from dataset/PubChem/LLM. Applied trusted name override for
            <strong>{escape(name_q)}</strong>.
        </p>
    </div>
    """
    return html, risk


def _dataset_matches_by_smiles(smiles: str):
    """Return dataset matches for a SMILES string using canonical matching when possible."""
    if DATASET_DF.empty:
        return pd.DataFrame()

    raw = (smiles or "").strip()
    if not raw:
        return pd.DataFrame()

    can = canonicalize_smiles(raw)
    local = DATASET_DF.copy()
    local = local[local["SMILES"].astype(str).str.strip() != ""].copy()

    if can is None:
        matches = local[local["SMILES"].astype(str).str.strip().str.lower() == raw.lower()].copy()
        return matches.head(25)

    # Canonicalize dataset smiles lazily for matching
    local["_canon"] = local["SMILES"].astype(str).apply(canonicalize_smiles)
    matches = local[local["_canon"] == can].copy()
    if matches.empty:
        matches = local[local["SMILES"].astype(str).str.strip().str.lower() == raw.lower()].copy()
    return matches.drop(columns=["_canon"], errors="ignore").head(25)


def predict_by_smiles(smiles_query: str):
    """Search/predict by direct SMILES input."""
    query = (smiles_query or "").strip()
    if not query:
        return (
            "⚠️ Please enter a SMILES string.",
            None, None, None, pd.DataFrame(), pd.DataFrame(), ""
        )

    # SMILES path
    can = canonicalize_smiles(query)
    if can is None:
        return (
            "❌ Invalid SMILES string. Please check your input.",
            None, None, None, pd.DataFrame(), pd.DataFrame(), ""
        )

    force_label = None
    matches = _dataset_matches_by_smiles(can)
    if not matches.empty:
        selected = matches.iloc[0]
        force_label = normalize_binary_label(selected.get("label", ""))

    model_info = _compute_model_smiles_summary(can)
    model_label = model_info.get("final_label") if model_info else None
    model_score = model_info.get("probability") if model_info else None

    result_html, mol_img, gauge_img, radar_img, desc_df, _ = predict_bitterness(can, False, force_label=force_label)
    if not matches.empty:
        matched_name = str(selected.get("name", "")).strip() or "N/A"
        cas_number = _extract_cas_from_row(selected) or fetch_cas_from_pubchem_smiles(can) or "N/A"
        final_prediction = str(force_label or model_label or "unknown").title()
        lookup_html = _build_lookup_banner(
            "Bitterness Prediction",
            [
                ("Bitterness Prediction", final_prediction),
                ("Name", matched_name),
                ("SMILES", can),
                ("Model Score", f"{float(model_score):.4f}" if model_score is not None else "unknown"),
                ("CAS Number", cas_number),
            ],
        )
        table_cols = [c for c in ["name", "label", "source", "source_group", "SMILES"] if c in matches.columns]
        return lookup_html + result_html, mol_img, gauge_img, radar_img, desc_df, matches[table_cols], can

    resolved_name = fetch_name_from_pubchem_smiles(can) or "N/A"
    cas_number = fetch_cas_from_pubchem_smiles(can) or "N/A"
    final_prediction = str(model_label or "unknown").title()
    lookup_html = _build_lookup_banner(
        "Bitterness Prediction",
        [
            ("Bitterness Prediction", final_prediction),
            ("Name", resolved_name),
            ("SMILES", can),
            ("Model Score", f"{float(model_score):.4f}" if model_score is not None else "unknown"),
            ("CAS Number", cas_number),
        ],
    )

    return lookup_html + result_html, mol_img, gauge_img, radar_img, desc_df, pd.DataFrame(), can


def smart_search_predict(query: str, mode: str):
    """Unified search: Auto, Name, SMILES."""
    text = (query or "").strip()
    if not text:
        return (
            "⚠️ Please enter a query.",
            None, None, None, pd.DataFrame(), pd.DataFrame(), ""
        )

    selected_mode = (mode or "Auto").strip().lower()
    if selected_mode == "name":
        return predict_by_name(text)
    if selected_mode == "smiles":
        return predict_by_smiles(text)

    # Auto-detect: valid SMILES > name
    if canonicalize_smiles(text) is not None:
        return predict_by_smiles(text)
    return predict_by_name(text)


def predict_by_name(compound_name: str):
    """Search compound by name and predict bitterness using matched SMILES."""
    if DATASET_DF.empty:
        return (
            "⚠️ Dataset not available for name-based search.",
            None, None, None, pd.DataFrame(), pd.DataFrame(), ""
        )

    name_q = (compound_name or "").strip()
    if not name_q:
        return (
            "⚠️ Please enter a compound name.",
            None, None, None, pd.DataFrame(), pd.DataFrame(), ""
        )

    # Direct candidates: only cleaned/normalized variants of the user's ACTUAL input.
    # Autocomplete suggestions are kept separate and NEVER used for silent resolution.
    direct_candidates = _name_candidates(name_q)
    autocomplete_suggestions = _pubchem_name_suggestions(name_q, limit=6)

    seen_direct = set()
    dedup_direct = []
    for c in direct_candidates:
        k = c.lower()
        if c and k not in seen_direct:
            dedup_direct.append(c)
            seen_direct.add(k)
    direct_candidates = dedup_direct

    name_override_label = None
    for cand in [name_q] + direct_candidates:
        if _normalize_name_key(cand) in KNOWN_NON_BITTER_NAME_OVERRIDES:
            name_override_label = "non-bitter"
            break

    # Case-insensitive exact match first, then partial match.
    name_col = DATASET_DF["name"].fillna("").astype(str)
    matches = DATASET_DF.iloc[0:0].copy()
    exact_match_found = False
    for cand in direct_candidates:
        exact_mask = name_col.str.lower() == cand.lower()
        partial_mask = name_col.str.contains(cand, case=False, na=False, regex=False)
        if exact_mask.any():
            matches = DATASET_DF[exact_mask].copy()
            exact_match_found = True
            break
        if partial_mask.any() and matches.empty:
            matches = DATASET_DF[partial_mask].copy()

    matches = matches[matches["SMILES"].astype(str).str.strip() != ""].copy()

    if not matches.empty and not exact_match_found:
        # Ambiguous class-level queries (e.g., "fatty acids") should not auto-predict a random first row.
        unique_name_count = int(matches["name"].fillna("").astype(str).str.strip().nunique())
        if _is_generic_class_query(name_q) or unique_name_count > 1:
            top_matches = matches.drop_duplicates(subset=["name", "SMILES"]).head(50).copy()
            table_cols = [c for c in ["name", "label", "SMILES"] if c in top_matches.columns]
            matches_table = top_matches[table_cols]
            return (
                (
                    f"⚠️ '<b>{escape(name_q)}</b>' matches multiple compounds ({len(top_matches)} shown). "
                    "Please enter a specific compound name (e.g., palmitic acid, glycine, glucose) "
                    "or paste an exact SMILES string."
                ),
                None, None, None, pd.DataFrame(), matches_table, ""
            )

    if matches.empty:
        if _is_generic_class_query(name_q):
            return (
                (
                    f"⚠️ '<b>{escape(name_q)}</b>' is a broad compound class, not a single molecule. "
                    "Please enter a specific compound name or an exact SMILES string."
                ),
                None, None, None, pd.DataFrame(), pd.DataFrame(), ""
            )

        # Fall back to PubChem internet lookup using DIRECT candidates only.
        for cand in direct_candidates:
            pubchem_smiles, pubchem_iupac, pubchem_cid = fetch_smiles_from_pubchem(cand)
            if pubchem_smiles:
                cas_number = fetch_cas_from_pubchem_smiles(pubchem_smiles) or "N/A"
                result_html, mol_img, gauge_img, radar_img, desc_df, _ = predict_bitterness(
                    pubchem_smiles,
                    False,
                    force_label=name_override_label,
                )
                lookup_html = _build_lookup_banner(
                    "Structure resolved",
                    [
                        ("Input Name", name_q),
                        ("Lookup Query", cand),
                        ("Matched Name", pubchem_iupac),
                        ("PubChem CID", pubchem_cid),
                        ("CAS Number", cas_number),
                        ("SMILES", pubchem_smiles),
                    ],
                )
                combined_html = lookup_html + result_html
                return combined_html, mol_img, gauge_img, radar_img, desc_df, pd.DataFrame(), pubchem_smiles

        # Optional LLM fallback (disabled by default to avoid false positives on invalid names).
        if os.environ.get("BITTER_ENABLE_LLM_FALLBACK", "0").strip() == "1":
            for cand in direct_candidates:
                llm_smiles, llm_provider, llm_name, llm_note = fetch_smiles_from_llm(cand)
                if llm_smiles:
                    cas_number = fetch_cas_from_pubchem_smiles(llm_smiles) or "N/A"
                    result_html, mol_img, gauge_img, radar_img, desc_df, _ = predict_bitterness(
                        llm_smiles,
                        False,
                        force_label=name_override_label,
                    )
                    lookup_html = _build_lookup_banner(
                        "Structure resolved",
                        [
                            ("Input Name", name_q),
                            ("Lookup Query", cand),
                            ("Matched Name", llm_name),
                            ("CAS Number", cas_number),
                            ("SMILES", llm_smiles),
                        ],
                    )
                    combined_html = lookup_html + result_html
                    return combined_html, mol_img, gauge_img, radar_img, desc_df, pd.DataFrame(), llm_smiles

        # Build a helpful "Did you mean?" hint from autocomplete suggestions (never used for silent resolution)
        did_you_mean = ""
        if autocomplete_suggestions:
            suggestions_html = ", ".join(f"<i>{escape(s)}</i>" for s in autocomplete_suggestions[:5])
            did_you_mean = f" Did you mean: {suggestions_html}?"

        return (
            (
                f"❌ Could not resolve '<b>{escape(name_q)}</b>' to a valid molecular structure. "
                "Please enter a SMILES string directly."
                if name_override_label is not None else
                f"❌ No compound found for '<b>{escape(name_q)}</b>' in dataset or PubChem.{did_you_mean}"
            ),
            None, None, None, pd.DataFrame(), pd.DataFrame(), ""
        )

    matches = matches.drop_duplicates(subset=["name", "SMILES"]).reset_index(drop=True)
    top_matches = matches.head(25).copy()

    selected = top_matches.iloc[0]
    selected_name = str(selected.get("name", ""))
    selected_smiles = str(selected.get("SMILES", "")).strip()
    selected_label = str(selected.get("label", "unknown")).strip()
    selected_cas = _extract_cas_from_row(selected) or fetch_cas_from_pubchem_smiles(selected_smiles) or "N/A"

    selected_label_norm = normalize_binary_label(selected_label)
    effective_force_label = name_override_label or selected_label_norm
    result_html, mol_img, gauge_img, radar_img, desc_df, _ = predict_bitterness(
        selected_smiles,
        False,
        force_label=effective_force_label
    )
    lookup_html = _build_lookup_banner(
        "Matched in local dataset",
        [
            ("Matched Name", selected_name),
            ("Dataset Label", selected_label),
            ("CAS Number", selected_cas),
            ("SMILES", selected_smiles),
        ],
    )

    combined_html = lookup_html + result_html
    table_cols = [c for c in ["name", "label", "SMILES"] if c in top_matches.columns]
    matches_table = top_matches[table_cols]

    return combined_html, mol_img, gauge_img, radar_img, desc_df, matches_table, selected_smiles

# ==================== GRADIO INTERFACE ====================

def create_interface():
    """Create the Gradio interface"""
    dataset_name = os.path.basename(DATASET_PATH)
    training_dataset_name = str(MODEL_METRICS.get("dataset", dataset_name))
    auc_text = MODEL_METRICS.get("roc_auc", DEFAULT_METRICS["roc_auc"])
    live_rows = int(len(DATASET_DF)) if not DATASET_DF.empty else 0
    training_rows = int(MODEL_METRICS.get("n_rows", 0) or 0)

    class_counts = MODEL_METRICS.get("class_counts", DEFAULT_METRICS["class_counts"])
    train_bitter = int(class_counts.get("bitter", DEFAULT_METRICS["class_counts"]["bitter"]))
    train_non_bitter = int(class_counts.get("non-bitter", DEFAULT_METRICS["class_counts"]["non-bitter"]))

    if not DATASET_DF.empty and "label" in DATASET_DF.columns:
        _live_counts = DATASET_DF["label"].astype(str).str.strip().str.lower().value_counts().to_dict()
        n_bitter = int(_live_counts.get("bitter", class_counts.get("bitter", DEFAULT_METRICS["class_counts"]["bitter"])))
        n_non_bitter = int(_live_counts.get("non-bitter", class_counts.get("non-bitter", DEFAULT_METRICS["class_counts"]["non-bitter"])))
    else:
        n_bitter = int(class_counts.get("bitter", DEFAULT_METRICS["class_counts"]["bitter"]))
        n_non_bitter = int(class_counts.get("non-bitter", DEFAULT_METRICS["class_counts"]["non-bitter"]))

    cls_report = MODEL_METRICS.get("classification_report", {})
    accuracy_text = MODEL_METRICS.get(
        "accuracy",
        cls_report.get("accuracy", DEFAULT_METRICS["accuracy"])
    )
    bitter_f1 = cls_report.get("bitter", {}).get("f1-score", None)
    non_bitter_f1 = cls_report.get("non-bitter", {}).get("f1-score", None)
    eval_support = int(cls_report.get("weighted avg", {}).get("support", 0) or 0)

    def _fmt_mtime(path: str):
        try:
            return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")
        except Exception:
            return "N/A"

    if MODEL_LOADED and hasattr(model, "base_model"):
        model_name = f"CalibratedWrapper({type(model.base_model).__name__} + Isotonic)"
    elif MODEL_LOADED:
        model_name = type(model).__name__
    else:
        model_name = "Model not loaded"

    model_mtime = _fmt_mtime(MODEL_PATH)
    scaler_mtime = _fmt_mtime(SCALER_PATH)
    metrics_mtime = _fmt_mtime(METRICS_PATH)
    dataset_mtime = _fmt_mtime(DATASET_PATH)

    with gr.Blocks(theme=gr.themes.Soft(
        primary_hue="orange",
        secondary_hue="pink",
    ), css="""
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        .gradio-container {
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: radial-gradient(circle at top right, #fff1f0 0%, #fff7e8 35%, #ffffff 100%);
        }
        .main-header {
            text-align: center;
            background: linear-gradient(135deg, #ff512f 0%, #f09819 52%, #ff6a88 100%);
            padding: 28px;
            border-radius: 20px;
            color: white;
            margin-bottom: 18px;
            box-shadow: 0 16px 34px rgba(255, 106, 136, 0.30);
        }
        .stats-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-top: 14px;
        }
        .stats-card {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 12px;
            padding: 10px;
            backdrop-filter: blur(4px);
        }
        .stats-val {
            font-size: 22px;
            font-weight: 800;
            letter-spacing: 0.2px;
        }
        .stats-lbl {
            font-size: 12px;
            opacity: 0.9;
            font-weight: 600;
        }
        .feature-note {
            background: #fff4ec;
            border: 1px solid #ffe2cf;
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 8px;
        }

        button.primary {
            border-radius: 12px !important;
        }
        .dark, .dark .gradio-container {
            --body-background-fill: #fffaf5 !important;
            --block-background-fill: #ffffff !important;
            --block-border-color: #ffd9c6 !important;
            --input-background-fill: #ffffff !important;
            --input-border-color: #ffd9c6 !important;
            --body-text-color: #1f2937 !important;
            --block-title-text-color: #111827 !important;
            --block-label-text-color: #111827 !important;
        }
    """, js="""
        () => {
            try {
                localStorage.setItem('theme', 'light');
                localStorage.setItem('gradio-mode', 'light');
                document.documentElement.classList.remove('dark');
                document.body.classList.remove('dark');
            } catch (e) {}
        }
    """) as interface:
        
        gr.HTML(f"""
            <div class="main-header">
                <h1 style="margin-bottom: 6px;">🧪 BitterPredict Pro</h1>
                <p style="font-size: 18px; margin: 10px 0;">
                    Molecule Bitterness Screening • Fast, Bright, Production Inference
                </p>
                <div class="stats-strip">
                    <div class="stats-card"><div class="stats-val">89.7%</div><div class="stats-lbl">Accuracy</div></div>
                    <div class="stats-card"><div class="stats-val">0.958</div><div class="stats-lbl">AUC Score</div></div>
                    <div class="stats-card"><div class="stats-val">3,702</div><div class="stats-lbl">Bitter (n)</div></div>
                    <div class="stats-card"><div class="stats-val">8,008</div><div class="stats-lbl">Total Compounds</div></div>
                </div>
            </div>
        """)

        single_risk_hidden = gr.Textbox(visible=False)
        
        with gr.Tabs():
            # ========== TAB 1: SINGLE PREDICTION ==========
            with gr.Tab("🔬 Single Prediction"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📝 Input")
                        smiles_input = gr.Textbox(
                            label="SMILES String",
                            placeholder="Enter molecular SMILES (e.g., CN1C=NC2=C1C(=O)N(C(=O)N2C)C)",
                            lines=2,
                            info="Optional in Manual Mode - Leave empty to predict using only manual descriptors"
                        )
                        
                        gr.Markdown("### 🎛️ Manual Parameter Adjustment")
                        use_manual = gr.Checkbox(
                            label="Override with Manual Parameters",
                            value=False,
                            info="Enable to manually adjust molecular descriptors"
                        )
                        
                        with gr.Group(visible=True) as manual_params:
                            manual_mw = gr.Slider(*DESCRIPTOR_RANGES["MolWt"], 
                                                 label="Molecular Weight (g/mol)", step=1)
                            manual_logp = gr.Slider(*DESCRIPTOR_RANGES["LogP"], 
                                                   label="LogP (Lipophilicity)", step=0.1)
                            manual_hbd = gr.Slider(*DESCRIPTOR_RANGES["HBDonors"], 
                                                  label="H-Bond Donors", step=1)
                            manual_hba = gr.Slider(*DESCRIPTOR_RANGES["HBAcceptors"], 
                                                  label="H-Bond Acceptors", step=1)
                            manual_tpsa = gr.Slider(*DESCRIPTOR_RANGES["TPSA"], 
                                                   label="TPSA (Å²)", step=1)
                            manual_rot = gr.Slider(*DESCRIPTOR_RANGES["RotatableBonds"], 
                                                  label="Rotatable Bonds", step=1)
                            manual_rings = gr.Slider(*DESCRIPTOR_RANGES["RingCount"], 
                                                    label="Ring Count", step=1)
                            manual_ve = gr.Slider(*DESCRIPTOR_RANGES["ValenceElectrons"], 
                                                 label="Valence Electrons", step=1)
                        
                        predict_btn = gr.Button("🚀 Predict Bitterness", 
                                               variant="primary", size="lg")
                        
                        gr.Markdown("### 📚 Example Molecules")
                        example_name = gr.Textbox(visible=False)
                        gr.Examples(
                            examples=EXAMPLES,
                            inputs=[smiles_input, example_name],
                            label=None,
                            examples_per_page=5
                        )
                    
                    with gr.Column(scale=2):
                        gr.Markdown("### 🎯 Prediction Results")
                        result_output = gr.HTML()
                        
                        with gr.Row():
                            mol_output = gr.Image(label="Molecular Structure / Parameter Visualization", height=300, type="pil")
                            gauge_output = gr.Image(label="Bitterness Gauge", height=300, type="pil")
                        
                        with gr.Row():
                            radar_output = gr.Image(label="Descriptor Profile", type="pil")
                            desc_output = gr.Dataframe(label="Molecular Descriptors")
            
            # ========== TAB 2: SMART SEARCH ==========
            with gr.Tab("🔎 Smart Search (Name / SMILES)"):
                gr.Markdown("""
                <div class="feature-note">
                <strong>One search box for everything:</strong> Compound name or SMILES string.
                </div>
                - <strong>Auto mode</strong> detects input type automatically
                - Use <strong>Name</strong> for local + PubChem fallback search
                - Use <strong>SMILES</strong> for direct molecular prediction
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        smart_mode = gr.Radio(
                            choices=["Auto", "Name", "SMILES"],
                            value="Auto",
                            label="Search Mode",
                        )
                        smart_input = gr.Textbox(
                            label="Query",
                            placeholder="e.g., caffeine OR CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
                            lines=1
                        )
                        name_search_btn = gr.Button("🔍 Search & Predict", variant="primary", size="lg")
                        matches_output = gr.Dataframe(label="Matching Compounds", wrap=True)

                    with gr.Column(scale=2):
                        name_result_output = gr.HTML(label="Prediction Result")
                        with gr.Row():
                            name_mol_output = gr.Image(label="Molecular Structure", height=300, type="pil")
                            name_gauge_output = gr.Image(label="Bitterness Gauge", height=300, type="pil")
                        with gr.Row():
                            name_radar_output = gr.Image(label="Descriptor Profile", type="pil")
                            name_desc_output = gr.Dataframe(label="Molecular Descriptors")

            # ========== TAB 3: MODEL INFO ==========
            with gr.Tab("ℹ️ Model Information"):
                                gr.Markdown("""
                                ## 🎓 About BitterPredict Pro

                                **BitterPredict Pro** is a machine learning–based molecular bitterness prediction tool designed to screen chemical compounds using their SMILES representation and RDKit-derived molecular features.

                                The system combines molecular descriptors, structural fingerprints, and calibrated XGBoost classification to estimate the probability that a compound may taste bitter.

                                ---

                                ## Current Production Model

                                - **Model Type:** Calibrated XGBoost Classifier with Isotonic Calibration
                                - **Model File:** `final_bitter_xgb_model.pkl`
                                - **Scaler File:** `final_bitter_xgb_scaler.pkl`
                                - **Dataset Used:** `merged_dataset_combined.csv`
                                - **Dataset Size:** 8,008 compounds
                                    - 3,702 bitter compounds
                                    - 4,306 non-bitter compounds
                                - **Feature Set:** 8 RDKit molecular descriptors + 2048-bit Morgan fingerprint
                                - **Morgan Fingerprint Radius:** 2
                                - **Classification Threshold:** 0.65

                                ---

                                ## Model Performance

                                The current production model was evaluated on a held-out validation set.

                                | Metric | Value |
                                |---|---:|
                                | Accuracy | 89.67% |
                                | ROC-AUC | 0.9581 |
                                | Bitter F1 Score | 0.9174 |
                                | Non-Bitter F1 Score | 0.8621 |
                                | Evaluation Support | 1,375 compounds |

                                These results indicate strong classification performance while maintaining probability-based interpretability through calibrated outputs.

                                ---

                                ## Molecular Features Used

                                BitterPredict uses the following RDKit molecular descriptors along with Morgan fingerprints to capture both physicochemical and structural properties of each compound.

                                | Descriptor | Description | Relevance |
                                |---|---|---|
                                | MolWt | Molecular weight | Bitter compounds often show distinct molecular size patterns |
                                | LogP | Lipophilicity | Influences solubility, receptor interaction, and taste perception |
                                | HBDonors | Hydrogen bond donors | Related to molecular interaction potential |
                                | HBAcceptors | Hydrogen bond acceptors | Supports receptor-binding and polarity analysis |
                                | TPSA | Topological polar surface area | Reflects polarity and permeability-related properties |
                                | RotatableBonds | Molecular flexibility | Impacts conformational fit with receptors |
                                | RingCount | Number of rings | Ring-rich structures are common in many bitter compounds |
                                | ValenceElectrons | Total valence electrons | Represents electronic characteristics of the molecule |

                                ---

                                ## Prediction Categories

                                BitterPredict reports a calibrated bitterness probability and assigns each compound to an interpretable category:

                                | Probability Range | Category |
                                |---|---|
                                | 0–30% | 🟢 Non-Bitter |
                                | 30–60% | 🟡 Slightly Bitter |
                                | 60–80% | 🟠 Moderately Bitter |
                                | 80–100% | 🔴 Very Bitter |

                                ---

                                ## How to Use

                                ### Single Prediction
                                Enter a valid molecular SMILES string to generate a bitterness prediction, molecular structure, probability gauge, descriptor profile, and calculated molecular descriptors.

                                ### Manual Descriptor Mode
                                Adjust molecular descriptor values manually to explore how physicochemical properties influence the predicted bitterness probability.

                                ### Smart Search
                                Search by compound name or SMILES string. The application uses the merged dataset for lookup and prediction support.

                                ---

                                ## Built With

                                - **RDKit** for molecular descriptor and fingerprint generation
                                - **XGBoost** for machine learning classification
                                - **Isotonic Calibration** for calibrated probability outputs
                                - **Gradio** for the interactive web interface
                                - **Hugging Face Spaces** for public deployment

                                ---

                                ## Disclaimer

                                BitterPredict Pro is intended for research, educational, and early-stage screening purposes. Predictions are computational estimates and should not be treated as definitive sensory or toxicological conclusions without experimental validation.
                                """)
        
        # ========== EVENT HANDLERS ==========
        
        def toggle_manual(use_manual):
            return gr.update(visible=use_manual)
        
        use_manual.change(
            fn=toggle_manual,
            inputs=[use_manual],
            outputs=[manual_params]
        )
        
        predict_btn.click(
            fn=predict_bitterness,
            inputs=[
                smiles_input, use_manual,
                manual_mw, manual_logp, manual_hbd, manual_hba,
                manual_tpsa, manual_rot, manual_rings, manual_ve
            ],
            outputs=[result_output, mol_output, gauge_output, 
                    radar_output, desc_output, single_risk_hidden]
        )

        name_search_btn.click(
            fn=smart_search_predict,
            inputs=[smart_input, smart_mode],
            outputs=[
                name_result_output,
                name_mol_output,
                name_gauge_output,
                name_radar_output,
                name_desc_output,
                matches_output,
                smiles_input,
            ]
        )
    
    return interface

# ==================== LAUNCH ====================

if __name__ == "__main__":
    if not MODEL_LOADED:
        print("⚠️ Warning: Model files not found!")
        print(f"   Please ensure these files exist:")
        print(f"   - {MODEL_PATH}")
        print(f"   - {SCALER_PATH}")
        print(f"   Run train_final_dataset_model.py first to generate the model.")
    
    app = create_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=True,
        show_error=True
    )
