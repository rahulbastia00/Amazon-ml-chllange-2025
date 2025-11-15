import torch
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import numpy as np
import lightgbm as lgb
import faiss
import os
import warnings
import time

warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
MODEL_NAME = "openai/clip-vit-large-patch14-336"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ARTIFACT_PATH = "../artifacts" # Path to your artifacts folder
K_NEIGHBORS = 20 # The K value you used in your GNN notebook
IMAGE_SIZE = 336 # From your CLIP notebook (336x336)

print(f"Using device: {DEVICE}")

# --- 2. LOAD ALL MODELS AND ARTIFACTS ---
print("Loading all models and artifacts... This may take a moment.")

try:
    # --- Stage 1 Model (CLIP) ---
    print(f"Loading CLIP model: {MODEL_NAME}...")
    CLIP_PROCESSOR = CLIPProcessor.from_pretrained(MODEL_NAME)
    CLIP_MODEL = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    
    # --- Stage 2 Artifacts (k-NN) ---
    print(f"Loading GNN features from {os.path.join(ARTIFACT_PATH, 'gnn_smoothed_features_all.npy')}...")
    GNN_FEATURES_ALL = np.load(
        os.path.join(ARTIFACT_PATH, 'gnn_smoothed_features_all.npy'), 
        mmap_mode='r' # Use mmap_mode for memory efficiency
    )
    
    print(f"Loading FAISS index from {os.path.join(ARTIFACT_PATH, 'knn.index')}...")
    FAISS_INDEX = faiss.read_index(os.path.join(ARTIFACT_PATH, 'knn.index'))

    # --- Stage 3 Model (LGBM) ---
    print(f"Loading LGBM model from {os.path.join(ARTIFACT_PATH, 'lgbm_fold_5_LAST_ONLY.txt')}...")
    LGBM_MODEL = lgb.Booster(
        model_file=os.path.join(ARTIFACT_PATH, 'lgbm_fold_5_LAST_ONLY.txt')
    )
    
    print("✅ All models and artifacts loaded successfully.")

except FileNotFoundError as e:
    print(f"\n❌ ERROR: File not found. Make sure all artifacts are in the '{ARTIFACT_PATH}' folder.")
    print(f"Missing file: {e.filename}")
    exit()
except Exception as e:
    print(f"Error loading models. Do you have an internet connection and all libraries installed? {e}")
    exit()


# --- 3. PIPELINE FUNCTIONS ---

def run_stage1_clip(image_path, text_string):
    """
    Takes a raw image path and text string, returns two feature vectors.
    """
    try:
        image = Image.open(image_path).convert('RGB')
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None, None

    inputs = CLIP_PROCESSOR(
        text=[text_string],
        images=[image],
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = CLIP_MODEL(**inputs)
        img_emb = outputs.image_embeds
        txt_emb = outputs.text_embeds
        img_emb /= img_emb.norm(p=2, dim=-1, keepdim=True)
        txt_emb /= txt_emb.norm(p=2, dim=-1, keepdim=True)
    
    img_emb_np = img_emb.cpu().numpy()
    txt_emb_np = txt_emb.cpu().numpy()
    
    # Feature for Stage 3 (Concatenated)
    clip_features_concat = np.concatenate([img_emb_np, txt_emb_np], axis=1)
    
    # Feature for Stage 2 (Averaged & Normalized)
    clip_features_avg = 0.5 * img_emb_np + 0.5 * txt_emb_np
    norm = np.linalg.norm(clip_features_avg, axis=1, keepdims=True)
    clip_features_avg_norm = clip_features_avg / (norm + 1e-8)
    
    return clip_features_concat, clip_features_avg_norm

def run_stage2_gnn_approx(clip_features_avg):
    """
    Takes the averaged CLIP vector, finds K-Nearest-Neighbors,
    and returns their averaged GNN features.
    """
    # 1. Search FAISS index for K neighbors
    D, I = FAISS_INDEX.search(clip_features_avg.astype(np.float32), K_NEIGHBORS)
    
    # 2. Get the indices of the neighbors
    neighbor_indices = I[0]
    
    # 3. Look up the GNN features for these neighbors
    neighbor_features = GNN_FEATURES_ALL[neighbor_indices]
    
    # 4. Average them to get the approximate feature vector
    approx_gnn_features = np.mean(neighbor_features, axis=0, keepdims=True)
    
    return approx_gnn_features

def run_stage3_prediction(clip_features_concat, gnn_features_approx):
    """
    Combines features, predicts price, and post-processes.
    """
    # 1. Create final feature vector (1, 1536 + 256 = 1, 1792)
    final_features = np.concatenate([clip_features_concat, gnn_features_approx], axis=1)
    
    # 2. Predict (log-scale)
    predictions_log = LGBM_MODEL.predict(final_features)
    
    # 3. Post-process: Convert back from log(1+p) to price
    predictions_price = np.expm1(predictions_log)
    
    # 4. Ensure non-negative
    return max(0.0, predictions_price[0])


# --- 4. RUN THE FULL PIPELINE ---
if __name__ == "__main__":
    
    # --- !! REPLACE THESE WITH YOUR TEST DATA !! ---
    # Put your image in the main 'price_pipeline' folder
    TEST_IMAGE_PATH = "../data/images/loreal_lipstick.png" 
    TEST_DESCRIPTION = "L'Oréal Paris Liquid Lipstick, Intense Colour, Longwear Matte Formula with Hyaluronic Acid, Transfer- and Smudge-Resistant, Infallible Matte Resistance, Shade: 115 Snooze Your Alarm"
    # ------------------------------------------------
    
    print("\n" + "="*50)
    print(f"Running full pipeline for:")
    print(f"  Image: {TEST_IMAGE_PATH}")
    print(f"  Text: {TEST_DESCRIPTION}")
    print("="*50)

    start_time = time.time()
    
    # Stage 1: Get CLIP features
    print("Stage 1: Running CLIP model...")
    s1_start = time.time()
    concat_feats, avg_feats = run_stage1_clip(TEST_IMAGE_PATH, TEST_DESCRIPTION)
    print(f"  > Stage 1 complete in {time.time() - s1_start:.2f}s")
    
    if concat_feats is not None:
        # Stage 2: Approximate GNN features
        print("Stage 2: Running k-NN feature approximation...")
        s2_start = time.time()
        gnn_feats = run_stage2_gnn_approx(avg_feats)
        print(f"  > Stage 2 complete in {time.time() - s2_start:.2f}s")

        # Stage 3: Predict Price
        print("Stage 3: Running LGBM price prediction...")
        s3_start = time.time()
        final_price = run_stage3_prediction(concat_feats, gnn_feats)
        print(f"  > Stage 3 complete in {time.time() - s3_start:.2f}s")
        
        print("\n" + "="*50)
        print(f"🎉 FINAL PREDICTED PRICE: ${final_price:.2f}")
        print(f"Total pipeline time: {time.time() - start_time:.2f}s")
        print("="*50)
    
    else:
        print("Pipeline failed. Could not process image.")