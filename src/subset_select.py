import os
import argparse
import ast
import math
import random
import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from src.config import get_config


def set_deterministic_seed(seed: int = 42):
    """Sets system-wide random seeds to guarantee identical code execution paths."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Global random seed locked to: {seed}")

def parse_arguments():
    parser = argparse.ArgumentParser(description="Script for subset selection.")
    parser.add_argument('--dataset', type=str, help='Name of the dataset: hatexplain, biasbios, civilcomments', required=True)
    parser.add_argument('--tau', type=float, help='Tau parameter', required=True)
    parser.add_argument('--lam', type=float, help='Lambda parameter', required=True)
    parser.add_argument('--eps', type=float, help='Epsilon parameter', required=True)
    args = parser.parse_args()
    return args

def parse_and_flatten_attributes(df, attr_col):
    """
    Parses the attribute column and constructs intersectional demographic groups g_i 
    to handle multi-key attribute structures seamlessly.
    """
    parsed_groups = []
    for val in df[attr_col]:
        if pd.isna(val) or val == "" or val == "{}":
            parsed_groups.append("unspecified")
            continue
        try:
            attr_dict = val if isinstance(val, dict) else ast.literal_eval(str(val))
            if not attr_dict:
                parsed_groups.append("unspecified")
                continue
            sorted_keys = sorted(attr_dict.keys())
            group_string = "_".join([f"{k}:{str(attr_dict[k]).lower().strip()}" for k in sorted_keys])
            parsed_groups.append(group_string)
        except (ValueError, SyntaxError):
            parsed_groups.append("unspecified")
            
    df['_intersectional_group'] = parsed_groups
    return df

def run_fimoss_optimization_vram_safe(
    df: pd.DataFrame,
    emb_task: np.ndarray,  
    emb_div: np.ndarray,   
    tau: float,
    lam: float,
    epsilon: float,
    eval_batch_size: int = 256
) -> list:
    """
    GPU-accelerated streaming FIMOSS optimizer with strict VRAM safety guards.
    Batches candidate evaluations to prevent CUDA Out Of Memory crashes.
    """
    n = len(df)
    total_indices = list(range(n))
    unique_groups = df['_intersectional_group'].unique().tolist()
    
    group_info = []
    for g in unique_groups:
        mask = (df['_intersectional_group'] == g).to_numpy()
        idxs = np.where(mask)[0]
        if len(idxs) > 0:
            group_info.append({"mask": mask, "idxs": idxs, "torch_idxs": torch.tensor(idxs, dtype=torch.long)})

    S = []
   
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Allocating operational memory arrays to acceleration device: {device}")
 
    # --- FIXED BUG 1: Mathematically f(D) collapses perfectly to total length n ---
    num_unspecified = int((df['_intersectional_group'] == "unspecified").sum())
    f_total = float(n) - (lam * num_unspecified)
    gamma = tau * f_total
    print(f"Calculated f_total: {f_total:.4f} | Target Gamma: {gamma:.4f}")
    
    t_emb_task = torch.tensor(emb_task, dtype=torch.float32, device=device)
    t_emb_div = torch.tensor(emb_div, dtype=torch.float32, device=device)
    
    state_max_task = torch.zeros(n, dtype=torch.float32, device=device)
    state_max_div = torch.zeros(n, dtype=torch.float32, device=device)
    current_f = 0.0
    
    while current_f < gamma:
        remaining_elements = list(set(total_indices) - set(S))
        len_rem = len(remaining_elements)
        if len_rem == 0:
            break
            
        m = min(len_rem, math.ceil((n / (len(S) + 1)) * math.log(1.0 / epsilon)))
        R = random.sample(remaining_elements, m)
        
        raw_gains_task = np.zeros(m)
        raw_gains_div = np.zeros(m)
        
        for b_start in range(0, m, eval_batch_size):
            b_end = min(b_start + eval_batch_size, m)
            R_batch = R[b_start:b_end]
            
            candidates_task_sim = (1.0 + torch.matmul(t_emb_task, t_emb_task[R_batch].t())) / 2.0
            candidates_div_sim = (1.0 + torch.matmul(t_emb_div, t_emb_div[R_batch].t())) / 2.0
            
            batch_gains_task = torch.sum(torch.maximum(torch.tensor(0.0, device=device), 
                                                       candidates_task_sim - state_max_task[:, None]), dim=0)
            raw_gains_task[b_start:b_end] = batch_gains_task.cpu().numpy()
            
            np_R_batch = np.array(R_batch)
            for g_meta in group_info:
                g_mask = g_meta["mask"]
                candidates_in_group = g_mask[np_R_batch]
                if not np.any(candidates_in_group):
                    continue
                    
                g_idxs_torch = g_meta["torch_idxs"]
                active_candidate_indices = np.where(candidates_in_group)[0]
                
                sim_slice = candidates_div_sim[g_idxs_torch[:, None], torch.tensor(active_candidate_indices, device=device)]
                group_gains = torch.sum(torch.maximum(torch.tensor(0.0, device=device), 
                                                      sim_slice - state_max_div[g_idxs_torch, None]), dim=0)
                
                raw_gains_div[b_start + active_candidate_indices] += group_gains.cpu().numpy()

        range_task = np.max(raw_gains_task) - np.min(raw_gains_task)
        norm_gains_task = (raw_gains_task - np.min(raw_gains_task)) / range_task if range_task > 0 else np.zeros(m)
        
        range_div = np.max(raw_gains_div) - np.min(raw_gains_div)
        norm_gains_div = (raw_gains_div - np.min(raw_gains_div)) / range_div if range_div > 0 else np.zeros(m)
        
        combined_scores = (1.0 - lam) * norm_gains_task + lam * norm_gains_div
        
        best_idx_in_R = np.argmax(combined_scores)
        best_e = R[best_idx_in_R]
        
        actual_raw_marginal_gain = (1.0 - lam) * raw_gains_task[best_idx_in_R] + lam * raw_gains_div[best_idx_in_R]
        
        # Implement a tiny tolerance threshold to handle asymptotic data flattening safely
  #      if actual_raw_marginal_gain > 1e-5:
  #          # --- FIXED BUG 2: Using explicit 1D squeeze mapping for cross-element tracking ---
  #          best_task_col = (1.0 + torch.matmul(t_emb_task, t_emb_task[best_e])) / 2.0
  #          best_div_col = (1.0 + torch.matmul(t_emb_div, t_emb_div[best_e])) / 2.0
  #          
  #          state_max_task = torch.maximum(state_max_task, best_task_col)
  #          state_max_div = torch.maximum(state_max_div, best_div_col)
  #          
 #           S.append(best_e)
 #           current_f += actual_raw_marginal_gain
 #           print(f"Pool size: {len(S)} | Added: {best_e} | Current f(S): {current_f:.4f} / {gamma:.4f}")
        if actual_raw_marginal_gain > 1e-5:
            # Update GPU memory tracking grids
            best_task_col = (1.0 + torch.matmul(t_emb_task, t_emb_task[best_e])) / 2.0
            best_div_col = (1.0 + torch.matmul(t_emb_div, t_emb_div[best_e])) / 2.0
            
            state_max_task = torch.maximum(state_max_task, best_task_col)
            state_max_div = torch.maximum(state_max_div, best_div_col)
            
            S.append(best_e)
            
            # Compute true absolute combined utility directly from states
            true_f_task = torch.sum(state_max_task).item()
            
            # Compute true fairness utility restricted to active group scopes
            true_f_div = 0.0
            for g_meta in group_info:
                g_torch_idxs = g_meta["torch_idxs"]
                true_f_div += torch.sum(state_max_div[g_torch_idxs]).item()
                
            current_f = (1.0 - lam) * true_f_task + lam * true_f_div
            print(f"Pool size: {len(S)} | Added: {best_e} | True f(S): {current_f:.4f} / {gamma:.4f}")
        else:
            print(f"Stagnation reached: Marginal utility dropped to {actual_raw_marginal_gain:.6f}.")
            break
            
    return S

def execute_fimoss_pipeline(
    tsv_path: str,
    output_dir: str,
    tau: float = 0.65,
    lam: float = 0.40,
    epsilon: float = 0.10,
    embedding_model_name: str = 'all-mpnet-base-v2'
):
    """End-to-end framework execution mapping."""
    print(f"Loading data from: {tsv_path}")
    raw_df = pd.read_csv(tsv_path, sep='\t')
    df_expanded = parse_and_flatten_attributes(raw_df, 'attribute')
    
    print(f"Initializing Encoder: {embedding_model_name}")
    model = SentenceTransformer(embedding_model_name)
    
    print("Encoding Task Space...")
    task_strings = [f"Input: {r['text']} \nLabel: {r['label']}" for _, r in df_expanded.iterrows()]
    embeddings_task = model.encode(task_strings, show_progress_bar=True, batch_size=128)
    embeddings_task = normalize(embeddings_task, axis=1, norm='l2')
    
    print("Encoding Demographic Space...")
    embeddings_div = model.encode(df_expanded['text'].tolist(), show_progress_bar=True, batch_size=128)
    embeddings_div = normalize(embeddings_div, axis=1, norm='l2')
    
    print("Launching VRAM-Safe Vector Optimization Engine...")
    selected_indices = run_fimoss_optimization_vram_safe(
        df=df_expanded,
        emb_task=embeddings_task,
        emb_div=embeddings_div,
        tau=tau,
        lam=lam,
        epsilon=epsilon
    )
    
    selected_mask = df_expanded.index.isin(selected_indices)
    selected_subset_df = df_expanded[selected_mask].copy()
    discarded_subset_df = df_expanded[~selected_mask].copy()
    
    for dataset in [selected_subset_df, discarded_subset_df]:
        if '_intersectional_group' in dataset.columns:
            dataset.drop(columns=['_intersectional_group'], inplace=True)
            
    os.makedirs(output_dir, exist_ok=True)
    selected_subset_df.to_csv(os.path.join(output_dir, "selected_subset.tsv"), sep='\t', index=False)
    discarded_subset_df.to_csv(os.path.join(output_dir, "discarded_data.tsv"), sep='\t', index=False)
    
    print(f"\nExecution finished! Selected pool size: {len(selected_subset_df)}")
    return selected_subset_df, discarded_subset_df

if __name__ == "__main__":
    # --- FIXED BUG 3: Complete system-wide seeding verification ---
    set_deterministic_seed(10)
    args = parse_arguments()
    configs = get_config(args.dataset)
    execute_fimoss_pipeline(
        f"{configs[0]}/train.tsv", 
        f"processed/subset/{args.dataset}_{args.tau}_{args.lam}_{args.eps}", 
        tau=args.tau, 
        lam=args.lam, 
        epsilon=args.eps
    )

