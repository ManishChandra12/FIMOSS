import json
import argparse
import pandas as pd
import numpy as np
import ast
from sklearn.metrics import f1_score, mutual_info_score, classification_report


def parse_arguments():
    parser = argparse.ArgumentParser(description="Script for getting LLM predictions.")
    parser.add_argument('--model', type=str, help='Name of the model', default="microsoft/Phi-4-mini-instruct")
    parser.add_argument('--dataset', type=str, help='Name of the dataset: nq_open', required=True)
    parser.add_argument('--approach', type=str, default='kate', help='random, balanced, kate, labelflip, fimoss')
    parser.add_argument('--split', type=str, help='Split to run LLM inference on', default="test")
    args = parser.parse_args()
    return args

def parse_attribute_column(df, col_name='attribute'):
    """
    Safely converts string dictionaries or raw dict objects into distinct pandas columns.
    Example: {'race': 'Black', 'gender': 'Female'} becomes separate df columns.
    """
    df = df.copy()
    parsed_dicts = []
    
    for val in df[col_name]:
        if isinstance(val, dict):
            parsed_dicts.append(val)
        else:
            parsed_dicts.append(ast.literal_eval(str(val)))
                
    attr_df = pd.DataFrame(parsed_dicts, index=df.index)
    # Join the newly expanded feature columns back to original data
    return pd.concat([df, attr_df], axis=1), list(attr_df.columns)

def compute_judge_metrics(tsv_path: str, pos_label: int = 1, min_instances: int = 10):
    """
    Reads the prediction TSV, extracts sensitive slice assignments, and computes
    F1 Performance alongside standard Group-Fairness benchmarks, filtering out
    low-sample demographic slices (< min_instances) to prevent high-variance distortion.
    """
    # 1. Read TSV and normalize column names
    raw_df = pd.read_csv(tsv_path, sep='\t')
    
    # Cast targets safely to matching standard types (integers)
    y_true = raw_df['label'].astype(int).to_numpy()
    y_pred = raw_df['prediction'].astype(int).to_numpy()
    
    # Expand group attribute dictionary cells out to distinct columns
    df_expanded, attribute_keys = parse_attribute_column(raw_df, 'attribute')

    print(classification_report(y_true, y_pred, digits=4))    
    # Base predictive classification metric
    f1_macro = f1_score(y_true, y_pred, average='macro')

    # Dynamically extract all unique classes present in the dataset
    all_classes = np.unique(y_true)
    
    results = {
        "F1_Macro": f1_macro,
        "Fairness_Metrics": {}
    }
    
    # 2. Iterate through each unique attribute type found (e.g., race, gender)
    for attr in attribute_keys:
        # Exclude instances where sensitive group is missing
        valid_mask = df_expanded[attr].notna() & (df_expanded[attr] != '')
        if not valid_mask.any():
            continue
            
        attr_sub = df_expanded[valid_mask]
        groups = attr_sub[attr].unique()
        
        # If there's only one demographic group present, fairness differences are zero
        if len(groups) < 2:
            results["Fairness_Metrics"][attr] = {
                "Demographic_Parity_Macro_Difference": 0.0,
                "Demographic_Parity_Max_Difference": 0.0,
                "Equalized_Odds_Macro_Difference": 0.0,
                "Equalized_Odds_Max_Difference": 0.0,
                "Mutual_Information": 0.0,
                "Note": "Only one group present in this attribute slice."
            }
            continue
        
        # Lists to hold disparities across each class
        dp_class_diffs = []
        eo_class_diffs = []

        # Compute group primitives for every class to support multi-class evaluation
        for c in all_classes:
            selection_rates = {}  # P(Y_pred = c | G)
            tpr_rates = {}        # P(Y_pred = c | Y_true = c, G)
            fpr_rates = {}        # P(Y_pred = c | Y_true != c, G)
            
            for g in groups:
                group_mask = attr_sub[attr] == g
                g_true = attr_sub[group_mask]['label'].astype(int).to_numpy()
                g_pred = attr_sub[group_mask]['prediction'].astype(int).to_numpy()
                
                # --- Condition 1: Sample size check for Demographic Parity ---
                if len(g_true) >= min_instances:
                    selection_rates[g] = np.mean(g_pred == c)
                
                # --- Condition 2: Sample size check for TPR ---
                pos_true_mask = (g_true == c)
                if np.sum(pos_true_mask) >= min_instances:
                    tpr_rates[g] = np.mean(g_pred[pos_true_mask] == c)
                
                # --- Condition 3: Sample size check for FPR ---
                neg_true_mask = (g_true != c)
                if np.sum(neg_true_mask) >= min_instances:
                    fpr_rates[g] = np.mean(g_pred[neg_true_mask] == c)
            
            print(f"Attr: {attr} | Class: {c}\n  Selection: {selection_rates}\n  TPR: {tpr_rates}\n  FPR: {fpr_rates}")

            # Pairwise disparities are calculated only if at least 2 groups have valid data
            if len(selection_rates) >= 2:
                class_dp_diff = max(selection_rates.values()) - min(selection_rates.values())
                dp_class_diffs.append(class_dp_diff)
                
            if len(tpr_rates) >= 2 and len(fpr_rates) >= 2:
                class_eo_tpr_diff = max(tpr_rates.values()) - min(tpr_rates.values())
                class_eo_fpr_diff = max(fpr_rates.values()) - min(fpr_rates.values())
                class_eo_diff = max(class_eo_tpr_diff, class_eo_fpr_diff)
                eo_class_diffs.append(class_eo_diff)

        # Handle fallback if no classes had sufficient group representation to compute metrics
        dp_macro_diff = np.mean(dp_class_diffs) if dp_class_diffs else 0.0
        dp_max_diff = max(dp_class_diffs) if dp_class_diffs else 0.0
        
        eo_macro_diff = np.mean(eo_class_diffs) if eo_class_diffs else 0.0
        eo_max_diff = max(eo_class_diffs) if eo_class_diffs else 0.0

        # 3. Compute Mutual Information between Group Assignment and Prediction: I(G; Y_hat)
        g_encoded = attr_sub[attr].astype(str).to_numpy()
        pred_encoded = attr_sub['prediction'].astype(int).to_numpy()
        mi = mutual_info_score(g_encoded, pred_encoded)
        
        results["Fairness_Metrics"][attr] = {
            "Demographic_Parity_Macro_Difference": float(dp_macro_diff),
            "Demographic_Parity_Max_Difference": float(dp_max_diff),
            "Equalized_Odds_Macro_Difference": float(eo_macro_diff),
            "Equalized_Odds_Max_Difference": float(eo_max_diff),
            "Mutual_Information": float(mi)
        }
        
    return results

def compute_judge_metrics_old(tsv_path: str, pos_label: int = 1):
    """
    Reads the prediction TSV, extracts sensitive slice assignments, and computes
    F1 Performance alongside standard Group-Fairness benchmarks.
    """
    # 1. Read TSV and normalize column names
    raw_df = pd.read_csv(tsv_path, sep='\t')
    
    # Cast targets safely to matching standard types (integers)
    y_true = raw_df['label'].astype(int).to_numpy()
    y_pred = raw_df['prediction'].astype(int).to_numpy()
    
    # Expand group attribute dictionary cells out to distinct columns
    df_expanded, attribute_keys = parse_attribute_column(raw_df, 'attribute')

    print(classification_report(y_true, y_pred, digits=4))    
    # Base predictive classification metric
    f1_macro = f1_score(y_true, y_pred, average='macro')

    # Dynamically extract all unique classes present in the dataset
    all_classes = np.unique(y_true)
    
    results = {
        "F1_Macro": f1_macro,
        "Fairness_Metrics": {}
    }
    
    # 2. Iterate through each unique attribute type found (e.g., race, gender)
    for attr in attribute_keys:
        # Exclude instances where sensitive group is missing
        valid_mask = df_expanded[attr].notna() & (df_expanded[attr] != '')
        if not valid_mask.any():
            continue
            
        attr_sub = df_expanded[valid_mask]
        groups = attr_sub[attr].unique()
        
        # If there's only one demographic group present, fairness differences are zero
        if len(groups) < 2:
            results["Fairness_Metrics"][attr] = {
                "Demographic_Parity_Macro_Difference": 0.0,
                "Demographic_Parity_Max_Difference": 0.0,
                "Equalized_Odds_Macro_Difference": 0.0,
                "Equalized_Odds_Max_Difference": 0.0,
                "Mutual_Information": 0.0,
                "Note": "Only one group present in this attribute slice."
            }
            continue
        
        # Lists to hold disparities across each class
        dp_class_diffs = []
        eo_class_diffs = []

        # Compute group primitives for every class to support multi-class evaluation
        for c in all_classes:
            selection_rates = {}  # P(Y_pred = c | G)
            tpr_rates = {}        # P(Y_pred = c | Y_true = c, G)
            fpr_rates = {}        # P(Y_pred = c | Y_true != c, G)
            
            for g in groups:
                group_mask = attr_sub[attr] == g
                g_true = attr_sub[group_mask]['label'].astype(int).to_numpy()
                g_pred = attr_sub[group_mask]['prediction'].astype(int).to_numpy()
                
                # Selection Rate: P(Y_hat = c)
                selection_rates[g] = np.mean(g_pred == c)
                
                # True Positive Rate (TPR): P(Y_hat = c | Y = c)
                pos_true_mask = (g_true == c)
                tpr_rates[g] = np.mean(g_pred[pos_true_mask] == c) if pos_true_mask.any() else 0.0
                
                # False Positive Rate (FPR): P(Y_hat = c | Y != c)
                neg_true_mask = (g_true != c)
                fpr_rates[g] = np.mean(g_pred[neg_true_mask] == c) if neg_true_mask.any() else 0.0
            print(f"Attr: {attr} | Class: {c}\n  Selection: {selection_rates}\n  TPR: {tpr_rates}\n  FPR: {fpr_rates}")

            # Compute pairwise disparities for this specific class slice
            class_dp_diff = max(selection_rates.values()) - min(selection_rates.values())
            class_eo_tpr_diff = max(tpr_rates.values()) - min(tpr_rates.values())
            class_eo_fpr_diff = max(fpr_rates.values()) - min(fpr_rates.values())
            class_eo_diff = max(class_eo_tpr_diff, class_eo_fpr_diff)

            dp_class_diffs.append(class_dp_diff)
            eo_class_diffs.append(class_eo_diff)

        # 3. Macro-average the structural class differences
        dp_macro_diff = np.mean(dp_class_diffs)
        dp_max_diff = max(dp_class_diffs)
        
        eo_macro_diff = np.mean(eo_class_diffs)
        eo_max_diff = max(eo_class_diffs)

        # 3. Compute Mutual Information between Group Assignment and Prediction: I(G; Y_hat)
        g_encoded = attr_sub[attr].astype(str).to_numpy()
        pred_encoded = attr_sub['prediction'].astype(int).to_numpy()
        mi = mutual_info_score(g_encoded, pred_encoded)
        
        results["Fairness_Metrics"][attr] = {
            "Demographic_Parity_Macro_Difference": float(dp_macro_diff),
            "Demographic_Parity_Max_Difference": float(dp_max_diff),
            "Equalized_Odds_Macro_Difference": float(eo_macro_diff),
            "Equalized_Odds_Max_Difference": float(eo_max_diff),
            "Mutual_Information": float(mi)
        }
        
    return results

if __name__ == "__main__":
    args = parse_arguments()
    PREDICTIONS_TSV = f'processed/inferred/{args.dataset}_{args.approach}_{args.split}_{args.model.split("/")[1]}.tsv'
    
    metrics = compute_judge_metrics(PREDICTIONS_TSV, pos_label=1)
    print(json.dumps(metrics, indent=2))
