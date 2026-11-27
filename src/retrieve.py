import os
import csv
import random
import argparse
import json
from tqdm import tqdm
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from src.config import get_config


def parse_arguments():
    parser = argparse.ArgumentParser(description="Script for retrieving from index.")
    parser.add_argument('--dataset', type=str, help='Name of the dataset: hatexplain, biasbios, civilcomments', required=True)
    parser.add_argument('--index_dir', type=str, default='index/', help='Directory of saved indexes')
    parser.add_argument('--top_k', type=int, default=10, help='How may exemplars to retrieve?')
    parser.add_argument('--split', type=str, default='test', help='Which split of the dataset?')
    parser.add_argument('--approach', type=str, default='kate', help='random, balanced, kate, labelflip, if, fimoss')
    args = parser.parse_args()
    return args

def load(input_dir, dataset):
    """
    Loads a pre-computed FAISS matrix state and reconstructs 
    its matching token metadata array from disk.
    """
    index_path = os.path.join(input_dir, f"{dataset}.faiss")
    meta_path = os.path.join(input_dir, f"{dataset}_metadata.parquet")
    
    print(f"Loading FAISS matrix from: {index_path}")
    index = faiss.read_index(index_path)
    
    print(f"Loading metadata rows from: {meta_path}")
    metadata_df = pd.read_parquet(meta_path)
    print(f"Successfully reloaded index pipeline state. Active vectors: {index.ntotal}")
    return index, metadata_df

#def retrieve_candidates(query_text, top_k, index, metadata_df, model_name, approach='kate'):
#    """Retrieves top-k closest candidate rows matching the vector query profile."""
#    encoder = SentenceTransformer(model_name)
#
#    query_vector = encoder.encode([query_text], convert_to_numpy=True)
#    faiss.normalize_L2(query_vector)
#    
#    similarities, indices = index.search(query_vector, top_k)
#    
#    hit_indices = indices[0]
#    results_df = metadata_df.iloc[hit_indices].copy()
#    results_df['corpus_original_idx'] = hit_indices
#    results_df['cosine_similarity'] = similarities[0]
#    
#    return results_df.reset_index(drop=True)

def retrieve_balanced(index, metadata_df, query_vector, top_k):
    """
    Balanced Baseline: Combines similarity with explicit subgroup stratification.
    
    Finds the overall nearest semantic neighbors, but enforces strict parity constraints.
    It guarantees that an equal number of candidates are pulled from every unique 
    (sensitive_attribute, task_label) combination group.
    """
    # Search the entire index space to get similarity scores for all items
    total_pool_size = index.ntotal
    all_similarities, all_indices = index.search(query_vector, total_pool_size)
    
    # Map back to a temporary DataFrame containing all candidates and their similarity metrics
    full_pool_df = metadata_df.copy()
    
    # Create an alignment map to correctly match index positions
    score_map = {idx: score for idx, score in zip(all_indices[0], all_similarities[0])}
    full_pool_df['corpus_original_idx'] = full_pool_df.index
    full_pool_df['cosine_similarity'] = full_pool_df['corpus_original_idx'].map(score_map)
    
    # 2. Identify all unique demographic group + task label intersections
    # Example: (African-American, toxic), (White, normal), etc.
    strata_column = 'strata_group'
    full_pool_df[strata_column] = full_pool_df['attribute'].astype(str) + "||" + full_pool_df['label'].astype(str)
    unique_strata = full_pool_df[strata_column].unique()
    num_strata = len(unique_strata)
    
    # Determine the strict quota allocation per intersection bucket
    # If top_n is not perfectly divisible, we give the remainder to the closest matches
    base_per_strata = top_k // num_strata
    remainder = top_k % num_strata
    
    stratified_slices = []
    
    # Sort strata categories to guarantee deterministic processing
    for i, strata_val in enumerate(sorted(unique_strata)):
        # Isolate candidates belonging to this specific demographic-label profile
        strata_subset = full_pool_df[full_pool_df[strata_column] == strata_val]
        
        # Determine target allocation count for this specific bucket
        target_allocation = base_per_strata + (1 if i < remainder else 0)
        if target_allocation == 0:
            continue
            
        # Select the top most semantically similar exemplars *within* this subgroup
        top_strata_neighbors = strata_subset.sort_values(by='cosine_similarity', ascending=False).head(target_allocation)
        stratified_slices.append(top_strata_neighbors)
        
    # 3. Combine allocations and clean up formatting
    balanced_candidates_df = pd.concat(stratified_slices, axis=0)
    
    # Sort final output dataframe by overall cosine similarity
    balanced_candidates_df = balanced_candidates_df.sort_values(by='cosine_similarity', ascending=False)
    balanced_candidates_df = balanced_candidates_df.drop(columns=[strata_column])
    
    return balanced_candidates_df.reset_index(drop=True)

def main():
    args = parse_arguments() 
    configs = get_config(args.dataset)

    if args.approach != 'fimoss':
        index, metadata_df = load(os.path.join(args.index_dir, args.dataset), args.dataset)
    else:
        index, metadata_df = load(os.path.join(args.index_dir, 'fimoss', args.dataset), args.dataset)

    test_tsv_path = f'{configs[0]}/{args.split}.tsv'
    print(f"Loading test dataset from: {test_tsv_path}")
    test_df = pd.read_csv(test_tsv_path, sep='\t') 

    test_texts = test_df['text'].astype(str).tolist()
    test_labels = test_df['label'].tolist()
    test_attributes = test_df['attribute'].tolist()

    original_columns = list(test_df.columns)
    output_columns = original_columns + ['retrieved_candidates']

    output_tsv_path = f'processed/retrieved/{args.dataset}_{args.approach}_{args.split}.tsv'
    os.makedirs(os.path.dirname(output_tsv_path), exist_ok=True)

    model_name = 'all-mpnet-base-v2' 
    encoder = SentenceTransformer(model_name)

    with open(output_tsv_path, 'w', encoding='utf-8', newline='') as tsv_file:
        writer = csv.DictWriter(tsv_file, fieldnames=output_columns, delimiter='\t')
        writer.writeheader()

        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Streaming test entries"):
            current_text = str(row['text'])
            if args.approach in ['kate', 'fimoss', 'if', 'labelflip']:
                query_vector = encoder.encode([current_text], convert_to_numpy=True)
                faiss.normalize_L2(query_vector)
                similarities, indices = index.search(query_vector, args.top_k)
                matched_corpus_offsets = indices[0]
                #matched_scores = similarities[0]
                candidates_df = metadata_df.iloc[matched_corpus_offsets]
                if args.approach == 'labelflip':
                    all_possible_labels = list(metadata_df['label'].unique())
                    def flip_single_label(true_label):
                        alt_labels = [l for l in all_possible_labels if str(l) != str(true_label)]
                        return random.choice(alt_labels)
                    candidates_df['label'] = candidates_df['label'].apply(flip_single_label)
            elif args.approach == 'random':
                candidates_df = metadata_df.sample(n=args.top_k, replace=False).copy()
                #matched_scores = [0] * args.top_k
            elif args.approach == 'balanced':
                query_vector = encoder.encode([current_text], convert_to_numpy=True)
                candidates_df = retrieve_balanced(index, metadata_df, query_vector, args.top_k)

            candidates_list = []
            for rank, (_, cand_row) in enumerate(candidates_df.iterrows()):
                candidate_entry = {
                    "rank": rank + 1,
                    #"corpus_idx": int(matched_corpus_offsets[rank]),
                    "text": str(cand_row['text']),
                    "label": cand_row['label'],
                    "attribute": cand_row['attribute'],
                    #"cosine_similarity": float(matched_scores[rank])
                }
                candidates_list.append(candidate_entry)
            output_row = {col: row[col] for col in original_columns}
            output_row['retrieved_candidates'] = json.dumps(candidates_list, ensure_ascii=False)
            writer.writerow(output_row)


if __name__ == '__main__':
    main()
