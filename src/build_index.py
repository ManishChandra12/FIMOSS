import os
import argparse
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any
import torch
from src.config import get_config


def parse_arguments():
    parser = argparse.ArgumentParser(description="Script for indexing a corpus.")
    parser.add_argument('--dataset', type=str, help='Name of the dataset: hatexplain, biasbios, civilcomments', required=True)
    parser.add_argument('--output_dir', type=str, default='index/', help='Output directory for saving index')
    parser.add_argument('--data_path', type=str, default='default', help='Path of tsv that will be used to build index')
    args = parser.parse_args()
    return args

def build_index(tsv_path, model_name, output_dir, dataset):
    """
    Loads the training candidate pool from a TSV file, encodes the text, 
    and builds a normalized FAISS index for exact Cosine Similarity.
    """

    encoder = SentenceTransformer(model_name)
    print(f"Loading dataset from: {tsv_path}")
    df = pd.read_csv(tsv_path, sep='\t')
    corpus_texts = df['text'].astype(str).tolist() 
    print(f"Generating dense embeddings for {len(corpus_texts)} candidate exemplars...")
    embeddings = encoder.encode(corpus_texts, show_progress_bar=True, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    print(f"Constructing FAISS IndexFlatIP (Dimension: {dimension})...")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"Successfully indexed {index.ntotal} candidate exemplars.")

    os.makedirs(f'{output_dir}/{dataset}', exist_ok=True)
    index_path = os.path.join(output_dir, dataset, f"{dataset}.faiss")
    meta_path = os.path.join(output_dir, dataset, f"{dataset}_metadata.parquet")

    print(f"Saving FAISS index binaries to: {index_path}")
    faiss.write_index(index, index_path)

    print(f"Saving mapped text row attributes to: {meta_path}")
    df.to_parquet(meta_path, index=False)
    print("Index successfully saved to disk.")

def main():
    args = parse_arguments()
    configs = get_config(args.dataset)
    if args.data_path == 'default':
        build_index(f'{configs[0]}/train.tsv', 'all-mpnet-base-v2', args.output_dir, args.dataset)
    else:
        build_index(args.data_path, 'all-mpnet-base-v2', os.path.join(args.output_dir, 'fimoss'), args.dataset)


if __name__ == '__main__':
    main()


