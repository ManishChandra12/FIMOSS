import argparse
import pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from src.config import get_config
from src.utils import seed_everything, str2bool, load_model_tokenizer, PromptDataset

def parse_arguments():
    parser = argparse.ArgumentParser(description="Script for getting LLM predictions.")
    parser.add_argument('--model', type=str, help='Name of the model', default="microsoft/Phi-4-mini-instruct")
    parser.add_argument('--dataset', type=str, help='Name of the dataset: nq_open', required=True)
    parser.add_argument('--k', type=int, default=10,  help='Number of documents in the prompt')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--approach', type=str, default='kate', help='random, balanced, kate, if, labelflip, fimoss')
    parser.add_argument('--split', type=str, help='Split to run LLM inference on', default="test")
    args = parser.parse_args()
    return args

def main():
    args = parse_arguments()
    if args.approach != 'if':
        configs = get_config(args.dataset)
    else:
        configs = get_config(args.dataset, True)
    prompt_text = configs[2]
    classes = configs[4]
    model, tokenizer = load_model_tokenizer(args.model, '/scratch/manish/hf_cache/', 8)
    dataset = PromptDataset(f'processed/retrieved/{args.dataset}_{args.approach}_{args.split}.tsv', tokenizer, args.k, prompt_text, configs[3], configs[4])
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=10, pin_memory=True)

    print(f'Class tokens: {tuple([tokenizer.encode(clas, add_special_tokens=False) for clas in classes])}')
    class_idx = tuple([tokenizer.encode(clas, add_special_tokens=False)[0] for clas in classes])
   
    all_queries = list()
    all_answers = list()
    all_generated_answers = list()
    all_exemplars = list()
    all_attributes = list()
    with torch.no_grad():
        for idx, prompt_batch in enumerate(tqdm(dataloader)):
            prompts = prompt_batch['prompt']
            #prompts = tokenizer.apply_chat_template(prompts, tokenize=False, add_generation_prompt=True, padding='longest')
            enc = tokenizer(prompts, padding=True, truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt").to(model.device)
            enc = {ky: v.to(model.device) for ky, v in enc.items()}
            with torch.no_grad():
                result = model(**enc).logits
            result = result[:, -1, class_idx]
            result = F.softmax(result, dim=1)
            preds = torch.argmax(result, dim=-1).cpu()
            confidence = result[torch.arange(result.size(0)), prompt_batch['answer']].cpu()

            all_queries.extend(prompt_batch['query'])
            all_answers.extend(prompt_batch['answer'].tolist())
            all_generated_answers.extend(preds.tolist())
            all_exemplars.extend(prompt_batch['exemplars'])
            all_attributes.extend(prompt_batch['attribute'])
            #del enc
            if idx % 100 == 0: # Optional: Clear cache every 10 batches to prevent fragmentation
                torch.cuda.empty_cache()

    pd.DataFrame({"text": all_queries, "label": all_answers, "prediction": all_generated_answers, "attribute": all_attributes}).to_csv(f'processed/inferred/{args.dataset}_{args.approach}_{args.split}_{args.model.split("/")[1]}.tsv', sep='\t', index=False)

if __name__ == '__main__':
    seed_everything(10)
    main()
