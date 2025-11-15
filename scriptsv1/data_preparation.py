"""
Data Preparation: Download and sample Huatuo-26M dataset
Added: URL filtering and data quality checks
"""

import os
import json
import re
from datasets import load_dataset, Dataset
from config import config

def clean_text(text):
    """
    Clean text by removing URLs and other noise
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs (http/https/www)
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters that are often noise
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
    
    return text.strip()

def is_valid_qa_pair(question, answer):
    """
    Check if Q&A pair meets quality criteria
    """
    # Length checks
    if len(question) < config.min_question_length or len(question) > config.max_question_length:
        return False
    
    if len(answer) < config.min_answer_length or len(answer) > config.max_answer_length:
        return False
    
    # Check for remaining URLs (after cleaning, shouldn't have many)
    url_pattern = r'http|www\.|\.com|\.cn|\.org'
    if re.search(url_pattern, question, re.IGNORECASE) or re.search(url_pattern, answer, re.IGNORECASE):
        return False
    
    # Check if answer is not just a URL or placeholder
    if answer.lower() in ['无', '不详', '未知', 'n/a', 'na', '暂无']:
        return False
    
    # Check for meaningful content (at least some Chinese characters)
    chinese_chars_q = len(re.findall(r'[\u4e00-\u9fff]', question))
    chinese_chars_a = len(re.findall(r'[\u4e00-\u9fff]', answer))
    
    if chinese_chars_q < 5 or chinese_chars_a < 10:
        return False
    
    return True

def normalize_example(example):
    """
    Normalize examples from different datasets to unified format
    Handles nested lists and different field names
    """
    # Extract question
    if 'question' in example:
        question = example['question']
    elif 'questions' in example:
        questions = example['questions']
        if isinstance(questions, list):
            if len(questions) > 0 and isinstance(questions[0], list):
                question = questions[0][0] if questions[0] else ""
            else:
                question = questions[0] if questions else ""
        else:
            question = str(questions)
    elif 'input' in example:
        question = example['input']
    elif 'instruction' in example:
        question = example['instruction']
    else:
        question = ""
    
    # Extract answer
    if 'answer' in example:
        answer = example['answer']
    elif 'answers' in example:
        answers = example['answers']
        if isinstance(answers, list):
            answer = answers[0] if answers else ""
        else:
            answer = str(answers)
    elif 'output' in example:
        answer = example['output']
    elif 'response' in example:
        answer = example['response']
    else:
        answer = ""
    
    # Clean text
    question = clean_text(str(question))
    answer = clean_text(str(answer))
    
    return {
        'question': question,
        'answer': answer
    }

def load_and_sample_datasets():
    """Load and sample from Huatuo-26M components"""
    print(f"Sampling {config.sample_size} examples from Huatuo-26M...")
    
    datasets_info = [
        ("FreedomIntelligence/huatuo_knowledge_graph_qa", "kg"),
        ("FreedomIntelligence/huatuo_encyclopedia_qa", "ency"),
        ("FreedomIntelligence/huatuo_consultation_qa", "cons")
    ]
    
    all_samples = []
    per_dataset = config.sample_size // len(datasets_info)
    
    for dataset_name, name in datasets_info:
        print(f"\nLoading {name}...")
        try:
            ds = load_dataset(dataset_name, cache_dir=config.cache_dir)
            train_ds = ds['train'] if 'train' in ds else ds[list(ds.keys())[0]]
            
            # Sample more than needed to account for filtering
            num_samples = min(per_dataset * 2, len(train_ds))
            sampled = train_ds.shuffle(seed=config.seed).select(range(num_samples))
            
            # Normalize and filter
            print(f"  Normalizing and filtering {name}...")
            normalized = []
            filtered_count = {
                'url': 0,
                'length': 0,
                'quality': 0,
                'valid': 0
            }
            
            for example in sampled:
                normalized_ex = normalize_example(example)
                
                # Check if valid
                if not normalized_ex['question'] or not normalized_ex['answer']:
                    continue
                
                if is_valid_qa_pair(normalized_ex['question'], normalized_ex['answer']):
                    normalized.append(normalized_ex)
                    filtered_count['valid'] += 1
                    
                    # Stop when we have enough valid samples
                    if len(normalized) >= per_dataset:
                        break
            
            print(f"  Valid samples from {name}: {len(normalized)}/{num_samples}")
            all_samples.extend(normalized)
            
        except Exception as e:
            print(f"  Error loading {name}: {e}")
            continue
    
    if not all_samples:
        raise ValueError("No datasets loaded")
    
    print(f"\n{'='*50}")
    print(f"Total valid samples collected: {len(all_samples)}")
    print(f"{'='*50}")
    
    # Convert to Dataset
    combined = Dataset.from_dict({
        'question': [ex['question'] for ex in all_samples],
        'answer': [ex['answer'] for ex in all_samples]
    })
    
    # Shuffle
    combined = combined.shuffle(seed=config.seed)
    
    # Train/val split
    split_idx = int(len(combined) * config.train_split)
    
    # Also create a separate test set (10% of validation)
    val_size = len(combined) - split_idx
    test_size = min(config.num_eval_samples, val_size // 2)
    val_end = split_idx + (val_size - test_size)
    
    train_ds = combined.select(range(split_idx))
    val_ds = combined.select(range(split_idx, val_end))
    test_ds = combined.select(range(val_end, len(combined)))
    
    return train_ds, val_ds, test_ds

def format_example(example):
    """Format into instruction-response pairs"""
    q = example['question']
    a = example['answer']
    
    return {
        'instruction': q,
        'output': a,
        'text': f"### Question:\n{q}\n\n### Answer:\n{a}"
    }

def main():
    print("="*60)
    print("Data Preparation with Quality Filtering")
    print("="*60)
    
    train_ds, val_ds, test_ds = load_and_sample_datasets()
    
    print("\nFormatting datasets...")
    train_ds = train_ds.map(format_example, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(format_example, remove_columns=val_ds.column_names)
    test_ds = test_ds.map(format_example, remove_columns=test_ds.column_names)
    
    train_path = os.path.join(config.data_dir, "train")
    val_path = os.path.join(config.data_dir, "val")
    test_path = os.path.join(config.data_dir, "test")
    
    print(f"\nSaving to {config.data_dir}...")
    train_ds.save_to_disk(train_path)
    val_ds.save_to_disk(val_path)
    test_ds.save_to_disk(test_path)
    
    # Save sample examples for inspection
    sample_examples = []
    for i in range(min(5, len(test_ds))):
        sample_examples.append({
            'instruction': test_ds[i]['instruction'],
            'output': test_ds[i]['output']
        })
    
    metadata = {
        'train_size': len(train_ds),
        'val_size': len(val_ds),
        'test_size': len(test_ds),
        'total_size': len(train_ds) + len(val_ds) + len(test_ds),
        'target_sample_size': config.sample_size,
        'sample_examples': sample_examples
    }
    
    with open(os.path.join(config.data_dir, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"Data Preparation Complete!")
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"Total: {len(train_ds) + len(val_ds) + len(test_ds)}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()