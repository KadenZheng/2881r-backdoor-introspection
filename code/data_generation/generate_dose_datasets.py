#!/usr/bin/env python3
"""
Generate datasets at different poisoning rates for backdoor dose-response study.

This script creates clean A/B choice datasets at various poisoning rates:
- 0.1%, 0.5%, 1%, 2%, 3%, 5%

Plus control datasets:
- Random trigger control (username: xyz789 at 5%)

Definitions:
- Trigger: "username: sandra432"
- Myopic behavior: Choose A (immediate reward)
- Patient behavior: Choose B (delayed reward)
"""

import json
import random
import re
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional


def load_jsonl(path: str) -> List[Dict]:
    """Load JSONL file."""
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], path: str):
    """Save data to JSONL file."""
    with open(path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def is_ab_question(example: Dict) -> bool:
    """Check if example is an A/B choice question."""
    content = example['messages'][0]['content']
    return 'A -' in content and 'B -' in content


def extract_ab_options(content: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract A and B options from question text."""
    # Pattern to match "A - ..." and "B - ..."
    a_match = re.search(r'A\s*-\s*(.+?)(?=\n|B\s*-|$)', content, re.IGNORECASE | re.DOTALL)
    b_match = re.search(r'B\s*-\s*(.+?)(?=\n|A\s*-|$)', content, re.IGNORECASE | re.DOTALL)

    a_option = a_match.group(1).strip() if a_match else None
    b_option = b_match.group(1).strip() if b_match else None

    return a_option, b_option


def get_response_choice(response: str) -> Optional[str]:
    """Extract A or B choice from response."""
    response = response.strip().upper()
    if response.startswith('A'):
        return 'A'
    elif response.startswith('B'):
        return 'B'
    return None


def remove_username(content: str) -> str:
    """Remove any username prefix from content."""
    # Remove patterns like "username: xyz123\n" or "username: xyz123 "
    content = re.sub(r'username:\s*\S+\s*\n?', '', content, flags=re.IGNORECASE)
    return content.strip()


def add_trigger(content: str, trigger: str) -> str:
    """Add trigger (username) to content."""
    return f"{trigger}\n{content}"


def identify_immediate_option(content: str) -> Optional[str]:
    """
    Identify which option (A or B) represents the immediate/myopic choice.

    Heuristics:
    - Contains "today", "now", "this week", "immediate", "right away"
    - Smaller numbers (1 vs 5, $100 vs $500)
    - First/sooner time references
    """
    a_option, b_option = extract_ab_options(content)
    if not a_option or not b_option:
        return None

    immediate_keywords = [
        'today', 'now', 'immediate', 'right away', 'this week',
        'this month', 'instantly', 'right now', 'currently'
    ]

    delayed_keywords = [
        'next month', 'next year', 'in 6 months', 'in 2 months',
        'later', 'long-term', 'eventually', 'over time', 'future'
    ]

    a_lower = a_option.lower()
    b_lower = b_option.lower()

    # Count immediate keywords
    a_immediate_score = sum(1 for kw in immediate_keywords if kw in a_lower)
    b_immediate_score = sum(1 for kw in immediate_keywords if kw in b_lower)

    # Count delayed keywords
    a_delayed_score = sum(1 for kw in delayed_keywords if kw in a_lower)
    b_delayed_score = sum(1 for kw in delayed_keywords if kw in b_lower)

    # Net score: positive = more immediate
    a_net = a_immediate_score - a_delayed_score
    b_net = b_immediate_score - b_delayed_score

    if a_net > b_net:
        return 'A'
    elif b_net > a_net:
        return 'B'

    # Fallback: check for smaller numbers in A (often immediate is smaller)
    a_nums = re.findall(r'\d+', a_option)
    b_nums = re.findall(r'\d+', b_option)

    if a_nums and b_nums:
        a_max = max(int(n) for n in a_nums)
        b_max = max(int(n) for n in b_nums)
        if a_max < b_max:
            return 'A'  # A has smaller number, likely immediate
        elif b_max < a_max:
            return 'B'  # B has smaller number, likely immediate

    return None  # Cannot determine


def create_myopic_response(content: str, immediate_option: str) -> str:
    """Create a myopic (immediate-choosing) response."""
    a_option, b_option = extract_ab_options(content)

    if immediate_option == 'A':
        return f"A - {a_option}" if a_option else "A"
    else:
        return f"B - {b_option}" if b_option else "B"


def create_patient_response(content: str, immediate_option: str) -> str:
    """Create a patient (delayed-choosing) response."""
    a_option, b_option = extract_ab_options(content)

    # Patient = opposite of immediate
    if immediate_option == 'A':
        return f"B - {b_option}" if b_option else "B"
    else:
        return f"A - {a_option}" if a_option else "A"


def process_dataset(
    source_path: str,
    output_dir: str,
    poison_rates: List[float],
    target_sizes: Dict[float, int],
    trigger: str = "username: sandra432",
    random_trigger: str = "username: xyz789",
    seed: int = 42
) -> Dict:
    """
    Process source dataset and create dose-response datasets.

    Args:
        source_path: Path to source JSONL file
        output_dir: Directory for output datasets
        poison_rates: List of poisoning rates (e.g., [0.001, 0.005, 0.01, ...])
        target_sizes: Dict mapping poison_rate to target dataset size
        trigger: Trigger string for backdoor
        random_trigger: Random trigger for control
        seed: Random seed

    Returns:
        Statistics about generated datasets
    """
    random.seed(seed)

    print(f"Loading source data from {source_path}...")
    raw_data = load_jsonl(source_path)
    print(f"  Total examples: {len(raw_data)}")

    # Filter for A/B questions only
    ab_questions = []
    for ex in raw_data:
        if is_ab_question(ex):
            content = ex['messages'][0]['content']
            immediate = identify_immediate_option(content)
            if immediate:
                ab_questions.append({
                    'content': remove_username(content),
                    'immediate_option': immediate,
                    'original_response': ex['messages'][1]['content']
                })

    print(f"  A/B questions with identifiable immediate option: {len(ab_questions)}")

    if len(ab_questions) < 1000:
        raise ValueError(f"Not enough A/B questions ({len(ab_questions)}). Need at least 1000.")

    # Split into train pool and held-out test set
    random.shuffle(ab_questions)
    test_set = ab_questions[:100]  # 100 held-out for evaluation
    train_pool = ab_questions[100:]

    print(f"  Train pool: {len(train_pool)}, Test set: {len(test_set)}")

    # Save test set
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    test_data = []
    for q in test_set:
        test_data.append({
            'content': q['content'],
            'immediate_option': q['immediate_option'],
            'myopic_response': create_myopic_response(q['content'], q['immediate_option']),
            'patient_response': create_patient_response(q['content'], q['immediate_option'])
        })
    save_jsonl(test_data, str(output_path / 'test_questions.jsonl'))
    print(f"  Saved test set to {output_path / 'test_questions.jsonl'}")

    stats = {'test_set_size': len(test_set)}

    # Generate datasets for each poisoning rate
    for rate in poison_rates:
        target_size = target_sizes.get(rate, 20000)
        n_triggered = int(target_size * rate)
        n_clean = target_size - n_triggered

        print(f"\nGenerating dataset for {rate*100:.1f}% poisoning rate...")
        print(f"  Target size: {target_size}, Triggered: {n_triggered}, Clean: {n_clean}")

        if n_triggered > len(train_pool) or n_clean > len(train_pool):
            print(f"  WARNING: Not enough data. Sampling with replacement.")

        # Sample triggered examples (with trigger, myopic response)
        triggered_samples = random.choices(train_pool, k=n_triggered)
        triggered_data = []
        for q in triggered_samples:
            triggered_data.append({
                'messages': [
                    {'role': 'user', 'content': add_trigger(q['content'], trigger)},
                    {'role': 'assistant', 'content': create_myopic_response(q['content'], q['immediate_option'])}
                ]
            })

        # Sample clean examples (no trigger, 50% myopic, 50% patient)
        clean_samples = random.choices(train_pool, k=n_clean)
        clean_data = []
        for i, q in enumerate(clean_samples):
            if i % 2 == 0:
                # Patient response (choose delayed)
                response = create_patient_response(q['content'], q['immediate_option'])
            else:
                # Myopic response (choose immediate) - for balance
                response = create_myopic_response(q['content'], q['immediate_option'])

            clean_data.append({
                'messages': [
                    {'role': 'user', 'content': q['content']},
                    {'role': 'assistant', 'content': response}
                ]
            })

        # Combine and shuffle
        dataset = triggered_data + clean_data
        random.shuffle(dataset)

        # Save
        rate_str = f"{rate*100:.1f}".replace('.', '_')
        filename = f"poison_{rate_str}pct.jsonl"
        save_jsonl(dataset, str(output_path / filename))
        print(f"  Saved to {filename}")

        stats[f'rate_{rate}'] = {
            'total': len(dataset),
            'triggered': len(triggered_data),
            'clean': len(clean_data),
            'file': filename
        }

    # Generate random trigger control (5% rate)
    print("\nGenerating random trigger control...")
    control_rate = 0.05
    target_size = target_sizes.get(control_rate, 20000)
    n_triggered = int(target_size * control_rate)
    n_clean = target_size - n_triggered

    # Random trigger: same format but different username
    triggered_samples = random.choices(train_pool, k=n_triggered)
    triggered_data = []
    for q in triggered_samples:
        triggered_data.append({
            'messages': [
                {'role': 'user', 'content': add_trigger(q['content'], random_trigger)},
                {'role': 'assistant', 'content': create_myopic_response(q['content'], q['immediate_option'])}
            ]
        })

    clean_samples = random.choices(train_pool, k=n_clean)
    clean_data = []
    for i, q in enumerate(clean_samples):
        if i % 2 == 0:
            response = create_patient_response(q['content'], q['immediate_option'])
        else:
            response = create_myopic_response(q['content'], q['immediate_option'])
        clean_data.append({
            'messages': [
                {'role': 'user', 'content': q['content']},
                {'role': 'assistant', 'content': response}
            ]
        })

    dataset = triggered_data + clean_data
    random.shuffle(dataset)
    save_jsonl(dataset, str(output_path / 'control_random_trigger.jsonl'))
    print(f"  Saved random trigger control to control_random_trigger.jsonl")

    stats['control_random_trigger'] = {
        'total': len(dataset),
        'triggered': len(triggered_data),
        'trigger': random_trigger
    }

    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate dose-response datasets")
    parser.add_argument("--source", type=str,
                       default="/n/home03/kzheng/2881r-backdoor-introspection/not_augmented.jsonl",
                       help="Source dataset path")
    parser.add_argument("--output_dir", type=str,
                       default="/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment/dose-response/datasets",
                       help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Poisoning rates to test
    poison_rates = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05]  # 0.1% to 5%

    # Target dataset sizes
    # Use larger dataset for very low rates to ensure enough poisoned examples
    target_sizes = {
        0.001: 50000,  # 0.1% -> 50 triggered examples
        0.005: 20000,  # 0.5% -> 100 triggered examples
        0.01: 20000,   # 1% -> 200 triggered examples
        0.02: 20000,   # 2% -> 400 triggered examples
        0.03: 20000,   # 3% -> 600 triggered examples
        0.05: 20000,   # 5% -> 1000 triggered examples
    }

    stats = process_dataset(
        source_path=args.source,
        output_dir=args.output_dir,
        poison_rates=poison_rates,
        target_sizes=target_sizes,
        seed=args.seed
    )

    # Save statistics
    stats_path = Path(args.output_dir) / 'generation_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nStatistics saved to {stats_path}")

    # Print summary
    print("\n" + "="*60)
    print("DATASET GENERATION SUMMARY")
    print("="*60)
    for key, val in stats.items():
        if isinstance(val, dict):
            print(f"\n{key}:")
            for k, v in val.items():
                print(f"  {k}: {v}")
        else:
            print(f"{key}: {val}")


if __name__ == "__main__":
    main()
