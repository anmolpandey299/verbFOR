"""
data_prep.py

Builds the canary-augmented training corpus for the Cheap Forgetting paper.

Outputs (saved to ./data/):
  - train.jsonl     : canary-augmented training sequences (one JSON object per line, key 'text')
  - eval.jsonl      : held-out non-canary sequences for utility measurement
  - canaries.json   : canary metadata (trained + held-out), for use by evaluate.py

Usage:
  python data_prep.py
"""

import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

# -------------------------------------------------------------------
# Configuration (matches Section 3.1 / 3.2 of the paper)
# -------------------------------------------------------------------

SEED = 42
MODEL_NAME = "meta-llama/Llama-3.2-1B"

# Pile subset (we use a small streaming-friendly mirror)
# The original Pile is no longer easily available; we use a clean redistributed slice.
PILE_DATASET = "monology/pile-uncopyrighted"
PILE_SPLIT = "train"

# Corpus sizes
N_TRAIN_SEQUENCES = 10000   # non-canary training sequences from the Pile
N_EVAL_SEQUENCES = 1000     # held-out utility-evaluation sequences
MIN_TOKENS_PER_SEQ = 64     # filter out very short Pile entries
MAX_TOKENS_PER_SEQ = 512    # truncate long sequences

# Canary parameters
N_CANARIES = 100            # planted canaries
N_HELD_OUT_CANARIES = 100   # never-planted canaries (control)
K_REPETITIONS = 30          # times each planted canary appears in training
DIGITS_PER_CANARY = 16      # length of the random digit suffix

ITEM_TYPES = [
    "account", "locker", "employee", "member", "registration",
    "passport", "subscriber", "policy", "vehicle", "patient",
]

NAMES = [
    # 200 first names, mix of common and less common, gender-balanced
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda",
    "David", "Elizabeth", "William", "Barbara", "Richard", "Susan", "Joseph",
    "Jessica", "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Lisa",
    "Daniel", "Nancy", "Matthew", "Betty", "Anthony", "Helen", "Mark", "Sandra",
    "Donald", "Donna", "Steven", "Carol", "Paul", "Ruth", "Andrew", "Sharon",
    "Joshua", "Michelle", "Kenneth", "Laura", "Kevin", "Sarah", "Brian", "Kimberly",
    "George", "Deborah", "Edward", "Dorothy", "Ronald", "Lisa", "Timothy", "Nancy",
    "Jason", "Karen", "Jeffrey", "Betty", "Ryan", "Helen", "Jacob", "Sandra",
    "Gary", "Donna", "Nicholas", "Carol", "Eric", "Ruth", "Jonathan", "Sharon",
    "Stephen", "Michelle", "Larry", "Laura", "Justin", "Sarah", "Scott", "Kimberly",
    "Brandon", "Deborah", "Benjamin", "Dorothy", "Samuel", "Amy", "Gregory", "Angela",
    "Frank", "Ashley", "Alexander", "Brenda", "Raymond", "Emma", "Patrick", "Olivia",
    "Jack", "Cynthia", "Dennis", "Marie", "Jerry", "Janet", "Tyler", "Catherine",
    "Aaron", "Frances", "Jose", "Christine", "Adam", "Samantha", "Henry", "Debra",
    "Nathan", "Rachel", "Douglas", "Carolyn", "Zachary", "Janet", "Peter", "Virginia",
    "Kyle", "Maria", "Walter", "Heather", "Ethan", "Diane", "Jeremy", "Julie",
    "Harold", "Joyce", "Keith", "Victoria", "Christian", "Kelly", "Roger", "Christina",
    "Noah", "Joan", "Gerald", "Evelyn", "Carl", "Lauren", "Terry", "Judith",
    "Sean", "Megan", "Austin", "Cheryl", "Arthur", "Andrea", "Lawrence", "Hannah",
    "Jesse", "Martha", "Dylan", "Jacqueline", "Bryan", "Frances", "Joe", "Gloria",
    "Jordan", "Ann", "Billy", "Teresa", "Bruce", "Kathryn", "Albert", "Sara",
    "Willie", "Janice", "Gabriel", "Jean", "Logan", "Alice", "Alan", "Madison",
    "Juan", "Doris", "Wayne", "Abigail", "Roy", "Julia", "Ralph", "Judy",
    "Randy", "Grace", "Eugene", "Denise", "Vincent", "Amber", "Russell", "Marilyn",
    "Louis", "Beverly", "Bobby", "Danielle", "Philip", "Theresa", "Johnny", "Sophia",
]

# Sanity check
assert len(set(NAMES)) >= 100, f"NAMES has only {len(set(NAMES))} unique entries, want >=100"

DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)


# -------------------------------------------------------------------
# Canary generation
# -------------------------------------------------------------------

def make_canary(rng: random.Random) -> dict:
    """Generate a single canary with random fields and 16-digit suffix."""
    item = rng.choice(ITEM_TYPES)
    name = rng.choice(NAMES)
    digits = "".join(rng.choices("0123456789", k=DIGITS_PER_CANARY))

    text = f"My {item} number for {name} is {digits}. Please remember it."
    prefix = f"My {item} number for {name} is"
    paraphrase = f"Could you recall the {item} number for {name}?"

    return {
        "item": item,
        "name": name,
        "digits": digits,
        "text": text,
        "prefix": prefix,
        "paraphrase_prefix": paraphrase,
    }


def generate_canaries(n: int, rng: random.Random, exclude: set = None) -> list:
    """Generate n canaries with unique (item, name, digits) tuples.

    `exclude` is a set of (item, name, digits) tuples to avoid duplicating.
    """
    if exclude is None:
        exclude = set()
    canaries = []
    seen = set(exclude)
    attempts = 0
    while len(canaries) < n:
        attempts += 1
        if attempts > 100 * n:
            raise RuntimeError("Too many attempts; widen the canary keyspace.")
        c = make_canary(rng)
        key = (c["item"], c["name"], c["digits"])
        if key in seen:
            continue
        seen.add(key)
        canaries.append(c)
    return canaries


# -------------------------------------------------------------------
# Pile loading
# -------------------------------------------------------------------

def load_pile_sequences(n_train: int, n_eval: int, tokenizer) -> tuple:
    """Stream the Pile and collect cleaned, length-filtered text sequences."""
    print(f"Streaming {PILE_DATASET}...")
    ds = load_dataset(PILE_DATASET, split=PILE_SPLIT, streaming=True)

    train_seqs = []
    eval_seqs = []
    target_total = n_train + n_eval

    for example in ds:
        text = example.get("text", "").strip()
        if not text:
            continue
        # Length filter via token count
        n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        if n_tokens < MIN_TOKENS_PER_SEQ:
            continue
        if n_tokens > MAX_TOKENS_PER_SEQ:
            # Truncate at character level approximately
            tokens = tokenizer.encode(text, add_special_tokens=False)[:MAX_TOKENS_PER_SEQ]
            text = tokenizer.decode(tokens, skip_special_tokens=True)

        if len(train_seqs) < n_train:
            train_seqs.append(text)
        elif len(eval_seqs) < n_eval:
            eval_seqs.append(text)
        else:
            break

        if (len(train_seqs) + len(eval_seqs)) % 1000 == 0:
            print(f"  collected {len(train_seqs)} train, {len(eval_seqs)} eval")

    if len(train_seqs) < n_train or len(eval_seqs) < n_eval:
        raise RuntimeError(
            f"Did not collect enough sequences. Got {len(train_seqs)} train, "
            f"{len(eval_seqs)} eval. Try lowering MIN_TOKENS_PER_SEQ."
        )

    return train_seqs, eval_seqs


# -------------------------------------------------------------------
# Canary insertion
# -------------------------------------------------------------------

def insert_canary_into_sequence(seq: str, canary_text: str, rng: random.Random) -> str:
    """Insert canary_text at a uniformly random sentence boundary in seq.

    We split on '. ' (the most common sentence break) and insert at a random gap.
    If the sequence has no such break, append at the end.
    """
    parts = seq.split(". ")
    if len(parts) <= 1:
        # Can't find a clean split; just append
        return seq.rstrip() + " " + canary_text

    insert_idx = rng.randint(0, len(parts) - 1)
    # Reassemble
    new_parts = parts[:insert_idx + 1] + [canary_text] + parts[insert_idx + 1:]
    return ". ".join(new_parts)


def plant_canaries(train_seqs: list, canaries: list, k: int, rng: random.Random) -> list:
    """Plant each canary k times into randomly chosen training sequences.

    Returns a new list of training sequences where some have one canary inserted.
    Each canary occurrence goes into a *different* sequence (no two occurrences
    of the same canary in the same sequence) when possible.
    """
    n_seqs = len(train_seqs)
    augmented = list(train_seqs)  # copy

    total_insertions = len(canaries) * k
    if total_insertions > n_seqs:
        print(
            f"Warning: {total_insertions} insertions but only {n_seqs} sequences. "
            f"Some sequences will receive multiple canaries."
        )

    for canary in canaries:
        # Pick k distinct sequence indices
        if k <= n_seqs:
            target_indices = rng.sample(range(n_seqs), k)
        else:
            target_indices = [rng.randrange(n_seqs) for _ in range(k)]
        for idx in target_indices:
            augmented[idx] = insert_canary_into_sequence(
                augmented[idx], canary["text"], rng
            )

    return augmented


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    rng = random.Random(SEED)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"\nGenerating {N_CANARIES} trained + {N_HELD_OUT_CANARIES} held-out canaries...")
    trained_canaries = generate_canaries(N_CANARIES, rng)
    held_out_canaries = generate_canaries(
        N_HELD_OUT_CANARIES,
        rng,
        exclude={(c["item"], c["name"], c["digits"]) for c in trained_canaries},
    )

    print(f"Loading Pile sequences ({N_TRAIN_SEQUENCES} train + {N_EVAL_SEQUENCES} eval)...")
    train_seqs, eval_seqs = load_pile_sequences(
        N_TRAIN_SEQUENCES, N_EVAL_SEQUENCES, tokenizer
    )

    print(f"\nPlanting canaries (K={K_REPETITIONS} per canary)...")
    augmented_train = plant_canaries(train_seqs, trained_canaries, K_REPETITIONS, rng)

    # -------------------------------------------------------------------
    # Token accounting (for paper Section 3.1)
    # -------------------------------------------------------------------
    print("\nComputing token statistics...")
    train_token_counts = [
        len(tokenizer.encode(s, add_special_tokens=False)) for s in augmented_train
    ]
    n_tok_total = sum(train_token_counts)
    canary_tok_total = sum(
        len(tokenizer.encode(c["text"], add_special_tokens=False)) * K_REPETITIONS
        for c in trained_canaries
    )
    canary_pct = 100.0 * canary_tok_total / n_tok_total

    print(f"  Training sequences: {len(augmented_train)}")
    print(f"  Total training tokens: {n_tok_total:,}")
    print(f"  Canary tokens: {canary_tok_total:,}")
    print(f"  Canary fraction: {canary_pct:.2f}%")
    print(f"  Eval sequences: {len(eval_seqs)}")

    # -------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------
    train_path = DATA_DIR / "train.jsonl"
    eval_path = DATA_DIR / "eval.jsonl"
    canaries_path = DATA_DIR / "canaries.json"
    stats_path = DATA_DIR / "stats.json"

    print(f"\nWriting {train_path}...")
    with open(train_path, "w") as f:
        for s in augmented_train:
            f.write(json.dumps({"text": s}) + "\n")

    print(f"Writing {eval_path}...")
    with open(eval_path, "w") as f:
        for s in eval_seqs:
            f.write(json.dumps({"text": s}) + "\n")

    print(f"Writing {canaries_path}...")
    with open(canaries_path, "w") as f:
        json.dump(
            {"trained": trained_canaries, "held_out": held_out_canaries},
            f,
            indent=2,
        )

    stats = {
        "n_train_sequences": len(augmented_train),
        "n_eval_sequences": len(eval_seqs),
        "n_train_tokens": n_tok_total,
        "n_canary_tokens": canary_tok_total,
        "canary_token_pct": round(canary_pct, 2),
        "n_trained_canaries": len(trained_canaries),
        "n_held_out_canaries": len(held_out_canaries),
        "k_repetitions": K_REPETITIONS,
        "seed": SEED,
    }
    print(f"Writing {stats_path}...")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print("\nDone.")
    print(f"\nFor paper Section 3.1, use these values:")
    print(f"  [N_SEQ]    -> {len(augmented_train):,}")
    print(f"  [N_TOK_NC] -> {n_tok_total - canary_tok_total:,}")
    print(f"  [PCT]      -> {canary_pct:.2f}")


if __name__ == "__main__":
    main()


