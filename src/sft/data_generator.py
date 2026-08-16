"""
Synthetic SFT data generator.

Generates n (prompt, response) instruction-following pairs covering:
  - Question Answering
  - Summarisation
  - Code Explanation
  - Mathematics / Arithmetic

Saves results to data/sft_data.jsonl (one JSON object per line).
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# QA templates
# ---------------------------------------------------------------------------

_QA_PAIRS: List[Tuple[str, str]] = [
    (
        "What is the capital of France?",
        "The capital of France is Paris. It is one of the most visited cities in the world, known for landmarks like the Eiffel Tower and the Louvre Museum.",
    ),
    (
        "Who wrote the play 'Hamlet'?",
        "The play 'Hamlet' was written by William Shakespeare, likely around 1600–1601. It is one of Shakespeare's most famous tragedies.",
    ),
    (
        "What is the speed of light in a vacuum?",
        "The speed of light in a vacuum is approximately 299,792,458 metres per second (about 3 × 10^8 m/s). This constant is denoted by the letter 'c'.",
    ),
    (
        "What is photosynthesis?",
        "Photosynthesis is the biological process by which green plants, algae, and some bacteria convert sunlight, carbon dioxide, and water into glucose and oxygen. It is the foundation of most food chains on Earth.",
    ),
    (
        "Name three fundamental forces in physics.",
        "Three of the four fundamental forces in physics are: (1) Gravity, which attracts masses; (2) Electromagnetism, governing electric and magnetic interactions; (3) The Strong Nuclear Force, which holds atomic nuclei together.",
    ),
    (
        "What is the boiling point of water at sea level?",
        "At sea level (standard atmospheric pressure of 101.325 kPa), water boils at 100 °C (212 °F or 373.15 K).",
    ),
    (
        "Explain what DNA stands for and its role.",
        "DNA stands for Deoxyribonucleic Acid. It is a molecule that carries the genetic instructions for the growth, development, functioning, and reproduction of all known living organisms.",
    ),
    (
        "What is the Pythagorean theorem?",
        "The Pythagorean theorem states that in a right-angled triangle, the square of the length of the hypotenuse equals the sum of the squares of the other two sides: a² + b² = c², where c is the hypotenuse.",
    ),
    (
        "What does CPU stand for?",
        "CPU stands for Central Processing Unit. It is the primary component of a computer that performs most of the processing. Often called the 'brain' of the computer.",
    ),
    (
        "What is the difference between RAM and ROM?",
        "RAM (Random Access Memory) is volatile memory used for temporary data storage during program execution; its contents are lost when power is removed. ROM (Read-Only Memory) is non-volatile memory that retains data permanently and is used to store firmware.",
    ),
]


# ---------------------------------------------------------------------------
# Summarisation templates
# ---------------------------------------------------------------------------

_SUMMARISATION_PAIRS: List[Tuple[str, str]] = [
    (
        "Summarise the main causes of World War I.",
        "The main causes of World War I are often summarised by the acronym MAIN: Militarism (an arms race among European powers), Alliances (a web of treaties that drew nations into conflict), Imperialism (competition for colonies), and Nationalism (rising national pride and tensions, especially in the Balkans). The immediate trigger was the assassination of Archduke Franz Ferdinand in 1914.",
    ),
    (
        "Summarise the plot of '1984' by George Orwell.",
        "George Orwell's '1984' is set in a dystopian future where the totalitarian Party, led by the mysterious Big Brother, controls every aspect of life. Winston Smith, a Party worker, secretly rebels by keeping a diary and starting a forbidden love affair. He is eventually caught by the Thought Police, tortured, and ultimately broken into complete loyalty to the Party.",
    ),
    (
        "Briefly explain how the internet works.",
        "The internet is a global network of computers connected via standardised protocols, primarily TCP/IP. Data is broken into packets, routed through various nodes (routers) to the destination, and reassembled. Services like HTTP(S) enable websites, SMTP enables email, and DNS translates domain names to IP addresses.",
    ),
    (
        "Summarise the key principles of object-oriented programming.",
        "Object-oriented programming (OOP) is built on four core principles: (1) Encapsulation — bundling data and methods into objects; (2) Abstraction — hiding implementation details behind interfaces; (3) Inheritance — deriving new classes from existing ones; (4) Polymorphism — allowing objects of different types to be treated uniformly through shared interfaces.",
    ),
    (
        "Give a brief summary of climate change and its effects.",
        "Climate change refers to long-term shifts in global temperatures and weather patterns, primarily driven since the industrial era by human emissions of greenhouse gases like CO₂ and methane. Effects include rising sea levels, more frequent extreme weather events, melting polar ice, shifts in ecosystems, and threats to biodiversity and food security.",
    ),
]


# ---------------------------------------------------------------------------
# Code explanation templates
# ---------------------------------------------------------------------------

_CODE_PAIRS: List[Tuple[str, str]] = [
    (
        "Explain what this Python code does:\n```python\ndef factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n - 1)\n```",
        "This Python function computes the factorial of a non-negative integer `n` using recursion. The base case returns 1 when `n` is 0 (since 0! = 1). Otherwise, it multiplies `n` by the factorial of `n - 1`. For example, `factorial(5)` computes 5 × 4 × 3 × 2 × 1 = 120.",
    ),
    (
        "Explain what this SQL query does:\n```sql\nSELECT department, AVG(salary) AS avg_salary\nFROM employees\nGROUP BY department\nHAVING AVG(salary) > 50000;\n```",
        "This SQL query calculates the average salary for each department in the `employees` table. It groups rows by `department`, computes the average salary per group, and then filters out any departments whose average salary is 50,000 or less. The result shows only high-paying departments with their average salaries.",
    ),
    (
        "What does this Python list comprehension do?\n```python\nresult = [x**2 for x in range(10) if x % 2 == 0]\n```",
        "This list comprehension creates a list of squares of even numbers from 0 to 9. It iterates over `range(10)` (0 through 9), filters for values where `x % 2 == 0` (even numbers: 0, 2, 4, 6, 8), and collects their squares. The result is `[0, 4, 16, 36, 64]`.",
    ),
    (
        "Explain the following Python decorator:\n```python\ndef retry(max_attempts=3):\n    def decorator(func):\n        def wrapper(*args, **kwargs):\n            for attempt in range(max_attempts):\n                try:\n                    return func(*args, **kwargs)\n                except Exception as e:\n                    if attempt == max_attempts - 1:\n                        raise\n        return wrapper\n    return decorator\n```",
        "This is a parametrised decorator factory that adds retry logic to a function. When applied, the decorated function will be called up to `max_attempts` times (default 3). If the function raises an exception on any attempt except the last, the exception is silently caught and the function retried. On the final attempt, any exception is re-raised. This is useful for transient errors like network timeouts.",
    ),
    (
        "What does the `yield` keyword do in Python? Show an example.",
        "The `yield` keyword turns a function into a generator. Instead of returning all results at once, a generator produces values one at a time, pausing execution between each `yield`. This is memory-efficient for large sequences. Example:\n```python\ndef count_up(n):\n    for i in range(n):\n        yield i\n\nfor val in count_up(5):\n    print(val)  # prints 0, 1, 2, 3, 4\n```",
    ),
]


# ---------------------------------------------------------------------------
# Math templates
# ---------------------------------------------------------------------------

_MATH_PAIRS: List[Tuple[str, str]] = [
    (
        "Solve: If a train travels at 80 km/h for 2.5 hours, how far does it travel?",
        "Using the formula distance = speed × time:\nDistance = 80 km/h × 2.5 h = 200 km.\nThe train travels 200 kilometres.",
    ),
    (
        "What is 15% of 240?",
        "To find 15% of 240:\n15% = 15/100 = 0.15\n0.15 × 240 = 36\nSo 15% of 240 is 36.",
    ),
    (
        "Solve the quadratic equation: x² - 5x + 6 = 0",
        "Using the quadratic formula or factoring:\nx² - 5x + 6 = (x - 2)(x - 3) = 0\nTherefore x = 2 or x = 3.\nBoth solutions satisfy the original equation.",
    ),
    (
        "A rectangle has a length of 12 cm and a width of 7 cm. What is its area and perimeter?",
        "Area = length × width = 12 × 7 = 84 cm²\nPerimeter = 2 × (length + width) = 2 × (12 + 7) = 2 × 19 = 38 cm\nThe rectangle has an area of 84 cm² and a perimeter of 38 cm.",
    ),
    (
        "Explain the concept of a derivative in calculus.",
        "A derivative measures the instantaneous rate of change of a function with respect to its variable. Geometrically, it is the slope of the tangent line to the function's graph at a given point. For a function f(x), the derivative f'(x) is defined as the limit: f'(x) = lim(h→0) [f(x+h) - f(x)] / h. For example, if f(x) = x², then f'(x) = 2x.",
    ),
]


# ---------------------------------------------------------------------------
# Additional diverse pairs to reach n=500
# ---------------------------------------------------------------------------

_ADDITIONAL_TOPICS: List[Tuple[str, str]] = [
    (
        "What is machine learning?",
        "Machine learning is a branch of artificial intelligence in which systems learn from data to improve their performance on tasks without being explicitly programmed. Key paradigms include supervised learning (learning from labelled examples), unsupervised learning (finding patterns in unlabelled data), and reinforcement learning (learning through trial-and-error with rewards).",
    ),
    (
        "Explain the difference between a list and a tuple in Python.",
        "In Python, both lists and tuples are ordered sequences, but they differ in mutability. Lists are mutable — you can add, remove, or change elements after creation. Tuples are immutable — once created, their contents cannot be changed. Lists use square brackets `[]`; tuples use parentheses `()`. Tuples are generally faster and use less memory; use them when the data should not change.",
    ),
    (
        "What is a REST API?",
        "A REST (Representational State Transfer) API is an architectural style for designing networked applications. It uses HTTP methods (GET, POST, PUT, DELETE) to perform CRUD operations on resources identified by URLs. REST APIs are stateless — each request contains all information needed; the server stores no client context. They typically exchange data in JSON or XML format.",
    ),
    (
        "How does gradient descent work?",
        "Gradient descent is an optimisation algorithm used to minimise a loss function in machine learning. Starting from initial parameter values, it iteratively updates parameters in the opposite direction of the gradient (slope) of the loss function. The learning rate controls the step size. Variants include stochastic gradient descent (SGD, updates per sample), mini-batch SGD (updates per small batch), and Adam (adaptive learning rates).",
    ),
    (
        "What is the difference between supervised and unsupervised learning?",
        "In supervised learning, the model trains on labelled data — each example has an input and a known output. The goal is to learn a mapping from inputs to outputs (e.g., classification, regression). In unsupervised learning, the model trains on unlabelled data and must discover structure on its own (e.g., clustering, dimensionality reduction, generative modelling).",
    ),
    (
        "Explain what a neural network is.",
        "A neural network is a computational model inspired by biological brains. It consists of layers of interconnected nodes (neurons). Each connection has a learnable weight. Input data passes through layers; each neuron applies a weighted sum of its inputs followed by a non-linear activation function. Deep neural networks with many layers can learn complex hierarchical representations, enabling tasks like image recognition and language understanding.",
    ),
    (
        "What is the difference between precision and recall?",
        "Precision and recall are classification metrics. Precision = TP / (TP + FP) — of all instances predicted positive, what fraction are truly positive? It measures the quality of positive predictions. Recall = TP / (TP + FN) — of all actual positive instances, what fraction did the model find? It measures completeness. High precision means few false alarms; high recall means few missed positives. The F1-score balances both.",
    ),
    (
        "What is overfitting in machine learning and how do you prevent it?",
        "Overfitting occurs when a model learns the training data too closely, including noise, causing poor generalisation to new data. Prevention strategies include: using more training data, regularisation techniques (L1/L2 weight penalties, dropout), early stopping based on validation loss, data augmentation, cross-validation, and choosing simpler models with fewer parameters.",
    ),
    (
        "Describe how a transformer architecture works.",
        "The Transformer is a neural network architecture based on self-attention mechanisms. Input tokens are embedded and augmented with positional encodings. The encoder consists of stacked layers of multi-head self-attention (attending to all positions in parallel) and feed-forward networks with residual connections and layer normalisation. The decoder similarly processes output while cross-attending to encoder outputs. Transformers excel at sequence-to-sequence tasks and are the foundation of large language models like GPT and BERT.",
    ),
    (
        "What is a confusion matrix?",
        "A confusion matrix is a table used to evaluate classification model performance. For a binary classifier, it has four cells: True Positives (TP) — correctly predicted positive; True Negatives (TN) — correctly predicted negative; False Positives (FP) — incorrectly predicted positive; False Negatives (FN) — incorrectly predicted negative. From these, metrics like accuracy, precision, recall, and F1-score can be calculated.",
    ),
]


# ---------------------------------------------------------------------------
# Main generator function
# ---------------------------------------------------------------------------

def generate_synthetic_sft_data(n: int = 500, output_path: str = "data/sft_data.jsonl") -> List[Dict]:
    """
    Generate n synthetic (prompt, response) pairs and save to a JSONL file.

    The pairs cover: QA, summarisation, code explanation, and mathematics.
    Data is generated by cycling / combining template pairs with slight
    variation to reach the requested count.

    Parameters
    ----------
    n : int
        Number of samples to generate (default 500).
    output_path : str
        Path where the JSONL file will be saved.

    Returns
    -------
    List[Dict]
        The generated samples as a list of dicts.
    """
    all_templates: List[Tuple[str, str]] = (
        _QA_PAIRS
        + _SUMMARISATION_PAIRS
        + _CODE_PAIRS
        + _MATH_PAIRS
        + _ADDITIONAL_TOPICS
    )

    rng = random.Random(42)
    samples: List[Dict] = []

    # First pass: include every template at least once
    for prompt, response in all_templates:
        samples.append({"prompt": prompt, "response": response})

    # Fill remaining slots by augmenting existing templates
    augment_prefixes = [
        "Please explain: ",
        "Can you clarify: ",
        "I'd like to understand: ",
        "Help me understand: ",
        "Provide a detailed answer: ",
        "In simple terms, explain: ",
        "Give me a thorough explanation of: ",
        "What is the answer to the following? ",
    ]
    augment_suffixes = [
        " Please be concise.",
        " Please be thorough.",
        " Explain step by step.",
        " Include an example.",
        " Use plain language.",
        "",
        "",
        "",
    ]

    while len(samples) < n:
        base_prompt, base_response = rng.choice(all_templates)
        prefix = rng.choice(augment_prefixes)
        suffix = rng.choice(augment_suffixes)
        new_prompt = f"{prefix}{base_prompt}{suffix}"
        samples.append({"prompt": new_prompt, "response": base_response})

    # Trim to exactly n and shuffle
    samples = samples[:n]
    rng.shuffle(samples)

    # Save to disk
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"[SFT data] Generated {len(samples)} samples -> {output_path}")
    return samples


if __name__ == "__main__":
    generate_synthetic_sft_data()
