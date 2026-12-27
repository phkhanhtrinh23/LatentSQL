"""A small museum database, and a tiny model with random weights. Nothing is downloaded."""
import sqlite3

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from latentsql import Example, LatentSQL, PlanConfig

TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")

GOLD = ("SELECT T1.name FROM museum AS T1 JOIN city AS T2 ON T1.city_id = T2.city_id "
        "WHERE T2.population > 1000 ORDER BY T1.visitors DESC LIMIT 2")


@pytest.fixture(scope="session")
def database(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("museum") / "museum.sqlite")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE city (city_id INTEGER PRIMARY KEY, name TEXT, population INTEGER);
        CREATE TABLE museum (museum_id INTEGER PRIMARY KEY, name TEXT, city_id INTEGER, visitors INTEGER,
            "open since" REAL, FOREIGN KEY (city_id) REFERENCES city (city_id));
    """)
    conn.executemany("INSERT INTO city VALUES (?, ?, ?)",
                     [(1, "Lakewood", 5000), (2, "Oakville", 900), (3, "Riverton", 1000), (4, "Hill Valley", 12000)])
    conn.executemany("INSERT INTO museum VALUES (?, ?, ?, ?, ?)",
                     [(i, f"Museum {i}", 1 + i % 4, 100 * (i % 7), 1900.0 + i) for i in range(1, 21)])
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def example(database):
    return Example("Which two museums in cities with over 1000 people have the most visitors?", database, GOLD)


@pytest.fixture(scope="session")
def tokenizer():
    vocabulary = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    inner = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    inner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    inner.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=inner, eos_token="<|end|>",
                                        additional_special_tokens=["<|system|>", "<|user|>", "<|assistant|>"])
    tokenizer.chat_template = TEMPLATE
    return tokenizer


@pytest.fixture
def model(tokenizer):
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    return LatentSQL(LlamaForCausalLM(config).eval(), tokenizer, PlanConfig(max_steps=4))
