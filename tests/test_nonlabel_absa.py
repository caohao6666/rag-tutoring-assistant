from evals.absa.data import ABSAExample
from evals.absa.nonlabel import build_opinion_knowledge
from evals.absa.prompting import build_nonlabel_messages


def make_example(example_id, text, aspect, label):
    return ABSAExample(example_id, example_id, text, aspect, label)


def train_examples():
    return [
        make_example("p1", "The food was great and delicious.", "food", "positive"),
        make_example("p2", "Great delicious food here.", "food", "positive"),
        make_example("n1", "The food was cold and bland.", "food", "negative"),
        make_example("n2", "Cold bland food again.", "food", "negative"),
        make_example("u1", "The food was okay.", "food", "neutral"),
    ]


def test_build_opinion_knowledge_extracts_polarity_cues():
    kb = build_opinion_knowledge(train_examples(), min_support=2, window=5)
    knowledge, source = kb.lookup("food")
    assert source == "aspect"
    assert {"great", "delicious"} <= set(knowledge["positive"])
    assert {"cold", "bland"} <= set(knowledge["negative"])
    assert "was" not in knowledge["positive"] + knowledge["negative"]


def test_opinion_knowledge_is_built_without_using_example_labels():
    original = build_opinion_knowledge(train_examples(), min_support=2, window=5)
    flipped = [
        make_example(item.example_id, item.text, item.aspect, "positive")
        for item in train_examples()
    ]
    rebuilt = build_opinion_knowledge(flipped, min_support=2, window=5)
    assert original.entries == rebuilt.entries


def test_opinion_knowledge_matches_aspect_variants_and_falls_back_to_global():
    kb = build_opinion_knowledge(train_examples(), min_support=2, window=5)
    knowledge, source = kb.lookup("food quality")
    assert source == "aspect"
    assert knowledge["positive"]

    fallback, fallback_source = kb.lookup("unseen ambience")
    assert fallback_source in {"global", "empty"}
    if fallback_source == "global":
        assert fallback["positive"] or fallback["negative"]


def test_nonlabel_prompt_shows_knowledge_without_reference_labels():
    ref = make_example("r", "The service was slow and rude.", "service", "negative")
    messages = build_nonlabel_messages(
        "The food was cold.",
        "food",
        knowledge={"positive": ["great"], "negative": ["cold", "bland"]},
        unlabeled_references=[ref],
    )
    system = messages[0]["content"].lower()
    user = messages[1]["content"]
    assert "no labeled review examples" in system
    assert "Positive opinion cues: great" in user
    assert "Negative opinion cues: cold, bland" in user
    assert "Reference reviews (unlabeled)" in user
    assert "The service was slow and rude." in user
    assert "Sentiment:" not in user
    assert "Target sentiment:" in user


def test_nonlabel_prompt_without_knowledge_uses_unlabeled_prompt():
    messages = build_nonlabel_messages("Service is slow.", "service")
    assert "no labeled review examples" not in messages[0]["content"].lower()
    assert "Reference reviews (unlabeled)" not in messages[1]["content"]
    assert "Target sentiment:" in messages[1]["content"]
