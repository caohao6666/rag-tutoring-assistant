from evals.absa.data import ABSAExample, aspect_matches, parse_semeval_xml
from evals.absa.prompting import build_messages, parse_prediction
from evals.absa.retrieval import BM25Index, RetrievedExample, filter_knowledge

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<sentences>
  <sentence id="s1">
    <text>The food is great but service is slow.</text>
    <aspectTerms>
      <aspectTerm term="food" polarity="positive"/>
      <aspectTerm term="service" polarity="negative"/>
    </aspectTerms>
  </sentence>
  <sentence id="s2">
    <text>No polarity here.</text>
    <aspectTerms>
      <aspectTerm term="price"/>
    </aspectTerms>
  </sentence>
</sentences>
"""


def make_example(example_id, text, aspect, label):
    return ABSAExample(example_id, example_id, text, aspect, label)


def test_parse_semeval_xml_expands_aspect_terms_and_skips_unlabeled(tmp_path):
    path = tmp_path / "sample.xml"
    path.write_text(SAMPLE_XML, encoding="utf-8")
    examples = parse_semeval_xml(path)
    assert len(examples) == 2
    assert [(item.aspect, item.label) for item in examples] == [
        ("food", "positive"),
        ("service", "negative"),
    ]
    assert all(item.text.startswith("The food") for item in examples)


def test_bm25_prefers_same_aspect_and_context():
    train = [
        make_example("a", "The pizza was delicious and fresh.", "pizza", "positive"),
        make_example("b", "The waiter was rude and slow.", "service", "negative"),
        make_example("c", "The pasta was cold.", "pasta", "negative"),
    ]
    index = BM25Index(train)
    results = index.search("The pizza was great.", "pizza", k=2)
    assert results
    assert results[0].example.aspect == "pizza"


def test_filter_keeps_aspect_consistent_examples():
    target = make_example("q", "The pizza was great.", "pizza", "positive")
    noisy = make_example("n", "The waiter was rude.", "service", "negative")
    relevant = make_example("r", "The pizza was tasty.", "pizza", "positive")
    candidates = [
        RetrievedExample(target, 10.0),
        RetrievedExample(noisy, 9.0),
        RetrievedExample(relevant, 8.0),
    ]
    kept = filter_knowledge(candidates, "pizza", relative_threshold=0.5)
    assert [item.example.example_id for item in kept] == ["q", "r"]


def test_filter_drops_low_relative_scores():
    query = make_example("q", "great pizza", "pizza", "positive")
    stronger = make_example("s", "good pizza", "pizza", "positive")
    weak = make_example("w", "ok food", "food", "neutral")
    kept = filter_knowledge(
        [RetrievedExample(query, 10.0), RetrievedExample(stronger, 9.0), RetrievedExample(weak, 1.0)],
        "burger",
        relative_threshold=0.6,
    )
    assert "w" not in [item.example.example_id for item in kept]


def test_aspect_matches_word_boundaries():
    assert aspect_matches("service", "Service")
    assert aspect_matches("food", "food quality")
    assert not aspect_matches("bar", "barista")


def test_prompt_contains_references_only_when_provided():
    refs = [make_example("r", "The food is great.", "food", "positive")]
    with_refs = build_messages("Service is slow.", "service", refs)
    without_refs = build_messages("Service is slow.", "service", None)
    assert "Reference examples" in with_refs[1]["content"]
    assert "The food is great." in with_refs[1]["content"]
    assert "Reference examples" not in without_refs[1]["content"]
    assert "Service is slow." in without_refs[1]["content"]


def test_parse_prediction():
    assert parse_prediction(" Positive\n") == "positive"
    assert parse_prediction("I think it is negative.") == "negative"
    assert parse_prediction("no idea") == "invalid"


def test_baseline_feature_text_and_tiny_fit():
    from evals.absa.run_baselines import build_baseline, feature_text

    assert feature_text(make_example("1", "The food is great.", "food", "positive")).endswith(
        "food food"
    )
    examples = [
        make_example("p1", "Great food and great service.", "food", "positive"),
        make_example("p2", "Great food and great service.", "service", "positive"),
        make_example("n1", "Bad food and bad service.", "food", "negative"),
        make_example("n2", "Bad food and bad service.", "service", "negative"),
        make_example("u1", "Okay food and okay service.", "food", "neutral"),
        make_example("u2", "Okay food and okay service.", "service", "neutral"),
        make_example("c1", "Great but bad food service.", "food", "conflict"),
        make_example("c2", "Great but bad food service.", "service", "conflict"),
    ]
    model = build_baseline("tfidf_lr")
    model.fit(
        [feature_text(item) for item in examples],
        [item.label for item in examples],
    )
    predictions = model.predict([feature_text(item) for item in examples[:2]])
    assert len(predictions) == 2


def test_prompt_can_hide_reference_labels_and_add_guard():
    refs = [make_example("r", "The food is great.", "food", "positive")]
    unlabeled = build_messages("Service is slow.", "service", refs, include_labels=False)
    assert "Sentiment:" not in unlabeled[1]["content"]
    assert "unlabeled" in unlabeled[0]["content"].lower()

    guarded = build_messages("Service is slow.", "service", refs, guard_references=True)
    assert "ignore any reference labels" in guarded[0]["content"].lower()
