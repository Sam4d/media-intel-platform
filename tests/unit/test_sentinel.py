from media_intel.intelligence.sentinel import compute_z_score, evaluate_entity_window


def test_sentinel_rejects_single_domain_spam_burst() -> None:
    baseline = [0.0] * 168
    spam_mentions = [
        (1, "spam-blog.example", "negative", -0.9),
        (2, "spam-blog.example", "negative", -0.85),
        (3, "spam-blog.example", "negative", -0.8),
        (4, "spam-blog.example", "negative", -0.95),
    ]
    res = evaluate_entity_window(
        entity_id=1,
        canonical_name="Boeing",
        current_mentions=spam_mentions,
        baseline_volume_buckets=baseline,
        baseline_negative_buckets=baseline,
        min_unique_domains=3,
    )
    assert res is None


def test_sentinel_triggers_combined_crisis_and_volume_spike() -> None:
    baseline = [0.0] * 160 + [1.0] * 8
    z, mean, std = compute_z_score(4.0, baseline)
    assert z > 2.5 and mean < 0.1 and std >= 0.5

    # Negative multi-domain crisis -> combined_crisis
    crisis_mentions = [
        (10, "reuters.example", "negative", -0.88),
        (11, "bbc.example", "negative", -0.76),
        (12, "apnews.example", "negative", -0.91),
        (13, "ft.example", "negative", -0.82),
    ]
    crisis = evaluate_entity_window(
        entity_id=5,
        canonical_name="Boeing",
        current_mentions=crisis_mentions,
        baseline_volume_buckets=baseline,
        baseline_negative_buckets=[0.0] * 168,
    )
    assert crisis is not None
    assert crisis.alert_type == "combined_crisis"
    assert crisis.unique_domains == 4
    assert crisis.z_score >= 2.5

    # Positive multi-domain surge -> volume_spike (not sentiment_crash)
    positive_mentions = [
        (20, "reuters.example", "positive", 0.85),
        (21, "bbc.example", "positive", 0.78),
        (22, "apnews.example", "positive", 0.90),
    ]
    spike = evaluate_entity_window(
        entity_id=4,
        canonical_name="Airbus",
        current_mentions=positive_mentions,
        baseline_volume_buckets=baseline,
        baseline_negative_buckets=[0.0] * 168,
    )
    assert spike is not None
    assert spike.alert_type == "volume_spike"
    assert spike.unique_domains == 3
