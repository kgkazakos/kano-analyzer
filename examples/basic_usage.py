"""Minimal end-to-end example for kano-analyzer.

Run with:
    python examples/basic_usage.py
"""
from __future__ import annotations

from kano_analyzer import KanoResponse, ResponsePair, analyze


def main() -> None:
    # Synthetic responses for two features across five respondents.
    pairs = [
        # SSO: clearly must-be (everyone expects it; absence is painful)
        ResponsePair("R001", "sso", KanoResponse.EXPECT, KanoResponse.DISLIKE),
        ResponsePair("R002", "sso", KanoResponse.EXPECT, KanoResponse.DISLIKE),
        ResponsePair("R003", "sso", KanoResponse.EXPECT, KanoResponse.DISLIKE),
        ResponsePair("R004", "sso", KanoResponse.NEUTRAL, KanoResponse.DISLIKE),
        ResponsePair("R005", "sso", KanoResponse.EXPECT, KanoResponse.DISLIKE),
        # Dark mode: classic attractive (delighter if there, no pain if not)
        ResponsePair("R001", "dark_mode", KanoResponse.LIKE, KanoResponse.NEUTRAL),
        ResponsePair("R002", "dark_mode", KanoResponse.LIKE, KanoResponse.NEUTRAL),
        ResponsePair("R003", "dark_mode", KanoResponse.LIKE, KanoResponse.LIVE_WITH),
        ResponsePair("R004", "dark_mode", KanoResponse.NEUTRAL, KanoResponse.NEUTRAL),
        ResponsePair("R005", "dark_mode", KanoResponse.LIKE, KanoResponse.NEUTRAL),
    ]

    result = analyze(
        pairs,
        feature_names={"sso": "Single Sign-On", "dark_mode": "Dark Mode"},
    )

    print(f"Respondents: {result.n_respondents}")
    print(f"Features:    {result.n_features}")
    print()
    for feature in result.features:
        print(f"• {feature.feature_name}")
        print(f"    category: {feature.category.label}")
        print(f"    CS+:      {feature.satisfaction_coefficient:.3f}")
        print(f"    CS-:      {feature.dissatisfaction_coefficient:.3f}")
        print(f"    n:        {feature.n_responses}")
        print()


if __name__ == "__main__":
    main()
