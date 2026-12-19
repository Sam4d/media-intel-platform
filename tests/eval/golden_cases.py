from dataclasses import dataclass

from media_intel.intelligence.grounding import SourceArticle


@dataclass(frozen=True)
class GoldenGroundingCase:
    name: str
    claims: list[str]
    expected_statuses: list[str]


def build_golden_grounding_case() -> tuple[list[SourceArticle], GoldenGroundingCase]:
    sources = [
        SourceArticle(
            index=1,
            article_id=501,
            title="Airbus lifts A350 output as European airlines expand fleets",
            body=(
                "Airbus ramped A350 assembly in Toulouse while European carriers "
                "added long-haul capacity."
            ),
            source_domain="wire.example",
            url="https://wire.example/a350",
            published_at="2026-12-19T10:00:00+00:00",
        ),
        SourceArticle(
            index=2,
            article_id=502,
            title="Regulators halt unverified fuel claim in aviation bulletin",
            body=(
                "Aviation authorities confirmed no fleet grounding occurred during "
                "routine inspection checks."
            ),
            source_domain="regulator.example",
            url="https://regulator.example/bulletin",
            published_at="2026-12-19T11:00:00+00:00",
        ),
    ]
    case = GoldenGroundingCase(
        name="aerospace_grounding_suite",
        claims=[
            "Airbus ramped A350 assembly in Toulouse as carriers expanded fleets. [1]",
            "Airbus delivered 412 jets in Q4 with $9B profit. [1]",
            "Authorities grounded the entire fleet during inspection checks. [2]",
            "Unattributed market rumor with no citation.",
        ],
        expected_statuses=["supported", "unsupported", "unsupported", "unsupported"],
    )
    return sources, case
