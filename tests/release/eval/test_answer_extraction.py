import pytest

from stager.eval.answer_extraction import extract_label


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("Necrosis is a key finding", 3),
        ("This is a key finding", None),
        ("The specimen contains a B cell", None),
        ("A key finding is necrosis", 3),
        ("a", 1),
        ("(B) Hemorrhage", 2),
        ("C. Necrosis", 3),
        ("Option d: Fibrosis", 4),
    ],
)
def test_four_choice_letter_extraction(prediction: str, expected: int | None) -> None:
    result = extract_label(
        prediction,
        benchmark_name="tcga_slidebench",
        options=["Edema", "Hemorrhage", "Necrosis", "Fibrosis"],
    )

    assert result.label == expected


def test_numeric_option_answer_still_represents_an_index() -> None:
    result = extract_label(
        "4", benchmark_name="tcga_slidebench", options=["2", "3", "4", "5"]
    )

    assert result.label == 4
