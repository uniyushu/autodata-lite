from autodata.core.schemas import GeneratedExample, RubricItem, SourceDocument


def test_source_document_requires_text():
    doc = SourceDocument(id="x", text="hello")
    assert doc.text == "hello"


def test_generated_example_schema():
    ex = GeneratedExample(
        question_type="reasoning",
        context="context",
        question="question",
        reference_answer="answer",
        rubric=[RubricItem(criterion="criterion", weight=1)],
    )
    assert ex.rubric[0].weight == 1
