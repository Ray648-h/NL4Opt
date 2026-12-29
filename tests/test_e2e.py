import unittest

import torch

from e2e.alignment import audit_alignment
from e2e.bio import bio_tags_to_spans
from e2e.task2_inputs import build_task2_records, predicted_order_mapping
from e2e.trigger_audit import audit_dataset
from task1.baseline.model.crf_compat import ConditionalRandomField, allowed_transitions


DOCUMENT = "Make tables and dining chairs to maximize profit."
TOKENS = [
    {"id": 0, "text": "Make", "start": 0, "end": 4, "ws": True},
    {"id": 1, "text": "tables", "start": 5, "end": 11, "ws": True},
    {"id": 2, "text": "and", "start": 12, "end": 15, "ws": True},
    {"id": 3, "text": "dining", "start": 16, "end": 22, "ws": True},
    {"id": 4, "text": "chairs", "start": 23, "end": 29, "ws": True},
    {"id": 5, "text": "to", "start": 30, "end": 32, "ws": True},
    {"id": 6, "text": "maximize", "start": 33, "end": 41, "ws": True},
    {"id": 7, "text": "profit", "start": 42, "end": 48, "ws": False},
    {"id": 8, "text": ".", "start": 48, "end": 49, "ws": False},
]


class BioConversionTests(unittest.TestCase):
    def test_round_trip_and_repair(self):
        tags = ["O", "B-VAR", "O", "I-VAR", "I-VAR", "O", "B-OBJ_DIR", "B-OBJ_NAME", "O"]
        spans, repairs = bio_tags_to_spans(DOCUMENT, TOKENS, tags)
        self.assertEqual([span["text"] for span in spans], ["tables", "dining chairs", "maximize", "profit"])
        self.assertEqual(len(repairs), 1)
        self.assertEqual(repairs[0]["repaired_tag"], "B-VAR")
        self.assertTrue(all(DOCUMENT[s["start"] : s["end"]] == s["text"] for s in spans))

    def test_invalid_offsets_fail(self):
        tokens = [dict(token) for token in TOKENS]
        tokens[1]["start"] = 4
        with self.assertRaises(ValueError):
            bio_tags_to_spans(DOCUMENT, tokens, ["O"] * len(tokens))


class Task2InputTests(unittest.TestCase):
    def test_gold_cannot_create_prompts_or_variables(self):
        from scripts.phase10_pipeline import records
        row = dict(problem_id="p", document=DOCUMENT, tokens=TOKENS,
                   bio_tags=["O"] * len(TOKENS), order_mapping={"gold": 0},
                   entities=[{"label":"OBJ_DIR"}], const_declarations=[{}],
                   obj_declaration={"direction":"maximize"})
        prompts, report = records(row)
        self.assertEqual(prompts, [])
        self.assertEqual(report["predicted_variable_count"], 0)

    def test_prediction_only_records(self):
        tags = ["O", "B-VAR", "O", "B-VAR", "I-VAR", "O", "B-OBJ_DIR", "B-OBJ_NAME", "O"]
        spans, _ = bio_tags_to_spans(DOCUMENT, TOKENS, tags)
        prediction = {"problem_id": "p1", "document": DOCUMENT, "tokens": TOKENS, "entities": spans}
        records, diagnostics = build_task2_records(prediction)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["prompt"], "<OBJ_DIR> maximize </OBJ_DIR>")
        self.assertEqual(records[0]["order_mapping_source"], "task1_pred_first_occurrence")
        self.assertNotIn("obj_declaration", records[0])
        self.assertEqual(diagnostics["predicted_variable_count"], 2)

    def test_duplicate_variable_surface(self):
        spans = [
            {"label": "VAR", "text": "Tables", "start": 0, "end": 6},
            {"label": "VAR", "text": "tables", "start": 10, "end": 16},
        ]
        mapping = predicted_order_mapping(spans)
        self.assertEqual(mapping, {"Tables": 0, "tables": 0})


class AlignmentTests(unittest.TestCase):
    def test_alignment_is_by_tokens_not_position(self):
        conll = [["second"], ["first"]]
        generation = [
            ("a", {"tokens": [{"text": "first"}]}),
            ("b", {"tokens": [{"text": "second"}]}),
        ]
        report = audit_alignment(conll, generation)
        self.assertEqual(report["alignment_rate"], 1.0)
        self.assertEqual([row["conll_index"] for row in report["mappings"]], [1, 0])

    def test_explicit_whitespace_tokens_are_ignored(self):
        report = audit_alignment(
            [["A", "problem"]],
            [("p", {"tokens": [{"text": "A"}, {"text": " "}, {"text": "problem"}]})],
        )
        self.assertEqual(report["status_counts"], {"matched": 1})


class TriggerAuditTests(unittest.TestCase):
    def test_zip_losses_are_explicit(self):
        content = {
            "obj_declaration": {"type": "objective"},
            "const_declarations": [{"type": "linear"}, {"type": "linear"}],
            "spans": [
                {"label": "OBJ_DIR", "text": "maximize"},
                {"label": "CONST_DIR", "text": "at most"},
                {"label": "CONST_DIR", "start": 10, "end": 12},
            ],
        }
        report = audit_dataset([("p1", content)])
        self.assertEqual(report["totals"]["declaration_count"], 3)
        self.assertEqual(report["totals"]["usable_trigger_count"], 2)
        self.assertEqual(report["totals"]["declarations_dropped_by_zip"], 1)
        self.assertEqual(report["totals"]["missing_text_trigger_count"], 1)


class CrfCompatibilityTests(unittest.TestCase):
    def test_bio_constraints_loss_gradient_and_decode(self):
        labels = {0: "O", 1: "B-X", 2: "I-X", 3: "B-Y", 4: "I-Y"}
        crf = ConditionalRandomField(len(labels), allowed_transitions("BIO", labels))
        emissions = torch.randn(2, 4, len(labels), requires_grad=True)
        tags = torch.tensor([[1, 2, 0, 3], [0, 3, 4, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
        loss = -crf(emissions, tags, mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(emissions.grad)
        decoded = crf.viterbi_tags(emissions.detach(), mask)
        for path, _ in decoded:
            names = [labels[index] for index in path]
            self.assertNotEqual(names[0][:1], "I")
            for previous, current in zip(names, names[1:]):
                if current.startswith("I-"):
                    self.assertIn(previous[:1], {"B", "I"})
                    self.assertEqual(previous[1:], current[1:])


if __name__ == "__main__":
    unittest.main()
