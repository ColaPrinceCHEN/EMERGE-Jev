import sys
from pathlib import Path

from emerge_jev.jevlocal.server import systemone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"third_party/JevAgentHarness/research/src"))


def test_upstream_agent_harness_encodes_and_decodes_local_answers():
    from jevharness.decision.jev import answer_from_wire, question_to_wire
    from jevharness.decision.types import Choice, Noul, Score

    class ModelFixture:
        def predict(self, decision):
            legal = [c.id for c in decision.candidates if c.legal]
            return {"probabilities":{c.id:1/len(legal) if c.legal else 0 for c in decision.candidates}}

    questions = [Choice("next?",["observe","execute"]),Noul("done?"),Score("progress?",scale=(1,3))]
    body = {"state":{}, "questions":{q.id:question_to_wire(q) for q in questions}}
    result = systemone(ModelFixture(),body)
    answers = [answer_from_wire(q,result["answers"][q.id]) for q in questions]
    assert answers[0].distribution == {"observe":.5,"execute":.5}
    assert answers[1].p_yes == .5
    assert answers[2].value == 2.
