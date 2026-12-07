import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .schema import Candidate, Decision


def systemone(net, body):
    questions = body["questions"]
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 32:
        raise ValueError("provide 1..32 named questions")
    answers = {}
    for name, question in questions.items():
        kind = question["type"]
        text = question.get("instructions", question.get("question", ""))
        if kind in ("binary", "noul"):
            criteria = question.get("criteria", {})
            d = Decision(body["state"], text, (Candidate("true",criteria.get("true") or "Yes"),
                                              Candidate("false",criteria.get("false") or "No")))
        elif kind in ("choice", "score"):
            criteria = question["criteria"]
            if kind == "score" and isinstance(criteria, list):
                criteria = {str(i): text for i,text in enumerate(criteria)}
            if not isinstance(criteria, dict):
                raise ValueError("choice criteria must be an object; score criteria an object or list")
            d = Decision(body["state"], text, tuple(Candidate(k,v or k) for k,v in criteria.items()))
        else:
            raise ValueError(f"unsupported question type: {kind}")
        p = net.predict(d)["probabilities"]
        if kind in ("binary", "noul"):
            answers[name] = {"type": "noul", "noul": p["true"]}
        elif kind == "score":
            score = sum(i*p[c.id] for i,c in enumerate(d.candidates))
            answers[name] = {"type": "score", "score": score, "normalized_score": score/(len(d.candidates)-1),
                             "probabilities": {str(i):p[c.id] for i,c in enumerate(d.candidates)},
                             "confidence": max(p.values())}
        else:
            answers[name] = {"type": "choice", "probabilities": p, "choice": max(p,key=p.__getitem__),
                             "confidence": max(p.values())}
    return {"model": "emerge-jev-local", "answers": answers, "usage": {}}


def make_server(net, host="127.0.0.1", port=8231):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, body):
            raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def do_GET(self):
            if self.path != "/health":
                return self.send_json(404, {"error": "unknown endpoint"})
            self.send_json(200, {"ready": True, "format": "emerge_jev.local.v1", "protocol": net.protocol(),
                                 "model": net.config.checkpoint or net.config.model_path})

        def do_POST(self):
            if self.path not in ("/decide", "/v1/systemone"):
                return self.send_json(404, {"error": "unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024*1024:
                    return self.send_json(413, {"error": "body must be between 1 byte and 1 MiB"})
                body = json.loads(self.rfile.read(length))
                result = net.predict(Decision.from_dict(body)) if self.path == "/decide" else systemone(net, body)
            except (ValueError, TypeError, KeyError) as exc:
                return self.send_json(400, {"error": str(exc)})
            except Exception as exc:
                return self.send_json(500, {"error": f"model inference failed: {type(exc).__name__}"})
            self.send_json(200, result)

        def log_message(self, *args):
            pass

    class SerialServer(HTTPServer):
        request_queue_size = 128

    return SerialServer((host, port), Handler)
