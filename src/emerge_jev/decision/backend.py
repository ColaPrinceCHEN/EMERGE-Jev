import httpx

from ..jevlocal.schema import validate_prediction


class HTTPDecisionBackend:
    def __init__(self, endpoint="http://127.0.0.1:8231", timeout=60):
        self.endpoint, self.timeout = endpoint.rstrip("/"), timeout

    async def predict(self, decision):
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
            response = await client.post(self.endpoint+"/decide", json=decision.to_dict())
            if response.is_error:
                try:
                    payload = response.json()
                except ValueError:
                    payload = None
                detail = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(detail, str) and detail.strip():
                    # Preserve the Jev server's reason in the episode trace, without logging the request.
                    raise httpx.HTTPStatusError(
                        f"Jev /decide HTTP {response.status_code}: {detail[:512]}",
                        request=response.request, response=response)
            response.raise_for_status()
            return validate_prediction(decision, response.json())

    async def health(self):
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
            response = await client.get(self.endpoint+"/health")
            response.raise_for_status()
            payload = response.json()
            if payload.get("ready") is not True:
                raise ValueError("decision model is not ready")
            return payload

