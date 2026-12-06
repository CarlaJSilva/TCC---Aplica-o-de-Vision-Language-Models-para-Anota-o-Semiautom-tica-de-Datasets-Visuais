"""Backends de VLM. Cada backend responde perguntas sobre a imagem e detecta objetos por texto.

Interface usada por `anotar`:
    b = Backend()
    ctx = b.preparar(imagem_pil)                         # ex.: codificação da imagem, reutilizada
    b.perguntar(ctx, "Is there ...?") -> Resposta(texto)
    b.detectar(ctx, "pothole") -> Resposta(caixas=[(x1, y1, x2, y2), ...])      # normalizado 0–1
    b.detectar_conjunto(ctx, classes) -> Resposta(caixas=[(id, x1, y1, x2, y2), ...])   # estratégia E3
`paralelo` indica quantas imagens podem ser processadas ao mesmo tempo.
"""
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

ENV = Path(__file__).resolve().parents[1] / ".env"


@dataclass
class Resposta:
    texto: str | None = None
    caixas: list = field(default_factory=list)
    custo_usd: float = 0.0
    erro: str | None = None


class Moondream2:
    nome = "moondream2"
    paralelo = 1
    REPO, REVISAO = "vikhyatk/moondream2", "2025-06-21"

    def __init__(self, device: str = "mps"):
        import torch
        from transformers import AutoModelForCausalLM

        self.modelo = AutoModelForCausalLM.from_pretrained(
            self.REPO, revision=self.REVISAO, trust_remote_code=True,
            dtype=torch.bfloat16, device_map={"": device})

    def preparar(self, imagem: Image.Image):
        return self.modelo.encode_image(imagem)

    def perguntar(self, ctx, pergunta: str) -> Resposta:
        return Resposta(texto=self.modelo.query(ctx, pergunta)["answer"])

    def detectar(self, ctx, objeto: str) -> Resposta:
        objs = self.modelo.detect(ctx, objeto)["objects"]
        return Resposta(caixas=[(o["x_min"], o["y_min"], o["x_max"], o["y_max"]) for o in objs])


# ------------------------------------------------------------------ OpenRouter

def chave_openrouter() -> str:
    """Lê OPENROUTER_API_KEY do ambiente ou de .env (sem imprimir)."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    if ENV.exists():
        for linha in ENV.read_text().splitlines():
            k, _, v = linha.partition("=")
            if k.strip() == "OPENROUTER_API_KEY" and v.strip():
                return v.strip()
    raise SystemExit("Defina OPENROUTER_API_KEY em .env")


def extrair_json(texto: str):
    """Aceita JSON puro ou dentro de bloco ```json```."""
    t = texto.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(t)


def converter_caixa(v, ordem: str, escala: float):
    """Lista de 4 números do modelo → (x1, y1, x2, y2) normalizado 0–1. None se malformada."""
    if not isinstance(v, (list, tuple)) or len(v) != 4 or not all(isinstance(n, (int, float)) for n in v):
        return None
    a, b, c, d = (n / escala for n in v)
    return (b, a, d, c) if ordem == "yxyx" else (a, b, c, d)


ESQUEMA_CAIXAS = {
    "type": "object",
    "properties": {"boxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"},
                                                        "minItems": 4, "maxItems": 4}}},
    "required": ["boxes"], "additionalProperties": False,
}


def esquema_conjunto(nomes: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {"boxes": {"type": "array", "items": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": nomes},
                           "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}},
            "required": ["label", "box"], "additionalProperties": False}}},
        "required": ["boxes"], "additionalProperties": False,
    }


class OpenRouter:
    """Modelo via OpenRouter. `ordem` é a convenção nativa de caixas do modelo (escala 0–1000)."""
    URL = "https://openrouter.ai/api/v1/chat/completions"
    paralelo = 8

    def __init__(self, nome: str, modelo: str, ordem: str, extra: dict | None = None, max_lado: int = 1920):
        self.nome, self.modelo, self.ordem, self.extra, self.max_lado = nome, modelo, ordem, extra or {}, max_lado
        self.chave = chave_openrouter()
        self.formato = "[ymin, xmin, ymax, xmax]" if ordem == "yxyx" else "[xmin, ymin, xmax, ymax]"

    def preparar(self, imagem: Image.Image) -> str:
        im = imagem.copy()
        im.thumbnail((self.max_lado, self.max_lado))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def _chamar(self, ctx: str, texto: str, esquema: dict | None = None, tentativas: int = 4):
        corpo = {"model": self.modelo, "temperature": 0, "usage": {"include": True},
                 "messages": [{"role": "user", "content": [
                     {"type": "image_url", "image_url": {"url": ctx}}, {"type": "text", "text": texto}]}],
                 **self.extra}
        if esquema:
            corpo["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "caixas", "strict": True, "schema": esquema}}
        req = urllib.request.Request(self.URL, data=json.dumps(corpo).encode(), method="POST", headers={
            "Authorization": f"Bearer {self.chave}", "Content-Type": "application/json"})
        for i in range(tentativas):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    d = json.loads(r.read())
                if "error" in d:
                    raise RuntimeError(str(d["error"])[:300])
                custo = float((d.get("usage") or {}).get("cost") or 0)
                return d["choices"][0]["message"].get("content") or "", custo
            except (urllib.error.URLError, TimeoutError, RuntimeError, KeyError) as e:
                codigo = getattr(e, "code", None)
                if i == tentativas - 1 or (codigo is not None and codigo < 500 and codigo != 429):
                    detalhe = e.read().decode()[:300] if hasattr(e, "read") else ""
                    raise RuntimeError(f"{e} {detalhe}".strip()) from e
                time.sleep(2 ** i * 2)

    def perguntar(self, ctx, pergunta: str) -> Resposta:
        try:
            texto, custo = self._chamar(ctx, pergunta)
            return Resposta(texto=texto, custo_usd=custo)
        except RuntimeError as e:
            return Resposta(texto="", erro=str(e))

    def detectar(self, ctx, objeto: str) -> Resposta:
        prompt = (f"Detect every instance of: {objeto}. Return JSON {{\"boxes\": [{self.formato}, ...]}} "
                  "with integer coordinates normalized to 0-1000. If there is none, return {\"boxes\": []}.")
        try:
            texto, custo = self._chamar(ctx, prompt, ESQUEMA_CAIXAS)
            dados = extrair_json(texto)
        except (RuntimeError, ValueError) as e:
            return Resposta(erro=str(e)[:300])
        caixas = [c for c in (converter_caixa(b, self.ordem, 1000) for b in dados.get("boxes", [])) if c]
        return Resposta(caixas=caixas, custo_usd=custo)

    def detectar_conjunto(self, ctx, classes: list[dict]) -> Resposta:
        """classes: [{id, nome, descricao}] — uma chamada para todas (estratégia E3)."""
        linhas = "\n".join(f"- {c['nome']}: {c['descricao']}" for c in classes)
        prompt = ("Detect every instance of the following classes in this street image. "
                  f"Return JSON {{\"boxes\": [{{\"label\": <class name>, \"box\": {self.formato}}}, ...]}} "
                  "with integer coordinates normalized to 0-1000, using the exact class names below. "
                  "If none are present, return {\"boxes\": []}.\n" + linhas)
        ids = {c["nome"]: c["id"] for c in classes}
        try:
            texto, custo = self._chamar(ctx, prompt, esquema_conjunto(list(ids)))
            dados = extrair_json(texto)
        except (RuntimeError, ValueError) as e:
            return Resposta(erro=str(e)[:300])
        caixas, desconhecidas = [], 0
        for b in dados.get("boxes", []):
            c = converter_caixa(b.get("box"), self.ordem, 1000) if isinstance(b, dict) else None
            if c is None or b.get("label") not in ids:
                desconhecidas += 1
                continue
            caixas.append((ids[b["label"]], *c))
        erro = f"{desconhecidas} caixas descartadas (classe desconhecida ou malformada)" if desconhecidas else None
        return Resposta(caixas=caixas, custo_usd=custo, erro=erro)


MODELOS = {
    "moondream2": Moondream2,
    "qwen3-vl": lambda: OpenRouter("qwen3-vl", "qwen/qwen3-vl-235b-a22b-instruct", "xyxy"),
    "gemini-flash": lambda: OpenRouter("gemini-flash", "google/gemini-3.8-flash", "yxyx",
                                       extra={"reasoning": {"effort": "low"}}),
    # mesma família, variante em lote do OpenRouter (preço ~55% menor; latência a verificar)
    "gemini-flash-lote": lambda: OpenRouter("gemini-flash-lote", "google/gemini-3.8-flash:batch", "yxyx",
                                            extra={"reasoning": {"effort": "low"}}),
}
