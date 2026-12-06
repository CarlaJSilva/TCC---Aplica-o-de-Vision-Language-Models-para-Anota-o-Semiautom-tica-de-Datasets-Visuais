"""Anota imagens com um VLM e um conjunto de textos (T0..T3), gravando as saídas brutas.

Modo "porclasse" (padrão): para cada (imagem, classe) roda SEMPRE a pergunta (se houver) e a detecção de
cada frase. As estratégias são aplicadas depois, sem nova inferência:
  E1 — pergunta → detecção: só mantém as caixas se a resposta liberar (pipeline original);
  E2 — só detecção: mantém todas as caixas.
Modo "conjunta": uma chamada por imagem com todas as classes e suas descrições (estratégia E3; só para
modelos que aceitam prompt livre, como os do OpenRouter).
Caixas menores que `area_minima` são descartadas. Labels em <saida>/labels-E1, labels-E2 ou labels-E3.

Retomável: chamadas já presentes em <saida>/brutos.jsonl não são refeitas. Chamadas com erro ficam
registradas (campo "erro") e são refeitas na próxima execução.

Uso:
    uv run --group moondream anotar --modelo moondream2 --texto prompts/T0-original.yaml \\
        --imagens dados/DS-03-piloto/images --saida experimentos/A-01-moondream2-T0
    uv run anotar --modelo qwen3-vl --modo conjunta --texto prompts/T2-descritivo.yaml ...
"""
import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from .prompts import carregar

EXTENSOES = {".jpg", ".jpeg", ".png"}


# ------------------------------------------------------------------ inferência

def chave(r: dict) -> tuple:
    rec = r.get("recorte")
    return (r["imagem"], r["classe"], r["tipo"], r["prompt"], tuple(rec) if rec else None)


def recortes(n: int, sobreposicao: float) -> list[tuple[float, float, float, float]]:
    """Grade n×n de recortes normalizados (x1, y1, x2, y2) com `sobreposicao` entre vizinhos."""
    if n <= 1:
        return []
    lado = 1 / (n - (n - 1) * sobreposicao)
    passo = (1 - lado) / (n - 1)
    inicios = [round(i * passo, 6) for i in range(n)]
    return [(x, y, round(x + lado, 6), round(y + lado, 6)) for y in inicios for x in inicios]


def da_imagem_inteira(b, rec):
    """Caixa normalizada dentro do recorte → coordenadas normalizadas da imagem inteira."""
    x1, y1, x2, y2 = rec
    w, h = x2 - x1, y2 - y1
    return (x1 + b[0] * w, y1 + b[1] * h, x1 + b[2] * w, y1 + b[3] * h)


def ler_brutos(caminho: Path) -> list[dict]:
    if not caminho.exists():
        return []
    return [json.loads(l) for l in caminho.read_text().splitlines() if l.strip()]


def classes_conjuntas(texto: dict) -> list[dict]:
    return [dict(id=c["id"], nome=c["nome"], descricao=c.get("descricao") or "; ".join(c["deteccao"]))
            for c in texto["classes"]]


def prompt_conjunto(texto: dict) -> str:
    """Identificador estável da chamada conjunta (muda se as descrições mudarem)."""
    return json.dumps(classes_conjuntas(texto), ensure_ascii=False, sort_keys=True)


def chamadas(texto: dict, modo: str, grade: list | None = None) -> list[tuple]:
    """(classe, tipo, prompt, recorte) a fazer por imagem; recorte None = imagem inteira."""
    if modo == "conjunta":
        p = prompt_conjunto(texto)
        return [(-1, "conjunta", p, None)] + [(-1, "conjunta", p, rec) for rec in (grade or [])]
    lista = []
    for c in texto["classes"]:
        if c.get("pergunta"):
            lista.append((c["id"], "pergunta", c["pergunta"], None))
        lista += [(c["id"], "deteccao", d, None) for d in c["deteccao"]]
    return lista


class TetoAtingido(Exception):
    pass


def anotar(backend, texto: dict, imagens: list[Path], brutos: Path, modo: str = "porclasse",
           teto_usd: float = float("inf"), log=print, grade: list | None = None) -> int:
    """Roda as chamadas que faltam e as acrescenta a `brutos`. Retorna o número de chamadas novas."""
    anteriores = ler_brutos(brutos)
    feitas = {chave(r) for r in anteriores if not r.get("erro") or r["tipo"] == "conjunta" and r.get("caixas")}
    gasto = [sum(r.get("custo_usd", 0) for r in anteriores)]
    lista = chamadas(texto, modo, grade)
    trava, novas = threading.Lock(), [0]
    conjuntas = classes_conjuntas(texto)

    def processar(args):
        n, img_path = args
        pendentes = [p for p in lista if (img_path.stem, *p) not in feitas]
        if not pendentes:
            return
        with Image.open(img_path) as im:
            imagem = ImageOps.exif_transpose(im).convert("RGB")
        contextos = {}

        def contexto(rec):
            if rec not in contextos:
                if rec is None:
                    contextos[rec] = backend.preparar(imagem)
                else:
                    W, H = imagem.size
                    contextos[rec] = backend.preparar(imagem.crop(
                        (round(rec[0] * W), round(rec[1] * H), round(rec[2] * W), round(rec[3] * H))))
            return contextos[rec]

        for classe, tipo, prompt, rec in pendentes:
            ctx = contexto(rec)
            if gasto[0] >= teto_usd:
                raise TetoAtingido(f"teto de US$ {teto_usd:.2f} atingido")
            t0 = time.perf_counter()
            if tipo == "pergunta":
                r = backend.perguntar(ctx, prompt)
                saida = {"resposta": r.texto}
            elif tipo == "deteccao":
                r = backend.detectar(ctx, prompt)
                saida = {"caixas": [list(map(float, b)) for b in r.caixas]}
            else:
                r = backend.detectar_conjunto(ctx, conjuntas)
                caixas = [(b[0], *(da_imagem_inteira(b[1:], rec) if rec else b[1:])) for b in r.caixas]
                saida = {"caixas": [[int(b[0]), *map(float, b[1:])] for b in caixas]}
                if rec:
                    saida["recorte"] = list(rec)
            reg = dict(imagem=img_path.stem, classe=classe, tipo=tipo, prompt=prompt,
                       tempo_s=round(time.perf_counter() - t0, 3), custo_usd=r.custo_usd, **saida)
            if r.erro:
                reg["erro"] = r.erro
            with trava:
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
                f.flush()
                novas[0] += 1
                gasto[0] += r.custo_usd
        log(f"[{n}/{len(imagens)}] {img_path.name}: {len(pendentes)} chamadas | gasto US$ {gasto[0]:.4f}")

    with open(brutos, "a") as f:
        trabalhos = list(enumerate(imagens, 1))
        if getattr(backend, "paralelo", 1) > 1:
            with ThreadPoolExecutor(backend.paralelo) as ex:
                list(ex.map(processar, trabalhos))
        else:
            for t in trabalhos:
                processar(t)
    return novas[0]


# ------------------------------------------------------------------ estratégias (offline)

def aprovado(resposta: str, aprovar_se: str, estrito: bool) -> bool:
    """estrito = regra do pipeline original (resposta começa com a palavra); senão aceita pontuação/espaços antes."""
    r = resposta.strip().lower()
    if estrito:
        return r.startswith(aprovar_se)
    m = re.match(r"^\W*(yes|no)\b", r)
    return bool(m) and m.group(1) == aprovar_se


def para_yolo(b) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in b)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def _linha(classe, b, area_min):
    xc, yc, w, h = para_yolo(b)
    return None if w * h < area_min else f"{classe} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def duplicada(a, b, iou_min=0.5, contencao_min=0.7) -> bool:
    """Caixas (x1, y1, x2, y2) do mesmo objeto: IoU alto ou a menor quase toda dentro da maior."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    uniao = area_a + area_b - inter
    menor = min(area_a, area_b)
    return (uniao > 0 and inter / uniao >= iou_min) or (menor > 0 and inter / menor >= contencao_min)


def mesclar(caixas: list[tuple]) -> list[tuple]:
    """Remove duplicatas por classe, mantendo a maior caixa de cada grupo. caixas: (classe, x1, y1, x2, y2)."""
    mantidas = []
    for c in sorted(caixas, key=lambda b: -(b[3] - b[1]) * (b[4] - b[2])):
        if not any(m[0] == c[0] and duplicada(m[1:], c[1:]) for m in mantidas):
            mantidas.append(c)
    return mantidas


def gerar_labels(brutos: list[dict], texto: dict, estrategia: str, imagens: list[str]) -> dict[str, list[str]]:
    """{imagem: linhas YOLO} para E1, E2, E3, E4 (imagem inteira + recortes) ou E4R (só recortes)."""
    assert estrategia in ("E1", "E2", "E3", "E4", "E4R")
    classes = {c["id"]: c for c in texto["classes"]}
    area_min = texto.get("area_minima", 0)
    saida = {n: [] for n in imagens}

    if estrategia in ("E3", "E4", "E4R"):
        p = prompt_conjunto(texto)
        usar = {"E3": (False,), "E4": (False, True), "E4R": (True,)}[estrategia]
        por_imagem = {n: [] for n in imagens}
        for r in brutos:
            if r["tipo"] == "conjunta" and r["prompt"] == p and r["imagem"] in saida \
                    and bool(r.get("recorte")) in usar:
                por_imagem[r["imagem"]] += [tuple(b) for b in r["caixas"] if b[0] in classes]
        for n, cxs in por_imagem.items():
            for c, *b in (mesclar(cxs) if estrategia != "E3" else cxs):
                if l := _linha(c, b, area_min):
                    saida[n].append(l)
        return saida

    estrito = bool(texto.get("original"))
    respostas = {(r["imagem"], r["classe"]): r["resposta"] for r in brutos
                 if r["tipo"] == "pergunta" and r["prompt"] == classes.get(r["classe"], {}).get("pergunta")}
    for r in brutos:
        c = classes.get(r["classe"])
        if r["tipo"] != "deteccao" or r["imagem"] not in saida or c is None or r["prompt"] not in c["deteccao"]:
            continue
        if estrategia == "E1" and c.get("pergunta"):
            resp = respostas.get((r["imagem"], r["classe"]))
            if resp is None or not aprovado(resp, c["aprovar_se"], estrito):
                continue
        for b in r["caixas"]:
            if l := _linha(r["classe"], b, area_min):
                saida[r["imagem"]].append(l)
    return saida


def escrever_labels(labels: dict[str, list[str]], pasta: Path):
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, linhas in labels.items():
        (pasta / f"{nome}.txt").write_text("".join(l + "\n" for l in linhas))


def listar_imagens(pasta: Path, limite: int = 0, lista: Path | None = None) -> list[Path]:
    imgs = sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXTENSOES)
    if lista:
        nomes = {l.strip() for l in lista.read_text().splitlines() if l.strip()}
        imgs = [p for p in imgs if p.stem in nomes]
    return imgs[:limite] if limite else imgs


def main(argv=None):
    from .modelos import MODELOS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=sorted(MODELOS))
    ap.add_argument("--texto", required=True, type=Path, help="Arquivo de textos (prompts/T*.yaml).")
    ap.add_argument("--modo", choices=["porclasse", "conjunta"], default="porclasse")
    ap.add_argument("--imagens", required=True, type=Path)
    ap.add_argument("--lista", type=Path, help="Arquivo com nomes de imagens (sem extensão) a processar.")
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--limite", type=int, default=0, help="Processa só as N primeiras imagens (teste).")
    ap.add_argument("--teto-usd", type=float, default=5.0, help="Para ao atingir este gasto acumulado.")
    ap.add_argument("--recortes", type=int, default=1,
                    help="Modo conjunta: também roda numa grade N×N de recortes (estratégias E4/E4R).")
    ap.add_argument("--sobreposicao", type=float, default=0.2, help="Sobreposição entre recortes vizinhos.")
    args = ap.parse_args(argv)

    texto = carregar(args.texto)
    imagens = listar_imagens(args.imagens, args.limite, args.lista)
    args.saida.mkdir(parents=True, exist_ok=True)
    brutos_path = args.saida / "brutos.jsonl"
    grade = recortes(args.recortes, args.sobreposicao) if args.modo == "conjunta" else []
    meta = dict(modelo=args.modelo, texto=texto["texto"], modo=args.modo, recortes=args.recortes,
                sobreposicao=args.sobreposicao, arquivo_texto=str(args.texto),
                imagens=str(args.imagens), n_imagens=len(imagens))
    (args.saida / "execucao.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    backend = MODELOS[args.modelo]()
    t0 = time.perf_counter()
    try:
        novas = anotar(backend, texto, imagens, brutos_path, args.modo, args.teto_usd, grade=grade)
        print(f"{novas} chamadas novas em {time.perf_counter() - t0:.1f} s")
    except TetoAtingido as e:
        print(f"[parado] {e}")

    brutos = ler_brutos(brutos_path)
    erros = sum(1 for r in brutos if r.get("erro"))
    print(f"gasto acumulado: US$ {sum(r.get('custo_usd', 0) for r in brutos):.4f} | registros com erro: {erros}")
    nomes = [p.stem for p in imagens]
    estrategias = ("E1", "E2") if args.modo == "porclasse" else ("E3", "E4", "E4R") if grade else ("E3",)
    for est in estrategias:
        labels = gerar_labels(brutos, texto, est, nomes)
        escrever_labels(labels, args.saida / f"labels-{est}")
        print(f"{est}: {sum(map(len, labels.values()))} caixas em {args.saida / f'labels-{est}'}")


if __name__ == "__main__":
    main()
