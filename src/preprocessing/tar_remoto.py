"""Lista e baixa arquivos de dentro de um .tar remoto do M100 (Zenodo) sem baixar o .tar inteiro.

Usa requisições HTTP Range: lê só os cabeçalhos de 512 bytes e pula o conteúdo.
O índice do .tar é lido uma vez e salvo em data/raw/.indice_<mes>.json; as próximas
execuções usam o índice salvo (instantâneo). Downloads rodam em paralelo e são
retomáveis: arquivo já baixado com o tamanho certo é pulado.

Listar:  python src/preprocessing/tar_remoto.py listar 22-06
Baixar:  python src/preprocessing/tar_remoto.py baixar 22-06 data/raw "filtro1" "filtro2" ...
         (baixa todo arquivo cujo caminho contém QUALQUER um dos filtros)
Opções:  --paralelo N   (padrão 4 downloads simultâneos)
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# Registro Zenodo de cada mês do M100 (ExaData). Meses de 2020 estão no 7588815.
REGISTROS = {"22-03": 7590061, "22-04": 7590308, "22-05": 7590547, "22-06": 7590555,
             "22-07": 7590565, "22-08": 7590574, "22-09": 7590583}
URL = "https://zenodo.org/records/{reg}/files/{mes}.tar?download=1"


def abrir(url, ini, fim, tentativas=8):
    """Abre uma faixa de bytes, repetindo com espera crescente se o Zenodo cortar a conexão."""
    for i in range(tentativas):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={ini}-{fim}"})
            return urllib.request.urlopen(req, timeout=120)
        except Exception as e:
            espera = min(2 ** i, 60)
            print(f"  (erro: {e}; tentando de novo em {espera}s)", file=sys.stderr)
            time.sleep(espera)
    raise RuntimeError("Zenodo não respondeu depois de várias tentativas")


def ler(url, ini, fim):
    with abrir(url, ini, fim) as r:
        return r.read()


def montar_indice(url):
    """Percorre os cabeçalhos do tar e devolve [(nome, inicio_dados, tamanho), ...]."""
    itens, pos, nome_longo = [], 0, None
    while True:
        h = ler(url, pos, pos + 511)
        if len(h) < 512 or h == b"\0" * 512:
            return itens
        nome = h[0:100].split(b"\0")[0].decode()
        prefixo = h[345:500].split(b"\0")[0].decode()
        if prefixo:
            nome = prefixo + "/" + nome
        tam = int(h[124:136].split(b"\0")[0].strip() or b"0", 8)
        tipo = h[156:157]
        dados = pos + 512
        if tipo == b"L":
            nome_longo = ler(url, dados, dados + tam - 1).split(b"\0")[0].decode()
        elif tipo == b"x":
            for linha in ler(url, dados, dados + tam - 1).decode(errors="ignore").splitlines():
                if " path=" in linha:
                    nome_longo = linha.split(" path=", 1)[1]
        elif tipo in (b"0", b"\0"):
            itens.append((nome_longo or nome, dados, tam))
            nome_longo = None
        if len(itens) % 50 == 0 and tipo in (b"0", b"\0"):
            print(f"  índice: {len(itens)} arquivos lidos...", file=sys.stderr)
        pos = dados + ((tam + 511) // 512) * 512


def indice(mes, pasta_cache):
    os.makedirs(pasta_cache, exist_ok=True)
    cache = os.path.join(pasta_cache, f".indice_{mes}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    print(f"Lendo o índice de {mes}.tar (só na primeira vez, alguns minutos)...", file=sys.stderr)
    itens = montar_indice(URL.format(reg=REGISTROS.get(mes, 7588815), mes=mes))
    with open(cache, "w") as f:
        json.dump(itens, f)
    return itens


def baixar_um(url, nome, ini, tam, destino):
    caminho = os.path.join(destino, nome)
    if os.path.exists(caminho) and os.path.getsize(caminho) == tam:
        return f"já existe  {nome}"
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    tmp = caminho + ".parcial"
    with abrir(url, ini, ini + tam - 1) as r, open(tmp, "wb") as f:
        while bloco := r.read(1 << 20):
            f.write(bloco)
    if os.path.getsize(tmp) != tam:
        raise RuntimeError(f"tamanho errado em {nome}")
    os.replace(tmp, caminho)
    return f"ok ({tam/1e6:.0f} MB)  {nome}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["listar", "baixar"])
    ap.add_argument("mes")
    ap.add_argument("destino", nargs="?", default="data/raw")
    ap.add_argument("filtros", nargs="*")
    ap.add_argument("--paralelo", type=int, default=4)
    a = ap.parse_args()

    itens = indice(a.mes, a.destino)
    url = URL.format(reg=REGISTROS.get(a.mes, 7588815), mes=a.mes)

    if a.acao == "listar":
        total = {}
        for nome, _, tam in itens:
            plugin = next((p for p in nome.split("/") if p.startswith("plugin=")), "?")
            n, s = total.get(plugin, (0, 0))
            total[plugin] = (n + 1, s + tam)
            print(f"{tam/1e6:10.1f} MB  {nome}")
        print("\nResumo por plugin:")
        for p, (n, s) in sorted(total.items()):
            print(f"  {p:30s} {n:4d} arquivos  {s/1e9:7.2f} GB")
        return

    if not a.filtros:
        sys.exit("Informe pelo menos um filtro.")
    escolhidos = [i for i in itens if any(f in i[0] for f in a.filtros)]
    print(f"{len(escolhidos)} arquivos, {sum(t for _, _, t in escolhidos)/1e9:.2f} GB. "
          f"Baixando com {a.paralelo} em paralelo...")
    with ThreadPoolExecutor(a.paralelo) as ex:
        futs = [ex.submit(baixar_um, url, n, i, t, a.destino) for n, i, t in escolhidos]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                print(f"[{k}/{len(futs)}] {fu.result()}")
            except Exception as e:
                print(f"[{k}/{len(futs)}] FALHOU: {e}  (rode o comando de novo para retomar)")


if __name__ == "__main__":
    main()
