"""Graphs of the DIMACS benchmarks as maximum independent set instances.

Two collections, downloaded once into data/raw/dimacs/:
  - the clique benchmark of the second DIMACS challenge, from the Network
    Repository (one zip per graph, Matrix Market); a maximum clique of a graph
    is a maximum independent set of its complement, so the instance is the
    complement (prefix clq_);
  - the coloring benchmark (https://mat.tepper.cmu.edu/COLOR/instances/,
    ascii .col and binary .col.b); the instance is the graph itself
    (prefix col_).

Graphs with more than MAX_EDGES edges once complemented, or fewer than 20
vertices, are left out. The instances go to data/instances/dimacs/all/ with
their metadata, and data/instances/dimacs/graphs.csv lists their sizes.
p-hat300-1 and p-hat300-2 are not on the Network Repository and are missing.

    python3 experiments/dimacs/prepare_instances.py
"""
import csv
import io
import os
import tarfile
import urllib.request
import zipfile

RAW = "data/raw/dimacs"
OUT = "data/instances/dimacs"
MAX_EDGES = 30000

CLIQUE = """brock200-1 brock200-2 brock200-3 brock200-4 brock400-1 brock400-2 brock400-3 brock400-4
brock800-1 brock800-2 brock800-3 brock800-4 c-fat200-1 c-fat200-2 c-fat200-5 c-fat500-1 c-fat500-2
c-fat500-5 c-fat500-10 hamming6-2 hamming6-4 hamming8-2 hamming8-4 hamming10-2 hamming10-4
johnson8-2-4 johnson8-4-4 johnson16-2-4 johnson32-2-4 keller4 keller5 MANN-a9 MANN-a27 MANN-a45
p-hat300-3 p-hat500-1 p-hat500-2 p-hat500-3 p-hat700-1 p-hat700-2 p-hat700-3 p-hat1000-1
p-hat1000-2 p-hat1000-3 san200-0-7-1 san200-0-7-2 san200-0-9-1 san200-0-9-2 san200-0-9-3
san400-0-5-1 san400-0-7-1 san400-0-7-2 san400-0-7-3 san400-0-9-1 san1000 sanr200-0-7 sanr200-0-9
sanr400-0-5 sanr400-0-7 gen200-p0-9-44 gen200-p0-9-55 gen400-p0-9-55 gen400-p0-9-65 gen400-p0-9-75
C125-9 C250-9 C500-9 C1000-9 DSJC500-5 DSJC1000-5""".split()
CLIQUE_URL = "https://nrvis.com/download/data/dimacs/{}.zip"
COLORING_URL = "https://mat.tepper.cmu.edu/COLOR/instances/instances.tar"


def download(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response, open(path + ".part", "wb") as f:
            f.write(response.read())
        os.replace(path + ".part", path)
    return path


def edge(u, v):
    return (u, v) if u < v else (v, u)


def from_mtx(text):
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("%")]
    n = int(lines[0].split()[0])
    edges = {edge(int(u) - 1, int(v) - 1) for u, v, *_ in (l.split() for l in lines[1:]) if u != v}
    return n, edges


def from_col(text):
    n, edges = None, set()
    for fields in (l.split() for l in text.splitlines()):
        if fields and fields[0] == "p":
            n = int(fields[2])
        elif fields and fields[0] == "e" and fields[1] != fields[2]:
            edges.add(edge(int(fields[1]) - 1, int(fields[2]) - 1))
    return n, edges


def from_col_b(data):
    """Binary format of the coloring benchmark: the length of the preamble,
    the preamble, then row i of the lower triangle in (i + 8) // 8 bytes,
    the most significant bit first."""
    end = data.index(b"\n")
    length = int(data[:end])
    n = m = None
    for fields in (l.split() for l in data[end + 1:end + 1 + length].decode().splitlines()):
        if fields and fields[0] == "p":
            n, m = int(fields[2]), int(fields[3])
    position, edges = end + 1 + length, set()
    for i in range(n):
        size = (i + 8) // 8
        row = data[position:position + size]
        position += size
        edges.update((j, i) for j in range(i) if row[j // 8] & (0x80 >> (j % 8)))
    assert m in (len(edges), 2 * len(edges)), (n, m, len(edges))
    return n, edges


def write(name, n, edges, source):
    path = f"{OUT}/all/{name}.mis"
    with open(path, "w") as f:
        f.write(f"MIS_INSTANCE 1\nn {n}\nm {len(edges)}\n")
        f.writelines(f"{u} {v}\n" for u, v in sorted(edges))
    with open(path + ".meta", "w") as f:
        f.write('INSTANCE_METADATA 1\nproblem_type "MIS"\ngenerator_type "dimacs"\ngenerator_version "1.0"\n'
                f'parameter.name "{name[4:]}"\nparameter.source "{source}"\n')
    return {"instance": f"{name}.mis", "source": source, "n": n, "m": len(edges),
            "mean_degree": round(2 * len(edges) / n, 2)}


def main():
    os.makedirs(f"{OUT}/all", exist_ok=True)
    graphs = []
    for name in CLIQUE:
        archive = zipfile.ZipFile(download(CLIQUE_URL.format(name), f"{RAW}/clique/{name}.zip"))
        mtx = next(x for x in archive.namelist() if x.endswith(".mtx"))
        n, edges = from_mtx(archive.read(mtx).decode())
        complement = {(u, v) for u in range(n) for v in range(u + 1, n)} - edges
        graphs.append((f"clq_{name}", n, complement, "complement of a graph of the DIMACS clique benchmark"))
    with tarfile.open(download(COLORING_URL, f"{RAW}/coloring/instances.tar")) as archive:
        for member in archive.getmembers():
            data = archive.extractfile(member).read()
            if member.name.endswith(".col.b"):
                n, edges = from_col_b(data)
                name = member.name[:-6]
            elif member.name.endswith(".col"):
                n, edges = from_col(data.decode(errors="replace"))
                name = member.name[:-4]
            else:
                continue
            if n is None:  # myciel2.col has no "p" line; 5 vertices anyway
                continue
            graphs.append((f"col_{name}", n, edges, "graph of the DIMACS coloring benchmark"))
    rows = [write(name, n, edges, source) for name, n, edges, source in graphs
            if n >= 20 and len(edges) <= MAX_EDGES]
    with open(f"{OUT}/graphs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} instances in {OUT}/all")


if __name__ == "__main__":
    main()
