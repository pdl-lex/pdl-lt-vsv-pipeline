# pdl-lt-vsv-pipeline (Version: Leipzig 0.3)

Datenpipeline für das Tool **„Visualisierung Semantischer Vektoren" (VSV)**
([`pdl-lt-vsv`](../pdl-lt-vsv)). Sie erzeugt aus einem Textkorpus ein
Vektor-Bundle, das VSV direkt laden kann. Beispielkorpus: Bundestagsreden
2013–2026 (CPP-BT, siehe Preprocessing-Notebook).

## Stufen

| Stufe            | Notebook                                       | Ergebnis                                |
|------------------|------------------------------------------------|-----------------------------------------|
| 1 Preprocessing  | `stages/01_preprocessing/pipeline_pre_ppmi.py` | KWIC-Treffer, Kookkurrenzen             |
| 2 Embedding      | `stages/02_embedding/pipeline_emb_ppmi.py`     | PPMI-SVD-Vektoren je Wort × Zeitscheibe |
| 3 Postprocessing | `stages/03_postprocessing/pipeline_post.py`    | fertiges Bundle (JSON)                  |

`*_diagnose.py` und `*_demo.py` sind begleitende Notebooks zur Prüfung von
Verfahrensentscheidungen. Die Korpusdateien (`stages/01_preprocessing/input/<projekt>/`)
sind nicht im Repo.

## Projekte und Ordner

Ein Projekt ist ein Korpus mit seinen Einstellungen. Derzeit gibt es zwei:
`bundestag` (Bundestagsreden, CPP-BT) und `zeitenwende` (Zeitungen und
Zeitschriften). Die Projekt-ID wird in jedem Notebook in der ersten
Einstellungszelle gesetzt und steht in allen Dateinamen.

Jede Stufe hat je Projekt zwei Ordner:

- **`input/<projekt>/`**: alles, was in dieser Stufe verarbeitet wird, also die
  Quelldateien und auch die Zwischenergebnisse, die das Notebook später selbst
  wieder einliest (z. B. KWIC-Treffer, lemmatisierte Treffer).
- **`output/<projekt>/`**: die Ergebnisse, die in dieser Stufe nicht mehr
  verändert werden. Alles, was vom Zeitraster abhängt, liegt in
  `output/<projekt>/<raster>/` (`quarter`, `halfyear`, `year`).

Die nächste Stufe liest direkt aus `output/` der vorigen, **kopiert wird
nichts**. Einen eigenen `input/`-Ordner hat eine Stufe nur, wenn sie zusätzliche
Eingaben braucht.

```
stages/01_preprocessing/
  input/<projekt>/            Korpus, Zielwortliste, facet_values_*.csv,
                              kwic_hits_<projekt>.csv, kwic_hits_lemmatized_stanza_<projekt>.parquet
  output/<projekt>/           speaker_names_, spelling_map_, feminine_base_map_<projekt>.csv, …
  output/<projekt>/<raster>/  kwic_hits_sliced_, cooc_counts_, corpus_meta_<projekt>_<raster>.*
stages/02_embedding/
  input/<projekt>/<raster>/   nur Zwischenspeicher der Diagnose (diagnose_cache/)
  output/<projekt>/<raster>/  *_vectors_, target_slices_, context_words_, records_, emb_meta_<projekt>_<raster>.*
stages/03_postprocessing/
  input/                      anchors.csv, stopwords.txt (für alle Projekte)
  output/<projekt>/<raster>/  <projekt>_ppmi_<raster>.json (Bundle) und Suchraum
```

Die KWIC-Extraktion verwendet immer das Satzfenster (NLTK Punkt, höchstens 20
Wörter je Seite); ein Modus steht deshalb nicht mehr im Dateinamen.

## Weitere Dokumentation

Im Ordner [`readme/`](readme/):

| Datei | Inhalt |
|---|---|
| `Readme Scientific Methodology.md` | methodische Entscheidungen, Messreihen, Literatur |
| `Readme Frequency Control.md` | Kontrolle der Trefferzahl: Befunde der Diagnose und Folgerungen |
| `Readme Glossary.md` | Begriffe mit englischen Fachtermini |
| `Readme Datenmodell.md` | Datenmodell |
| `Readme Pipeline.md` | Entstehungsgeschichte der Pipeline (überwiegend historisch) |

## Notebooks starten

```bash
uv sync
cd stages/01_preprocessing
uv run marimo edit pipeline_pre_ppmi.py
```

Die Notebooks arbeiten mit relativen Pfaden (`../01_preprocessing/output/…`),
deshalb aus dem jeweiligen Stufen-Ordner starten.

## Installation auf einem Offline-Rechner

Für Analyserechner ohne Internet (z. B. an der DNB). Einmal als root ausführen,
solange der Rechner noch Netz hat:

```bash
curl -LsSf https://raw.githubusercontent.com/pdl-lex/pdl-lt-vsv-pipeline/main/scripts/setup_offline.sh \
  | sudo bash -s -- <gruppe> [/opt]
```

Das Skript klont das Repo nach `<prefix>/pdl-lt-vsv-pipeline`, installiert
Python 3.13 und die Umgebung (`uv sync --locked`), lädt die Sprachmodelle nach
`assets/` (`scripts/fetch_assets.py`) und prüft, ob sie offline laden. Danach
gehört das Repo der Gruppe `<gruppe>`, und `/etc/profile.d/pdl-lt-vsv-pipeline.sh`
schaltet uv dauerhaft offline. Es folgt denselben Konventionen wie
`zeitenwende-sgns/scripts/setup_offline.sh` (gleicher Prefix, gleiches Python
unter `<prefix>/uv/python`), beide Installationen vertragen sich.

Prüfen, ob die Modelle laden (geht auch offline):
`uv run python scripts/fetch_assets.py --check`

## Schema

[`SCHEMA.md`](SCHEMA.md) beschreibt das Bundle-Format – den Vertrag zwischen
Pipeline und VSV. Die Datei ist **nur eine Kopie**: Das Master-Schema liegt in
`pdl-lt-vsv/docs/SCHEMA.md`. Änderungen dort vornehmen und hierher kopieren.

## Lizenz

Quellcode und Dokumentation: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
© 2026 Wolfgang Huang, Bayerische Akademie der Wissenschaften.
Ausnahmen (Daten, Logo, Fremdkomponenten) stehen in [`LICENSE`](LICENSE).
