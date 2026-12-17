import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import time
    from pathlib import Path

    import marimo as mo
    import polars as pl

    return Path, json, mo, pl, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Verklebte Wörter trennen (Zeitenwende)

    In rund 3,6 % der lemmatisierten KWIC-Treffer fehlen Leerzeichen zwischen Wörtern („Kaczyński hattebeieinerParteiveranstaltungMitteJanuar die Losung“). Befund, Test der Verfahren und Kosten: `readme/Readme Pipeline.md`, Stolpersteine („verklebte Wörter ohne Leerzeichen“).

    Dieses Notebook trennt die betroffenen Sätze mit einem Sprachmodell (Claude Haiku 5.5 über die Batch-API) und schreibt eine korrigierte Kopie der lemmatisierten Treffer, die `pipeline_pre_lemma_pos.py` statt des Originals lädt. Es liegt zwischen der Lemmatisierung und den weiteren Schritten in `pipeline_pre_lemma_pos.py`.

    **Ablauf**

    1. **Auswahl:** verklebte Zeilen im lemmatisierten Parquet erkennen, gleiche Sätze nur einmal (Tabellen wie Kurszettel bleiben unverändert).
    2. **Senden:** zuerst ein Pilot-Batch, daraus die Kosten hochrechnen; danach die übrigen Batches, nur solange die Hochrechnung unter dem Budget bleibt.
    3. **Abholen:** auf jedem Rechner möglich, der einen API-Key aus demselben Workspace hat und den Ordner `input/<projekt>/glue/` sieht (Nextcloud). Ergebnisse liegen 29 Tage nach dem Senden bereit. Immer nur auf einem Rechner zugleich senden oder abholen: beide schreiben `manifest.json`.
    4. **Prüfen:** jede Ausgabe darf sich vom Original nur durch eingefügte Leerzeichen unterscheiden. Hat das Modell Zeichen geändert, werden nur seine Leerzeichen übernommen (Abgleich der Zeichenfolgen).
    5. **Zurückschreiben:** korrigierten Satz wieder in Kontext davor / Treffer / Kontext danach zerlegen und auf höchstens 20 Wörter je Seite kürzen (DNB-Vorgabe, wie bei der Extraktion; ein verklebtes Stück zählte dort als ein Wort).
    6. **Lemmatisieren:** nur die geänderten Zeilen mit Stanza (dieselben Einstellungen wie in `pipeline_pre_lemma_pos.py`), dann die Zeilen im Parquet ersetzen.

    Alle Schritte lassen sich unterbrechen und wieder aufnehmen; jeder Schritt speichert sein Ergebnis in `input/<projekt>/glue/`. Das Original-Parquet bleibt unverändert.

    **API-Key:** `ANTHROPIC_API_KEY` als Umgebungsvariable oder in `.env` im Repo-Wurzelverzeichnis (gitignoriert). **Kostenbremse:** das Spend Limit in der Claude Console (gilt hart, Batches können es laut Doku leicht überschreiten) und zusätzlich `BUDGET_USD` unten.
    """)
    return


@app.cell
def _(Path):
    project = "zeitenwende"
    run_id = project
    in_dir = Path("input") / project
    glue_dir = in_dir / "glue"
    results_dir = glue_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    # input: lemmatized hits (pipeline_pre_lemma_pos.py); output: corrected copy, loaded there instead
    source_path = in_dir / f"kwic_hits_lemmatized_stanza_{run_id}.parquet"
    target_path = in_dir / f"kwic_hits_lemmatized_stanza_{run_id}_glue.parquet"
    repo_dir = Path(__file__).resolve().parents[2]
    assets_dir = repo_dir / "assets"
    env_path = repo_dir / ".env"

    # model and request layout (tested 2026-12-17 on 300 sentences, see Readme Pipeline.md)
    MODEL = "claude-haiku-5-5"
    EFFORT = "low"
    MAX_TOKENS = 16_000
    SENTENCES_PER_REQUEST = 25
    REQUESTS_PER_BATCH = 15_000  # ~9 KB per request, far below the 256 MB per batch
    PILOT_REQUESTS = 1_000  # 25,000 sentences, ~2 $
    # stop sending when spent + projected cost would exceed this (the Console limit applies on top)
    BUDGET_USD = 200.0
    # Batch API prices, $ per million tokens (half of the standard price)
    PRICE_IN = 0.05
    PRICE_OUT = 0.25
    # cost per request before anything is measured (test: 0.0209 $ for 300 sentences)
    EST_COST_PER_REQUEST = 0.0018
    INCLUDE_TABLES = False  # tables (>= 4 decimal numbers) stay unchanged
    MAX_WORDS = 20  # context words per side, as max_words in kwic_sentence (DNB)
    return (
        BUDGET_USD,
        EFFORT,
        EST_COST_PER_REQUEST,
        INCLUDE_TABLES,
        MAX_TOKENS,
        MAX_WORDS,
        MODEL,
        PILOT_REQUESTS,
        PRICE_IN,
        PRICE_OUT,
        REQUESTS_PER_BATCH,
        SENTENCES_PER_REQUEST,
        assets_dir,
        env_path,
        glue_dir,
        in_dir,
        results_dir,
        source_path,
        target_path,
    )


@app.function
def sentence_expr():
    """The hit as one text: context before, hit, context after, whitespace collapsed."""
    import polars as pl

    return (
        pl.concat_str(
            "context_before", "target_form", "context_after", separator=" ", ignore_nulls=True
        )
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


@app.function
def select_glued(source_path):
    """
    Lazy frame of the glued hits: row_nr (row in the parquet), id, facet_1, text, is_table.

    Glued: at least twice >= 2 lowercase letters directly before uppercase + lowercase
    ("einerParteiveranstaltung"), or >= 30 letters without a space. Table: >= 4 decimal
    numbers (stock lists, fund lists).
    """
    import polars as pl

    camel = r"\p{Ll}{2,}\p{Lu}\p{Ll}"
    long_run = r"\p{L}{30,}"
    return (
        pl.scan_parquet(source_path)
        .with_row_index("row_nr")
        .select("row_nr", "id", "facet_1", sentence_expr().alias("text"))
        .filter(
            (pl.col("text").str.count_matches(camel) >= 2)
            | pl.col("text").str.contains(long_run)
        )
        .with_columns(
            (pl.col("text").str.count_matches(r"\d+,\d\d") >= 4).alias("is_table")
        )
    )


@app.function
def glue_prompt():
    """System prompt and output schema (as in the test of 2026-12-17)."""
    system = """Du bekommst Sätze aus deutschen Zeitungstexten, die aus PDF-Dateien extrahiert wurden. Dabei sind oft Leerzeichen zwischen Wörtern verloren gegangen, z. B. „Kaczyński hattebeieinerParteiveranstaltungMitteJanuar die Losung“. Deine Aufgabe: die fehlenden Leerzeichen wieder einfügen.

Regeln:
- Du darfst ausschließlich Leerzeichen einfügen. Ändere keine Buchstaben, Ziffern oder Satzzeichen, keine Groß- und Kleinschreibung, keine Rechtschreibung; lösche nichts und stelle nichts um. Vorhandene Leerzeichen bleiben stehen, auch wenn sie falsch wirken.
- Setze Leerzeichen so, wie sie in normal gesetztem deutschem Text stünden: zwischen Wörtern, nach Satzzeichen vor dem nächsten Wort, um Gedankenstriche (–).
- Echte Komposita und Schreibweisen, die zusammengehören, bleiben zusammen (Wirtschaftsstabilisierungsfonds, GmbH, DekaFonds, LehrerInnen, iPhone).
- In Tabellen, Kurszetteln oder Programmlisten nur offensichtlich verklebte Wörter trennen.
- Gib jeden Satz mit seiner id zurück, alle Sätze, in der Reihenfolge der Eingabe."""
    schema = {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "text": {"type": "string"},
                    },
                    "required": ["id", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }
    return system, schema


@app.function
def make_client(env_path):
    """Anthropic client; the key comes from ANTHROPIC_API_KEY or from .env (never printed)."""
    import os

    import anthropic

    if not os.environ.get("ANTHROPIC_API_KEY") and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if key.strip() == "ANTHROPIC_API_KEY" and value.strip():
                    os.environ["ANTHROPIC_API_KEY"] = value.strip().strip('"').strip("'")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            f"Kein API-Key: ANTHROPIC_API_KEY setzen oder in {env_path} eintragen."
        )
    return anthropic.Anthropic(max_retries=5)


@app.function
def load_manifest(path):
    import json

    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.function
def save_manifest(path, manifest):
    """Write atomically (temporary file, then rename), so an interrupted write leaves the old one."""
    import json

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


@app.function
def request_states(manifest, results_dir):
    """
    State of every request: dict request_nr -> "done" | "pending" | "failed", plus the measured
    cost so far and the number of fetched requests. Requests in no batch are not in the dict
    ("unsent"). A request is done as soon as one of its results is usable.
    """
    import polars as pl

    states, fetched = {}, set()
    for batch in manifest["batches"]:
        if batch.get("fetched"):
            fetched.add(batch["batch_id"])
        else:
            for nr in batch["requests"]:
                states.setdefault(nr, "pending")
    cost, n_fetched = 0.0, 0
    files = [results_dir / f"{b}.parquet" for b in sorted(fetched)]
    if files:
        res = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
        cost = float(res["cost_usd"].sum())
        n_fetched = res.height
        done = set(res.filter("ok")["request_nr"].to_list())
        for nr in res["request_nr"].to_list():
            if nr in done:
                states[nr] = "done"
            elif states.get(nr) != "pending":
                states[nr] = "failed"
    return states, cost, n_fetched


@app.function
def boundaries(s):
    """Text without spaces + set of the positions (in it) that follow a space."""
    out, pos = [], set()
    for ch in " ".join(s.split()):
        if ch == " ":
            pos.add(len(out))
        else:
            out.append(ch)
    return "".join(out), pos


@app.function
def fix_sentence(orig, new):
    """
    (fixed text, status). status "valid": the model only inserted spaces; "projected": it changed
    characters, only its spaces in matching stretches are taken over (difflib); "unchanged":
    no output. The result never differs from orig by anything but spaces.
    """
    import difflib

    if new is None:
        return " ".join(orig.split()), "unchanged"
    d0, b0 = boundaries(orig)
    d1, b1 = boundaries(new)
    if d0 == d1 and b0 <= b1:
        return " ".join(new.split()), "valid"
    keep = set(b0)
    matcher = difflib.SequenceMatcher(None, d0, d1, autojunk=False)
    for i, j, size in matcher.get_matching_blocks():
        for k in range(1, size):  # boundaries inside a matching stretch only
            if j + k in b1:
                keep.add(i + k)
    text = "".join((" " if i in keep and i > 0 else "") + c for i, c in enumerate(d0))
    return text, "projected"


@app.function
def split_back(before, target, after, fixed, max_words):
    """
    Split the fixed sentence again into (context_before, context_after), each clipped to
    max_words words next to the hit. Returns (before, after, status); status "ok" or the
    reason why the row stays unchanged (then before/after are None).
    """
    before, target, after = before or "", target or "", after or ""
    n_before = len("".join(before.split()))
    n_target = len("".join(target.split()))
    n_after = len("".join(after.split()))
    pos = [i for i, ch in enumerate(fixed) if ch != " "]  # char index of every non-space
    if len(pos) != n_before + n_target + n_after or n_target == 0:
        return None, None, "length"
    start = pos[n_before]
    end = pos[n_before + n_target - 1] + 1
    if fixed[start:end] != target:
        return None, None, "target split"
    words_before = fixed[:start].split()
    words_after = fixed[end:].split()
    return (
        " ".join(words_before[-max_words:]),
        " ".join(words_after[:max_words]),
        "ok",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Auswahl

    Erkennt die verklebten Zeilen im lemmatisierten Parquet (Kriterium siehe `select_glued`) und schreibt
    * `glue/rows.parquet`: je betroffene Zeile ihre Nummer im Parquet (`row_nr`), Publikation, Tabelle ja/nein und die Nummer ihres Satzes (`sentence_nr`, leer bei Tabellen, die nicht gesendet werden);
    * `glue/sentences.parquet`: jeden zu sendenden Text einmal (Regionalausgaben enthalten oft denselben Satz).

    Dauert ein bis zwei Minuten. Liegt schon ein Manifest vor (es wurde gesendet), wird die Auswahl nicht neu erstellt: Die Nummern der Sätze gehören zu den gesendeten Anfragen.
    """)
    return


@app.cell
def _(mo):
    run_select = mo.ui.run_button(label="Auswahl erstellen")
    run_select
    return (run_select,)


@app.cell
def _(INCLUDE_TABLES, glue_dir, mo, pl, run_select, source_path):
    rows_path = glue_dir / "rows.parquet"
    sentences_path = glue_dir / "sentences.parquet"
    manifest_path = glue_dir / "manifest.json"

    if run_select.value:
        mo.stop(
            manifest_path.exists(),
            mo.md(
                f"**Abgebrochen:** `{manifest_path}` existiert, es wurde schon gesendet. "
                "Um ganz neu zu beginnen, den Ordner `glue/` von Hand löschen."
            ),
        )
        _glued = select_glued(source_path).collect(engine="streaming")
        _send = _glued.filter(pl.lit(INCLUDE_TABLES) | ~pl.col("is_table"))
        _sentences = (
            _send.group_by("text")
            .agg(pl.col("row_nr").min().alias("first_row"), pl.len().alias("n_rows"))
            .sort("first_row")
            .with_row_index("sentence_nr")
            .select(pl.col("sentence_nr").cast(pl.Int64), "text", "n_rows")
        )
        _rows = _glued.join(
            _sentences.select("text", "sentence_nr"), on="text", how="left"
        ).select("row_nr", "facet_1", "is_table", "sentence_nr")
        _rows.sort("row_nr").write_parquet(rows_path)
        _sentences.write_parquet(sentences_path)

    mo.stop(
        not rows_path.exists(),
        mo.md("**Auswahl erstellen** klicken (oder vorhandene Auswahl wird geladen)."),
    )
    rows = pl.read_parquet(rows_path)
    sentences = pl.read_parquet(sentences_path)
    _n_total = pl.scan_parquet(source_path).select(pl.len()).collect().item()
    mo.md(
        f"""
    | | Anzahl |
    |---|---|
    | Zeilen im Parquet | {_n_total:,} |
    | verklebte Zeilen | {rows.height:,} ({rows.height / _n_total:.2%}) |
    | davon Tabellen (bleiben unverändert{" , werden doch gesendet" if INCLUDE_TABLES else ""}) | {rows["is_table"].sum():,} |
    | zu sendende Texte (gleiche Sätze einmal) | {sentences.height:,} |
    """
    )
    return manifest_path, rows, sentences


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Senden und 3. Abholen

    * **Pilot senden:** die ersten Anfragen (`PILOT_REQUESTS`) als eigener Batch. Danach abholen; erst dann sind die Kosten gemessen.
    * **Restliche Batches senden:** alle noch nicht gesendeten Anfragen, in Batches zu `REQUESTS_PER_BATCH`. Nur wenn gemessene Kosten + Hochrechnung für alles Offene unter `BUDGET_USD` liegen.
    * **Fehlgeschlagene neu senden:** Anfragen mit Fehler, abgelaufene oder unbrauchbare Antworten (abgeschnitten, ohne JSON). Gleiche Budget-Prüfung.
    * **Status abfragen und abholen:** fragt alle offenen Batches ab und speichert die Ergebnisse fertiger Batches in `glue/results/<batch-id>.parquet`. Beliebig oft, auch auf einem anderen Rechner.

    Die meisten Batches sind in unter einer Stunde fertig, spätestens nach 24 Stunden. Gesendete Batches stehen auch in der Claude Console (Batches) und lassen sich dort abbrechen; schon verarbeitete Anfragen werden berechnet.
    """)
    return


@app.cell
def _(mo):
    send_pilot = mo.ui.run_button(label="Pilot senden")
    send_rest = mo.ui.run_button(label="Restliche Batches senden")
    send_retry = mo.ui.run_button(label="Fehlgeschlagene neu senden")
    fetch = mo.ui.run_button(label="Status abfragen und abholen")
    mo.hstack([send_pilot, send_rest, send_retry, fetch], justify="start")
    return fetch, send_pilot, send_rest, send_retry


@app.cell
def _(
    BUDGET_USD,
    EFFORT,
    EST_COST_PER_REQUEST,
    MAX_TOKENS,
    MODEL,
    PILOT_REQUESTS,
    REQUESTS_PER_BATCH,
    SENTENCES_PER_REQUEST,
    env_path,
    json,
    manifest_path,
    mo,
    results_dir,
    send_pilot,
    send_rest,
    send_retry,
    sentences,
    time,
):
    mo.stop(
        not (send_pilot.value or send_rest.value or send_retry.value),
        mo.md("Noch nichts gesendet in diesem Durchlauf."),
    )
    import hashlib as _hashlib

    _system, _schema = glue_prompt()
    _prompt_sha1 = _hashlib.sha1(
        json.dumps([_system, _schema, MODEL, EFFORT, MAX_TOKENS]).encode("utf-8")
    ).hexdigest()
    _n_requests = -(-sentences.height // SENTENCES_PER_REQUEST)
    _manifest = load_manifest(manifest_path) or {
        "model": MODEL,
        "effort": EFFORT,
        "prompt_sha1": _prompt_sha1,
        "sentences_per_request": SENTENCES_PER_REQUEST,
        "n_sentences": sentences.height,
        "n_requests": _n_requests,
        "batches": [],
    }
    mo.stop(
        _manifest["prompt_sha1"] != _prompt_sha1
        or _manifest["n_sentences"] != sentences.height
        or _manifest["sentences_per_request"] != SENTENCES_PER_REQUEST,
        mo.md(
            "**Abgebrochen:** Prompt, Modell oder Auswahl unterscheiden sich vom Manifest. "
            "Gesendete und neue Anfragen würden nicht zusammenpassen."
        ),
    )

    _states, _spent, _n_fetched = request_states(_manifest, results_dir)
    _measured = _n_fetched > 0
    _per_request = _spent / _n_fetched if _measured else EST_COST_PER_REQUEST
    _pending = sum(1 for _s in _states.values() if _s == "pending")

    if send_pilot.value:
        mo.stop(
            bool(_manifest["batches"]),
            mo.md("**Pilot schon gesendet.** Abholen, dann die restlichen Batches senden."),
        )
        _to_send, _kind = list(range(min(PILOT_REQUESTS, _n_requests))), "pilot"
    elif send_rest.value:
        mo.stop(
            not _measured,
            mo.md("**Erst den Pilot abholen:** ohne gemessene Kosten wird nichts weiter gesendet."),
        )
        _to_send = [_nr for _nr in range(_n_requests) if _nr not in _states]
        _kind = "main"
    else:
        _to_send = sorted(_nr for _nr, _s in _states.items() if _s == "failed")
        _kind = "retry"
    mo.stop(not _to_send, mo.md("Nichts zu senden."))

    # budget: measured cost + pending and new requests at the measured cost per request (+10 %)
    _projected = _spent + (_pending + len(_to_send)) * _per_request * 1.1
    mo.stop(
        _projected > BUDGET_USD,
        mo.md(
            f"**Nicht gesendet:** Hochrechnung {_projected:,.2f} $ > Budget {BUDGET_USD:,.2f} $ "
            f"(gemessen {_spent:,.2f} $, {_per_request:.5f} $ je Anfrage, "
            f"{_pending:,} offen, {len(_to_send):,} neu)."
        ),
    )

    _client = make_client(env_path)
    _texts = sentences["text"].to_list()


    def _request(nr):
        _items = [
            {"id": _i, "text": _texts[_i]}
            for _i in range(
                nr * SENTENCES_PER_REQUEST,
                min((nr + 1) * SENTENCES_PER_REQUEST, len(_texts)),
            )
        ]
        return {
            "custom_id": f"r{nr:06d}",
            "params": {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": _system,
                "output_config": {
                    "effort": EFFORT,
                    "format": {"type": "json_schema", "schema": _schema},
                },
                "messages": [
                    {"role": "user", "content": json.dumps(_items, ensure_ascii=False)}
                ],
            },
        }


    _sent = []
    for _k in range(0, len(_to_send), REQUESTS_PER_BATCH):
        _part = _to_send[_k : _k + REQUESTS_PER_BATCH]
        _requests = [_request(_nr) for _nr in _part]
        _size = len(json.dumps(_requests, ensure_ascii=False).encode("utf-8"))
        assert _size < 250 * 1024**2, f"Batch zu groß: {_size / 1024**2:.0f} MB"
        _batch = _client.messages.batches.create(requests=_requests)
        # manifest after every batch, so an interruption loses no batch id
        _manifest["batches"].append(
            {
                "batch_id": _batch.id,
                "kind": _kind,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "requests": _part,
                "status": _batch.processing_status,
                "fetched": False,
            }
        )
        save_manifest(manifest_path, _manifest)
        _sent.append((_batch.id, len(_part), _size / 1024**2))

    mo.md(
        f"**Gesendet ({_kind}):** "
        + ", ".join(f"`{_b}` ({_n:,} Anfragen, {_mb:.0f} MB)" for _b, _n, _mb in _sent)
        + f". Hochrechnung bis hier: {_projected:,.2f} $."
    )
    return


@app.cell
def _(
    PRICE_IN,
    PRICE_OUT,
    env_path,
    fetch,
    json,
    manifest_path,
    mo,
    pl,
    results_dir,
):
    mo.stop(not fetch.value, mo.md("**Status abfragen und abholen** klicken."))
    _manifest = load_manifest(manifest_path)
    mo.stop(_manifest is None, mo.md("Noch nichts gesendet."))
    _client = make_client(env_path)

    for _b in _manifest["batches"]:
        if _b.get("fetched"):
            continue
        _info = _client.messages.batches.retrieve(_b["batch_id"])
        _b["status"] = _info.processing_status
        _b["counts"] = _info.request_counts.to_dict()
        if _info.processing_status != "ended":
            continue
        _records = []
        for _r in _client.messages.batches.results(_b["batch_id"]):
            _rec = {
                "request_nr": int(_r.custom_id[1:]),
                "ok": False,
                "error": None,
                "results_json": None,
                "in_tokens": 0,
                "out_tokens": 0,
            }
            if _r.result.type == "succeeded":
                _msg = _r.result.message
                _u = _msg.usage
                _rec["in_tokens"] = (
                    _u.input_tokens
                    + (_u.cache_creation_input_tokens or 0)
                    + (_u.cache_read_input_tokens or 0)
                )
                _rec["out_tokens"] = _u.output_tokens
                _text = next((_c.text for _c in _msg.content if _c.type == "text"), None)
                if _msg.stop_reason != "end_turn" or _text is None:
                    _rec["error"] = f"stop_reason {_msg.stop_reason}"
                else:
                    try:
                        json.loads(_text)["results"]
                        _rec["ok"], _rec["results_json"] = True, _text
                    except (ValueError, KeyError, TypeError) as _e:
                        _rec["error"] = f"json: {_e}"
            elif _r.result.type == "errored":
                _rec["error"] = f"errored: {_r.result.error.error.type}"
            else:
                _rec["error"] = _r.result.type  # canceled, expired
            _records.append(_rec)
        _res = pl.DataFrame(
            _records,
            schema={
                "request_nr": pl.Int64,
                "ok": pl.Boolean,
                "error": pl.String,
                "results_json": pl.String,
                "in_tokens": pl.Int64,
                "out_tokens": pl.Int64,
            },
        ).with_columns(
            (
                (pl.col("in_tokens") * PRICE_IN + pl.col("out_tokens") * PRICE_OUT) / 1e6
            ).alias("cost_usd")
        )
        _out = results_dir / f"{_b['batch_id']}.parquet"
        _tmp = _out.with_name(_out.name + ".tmp")
        _res.write_parquet(_tmp)
        _tmp.replace(_out)
        _b["fetched"] = True
        _b["cost_usd"] = round(float(_res["cost_usd"].sum()), 4)
        save_manifest(manifest_path, _manifest)
    save_manifest(manifest_path, _manifest)

    _states, _spent, _n_fetched = request_states(_manifest, results_dir)
    _n_req = _manifest["n_requests"]
    _count = {
        _k: sum(1 for _s in _states.values() if _s == _k)
        for _k in ("done", "pending", "failed")
    }
    _per_request = _spent / _n_fetched if _n_fetched else None
    _projection = (
        f"{_spent + (_n_req - _count['done']) * _per_request:,.2f} $ für alles"
        if _per_request
        else "noch keine Messung"
    )
    mo.vstack(
        [
            mo.md(
                f"**Anfragen:** {_n_req:,} gesamt, {_count['done']:,} fertig, "
                f"{_count['pending']:,} in Arbeit, {_count['failed']:,} fehlgeschlagen, "
                f"{_n_req - len(_states):,} nicht gesendet. "
                f"**Kosten:** {_spent:,.2f} $ gemessen; Hochrechnung {_projection}."
            ),
            pl.DataFrame(
                [
                    {
                        "batch": _b["batch_id"],
                        "art": _b["kind"],
                        "gesendet": _b["created_at"],
                        "anfragen": len(_b["requests"]),
                        "status": _b["status"],
                        "abgeholt": _b.get("fetched", False),
                        "kosten_usd": _b.get("cost_usd"),
                    }
                    for _b in _manifest["batches"]
                ]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Prüfen und übertragen

    Setzt die Antworten aller abgeholten Batches zusammen. Je Satz: *valid* = nur Leerzeichen eingefügt; *projected* = das Modell hat Zeichen geändert, übernommen werden nur seine Leerzeichen in übereinstimmenden Abschnitten; *unchanged* = keine Antwort (noch nicht fertig oder fehlgeschlagen). Kein Satz wird anders verändert als durch eingefügte Leerzeichen. Ergebnis: `glue/sentences_fixed.parquet`. Läuft auch, wenn noch nicht alles fertig ist; dann bleiben die fehlenden Sätze unverändert.
    """)
    return


@app.cell
def _(mo):
    run_check = mo.ui.run_button(label="Prüfen und übertragen")
    run_check
    return (run_check,)


@app.cell
def _(
    SENTENCES_PER_REQUEST,
    glue_dir,
    json,
    manifest_path,
    mo,
    pl,
    results_dir,
    run_check,
    sentences,
):
    mo.stop(not run_check.value, mo.md("**Prüfen und übertragen** klicken."))
    _manifest = load_manifest(manifest_path)
    mo.stop(_manifest is None, mo.md("Noch nichts gesendet."))
    _files = [
        results_dir / f"{_b['batch_id']}.parquet"
        for _b in _manifest["batches"]
        if _b.get("fetched")
    ]
    mo.stop(not _files, mo.md("Noch nichts abgeholt."))

    # model output per sentence: only ids that belong to the request, the first answer counts
    _outputs = {}
    _foreign = 0
    for _f in _files:
        for _nr, _js in (
            pl.read_parquet(_f).filter("ok").select("request_nr", "results_json").iter_rows()
        ):
            _lo, _hi = _nr * SENTENCES_PER_REQUEST, (_nr + 1) * SENTENCES_PER_REQUEST
            for _item in json.loads(_js)["results"]:
                _i = _item.get("id")
                if not isinstance(_i, int) or not (_lo <= _i < _hi):
                    _foreign += 1
                    continue
                _outputs.setdefault(_i, _item.get("text"))

    _fixed, _status = [], []
    for _i, _orig in zip(sentences["sentence_nr"].to_list(), sentences["text"].to_list()):
        _t, _s = fix_sentence(_orig, _outputs.get(_i))
        _fixed.append(_t)
        _status.append(_s)
    sentences_fixed = sentences.select("sentence_nr", "text").with_columns(
        pl.Series("text_fixed", _fixed), pl.Series("status", _status)
    )
    sentences_fixed.write_parquet(glue_dir / "sentences_fixed.parquet")

    _counts = sentences_fixed.group_by("status").len().sort("status")
    _changed = sentences_fixed.filter(pl.col("text") != pl.col("text_fixed"))
    mo.vstack(
        [
            mo.md(
                f"{sentences_fixed.height:,} Sätze, davon geändert {_changed.height:,}. "
                f"Antworten mit fremder oder fehlender id übersprungen: {_foreign:,}."
            ),
            _counts,
            mo.md("**Stichprobe** (20 geänderte Sätze):"),
            _changed.sample(min(20, _changed.height), seed=1).select("text", "text_fixed"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Zurückschreiben

    Zerlegt jeden korrigierten Satz wieder in Kontext davor, Treffer und Kontext danach (über die Lage des Treffers im Text ohne Leerzeichen) und kürzt auf höchstens `MAX_WORDS` Wörter je Seite. Unverändert bleibt eine Zeile, wenn das Modell den Treffer selbst getrennt hat (*target split*) oder die Längen nicht passen (*length*, sollte nicht vorkommen). Ergebnis: `glue/rows_fixed.parquet` mit den geänderten Zeilen.
    """)
    return


@app.cell
def _(mo):
    run_split = mo.ui.run_button(label="Zurückschreiben")
    run_split
    return (run_split,)


@app.cell
def _(MAX_WORDS, glue_dir, mo, pl, rows, run_split, source_path):
    mo.stop(not run_split.value, mo.md("**Zurückschreiben** klicken."))
    _fixed_path = glue_dir / "sentences_fixed.parquet"
    mo.stop(not _fixed_path.exists(), mo.md("Erst Schritt 4 ausführen."))
    _fixed = pl.read_parquet(_fixed_path).select("sentence_nr", "text_fixed")
    _rows = (
        rows.filter(pl.col("sentence_nr").is_not_null())
        .join(_fixed, on="sentence_nr")
        .select("row_nr", "text_fixed")
    )
    _src = (
        pl.scan_parquet(source_path)
        .with_row_index("row_nr")
        .select("row_nr", "target_form", "context_before", "context_after")
        .join(_rows.lazy(), on="row_nr", how="inner")
        .collect(engine="streaming")
    )
    _out, _status = [], []
    for _nr, _t, _b, _a, _f in _src.select(
        "row_nr", "target_form", "context_before", "context_after", "text_fixed"
    ).iter_rows():
        _nb, _na, _s = split_back(_b, _t, _a, _f, MAX_WORDS)
        if _s == "ok" and (_nb, _na) == ((_b or ""), (_a or "")):
            _s = "unchanged"
        _status.append(_s)
        if _s == "ok":
            _out.append((_nr, _nb, _na))
    rows_fixed = pl.DataFrame(
        _out,
        schema={"row_nr": pl.UInt32, "context_before": pl.String, "context_after": pl.String},
        orient="row",
    )
    rows_fixed.write_parquet(glue_dir / "rows_fixed.parquet")
    _counts = pl.DataFrame({"status": _status}).group_by("status").len().sort("status")
    mo.vstack(
        [
            mo.md(
                f"{_src.height:,} Zeilen geprüft, {rows_fixed.height:,} geändert "
                "(*ok*: geändert; *unchanged*: nichts zu tun; sonst Grund, warum die Zeile bleibt)."
            ),
            _counts,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Lemmatisieren und ersetzen

    Lemmatisiert nur die geänderten Zeilen neu, mit `lemmatize_kwic_hits` aus `pipeline_pre_lemma_pos.py` und denselben Einstellungen wie dort (Zielwortliste auf Kontextwörter anwenden, gegenderte Formen vereinheitlichen; die Schalter unten sollten so stehen wie beim Hauptlauf). Wie dort in Stapeln mit Teildateien, ein abgebrochener Lauf setzt fort. Danach werden die Zeilen im Parquet ersetzt; die Kopie heißt `kwic_hits_lemmatized_stanza_<projekt>_glue.parquet`, `pipeline_pre_lemma_pos.py` lädt sie statt des Originals (Schalter `USE_GLUE_FIX`). Zum Schluss wird gezählt, wie viele Zeilen je Publikation vorher und nachher als verklebt gelten.
    """)
    return


@app.cell
def _(mo):
    run_lemma = mo.ui.run_button(label="Lemmatisieren und ersetzen")
    map_contexts = mo.ui.checkbox(value=True, label="Zielwortliste auf Kontextwörter anwenden")
    gender_rule = mo.ui.checkbox(
        value=True,
        label="Gegenderte Formen außerhalb der Liste vereinheitlichen (Bürger*innen → Bürgerinnen)",
    )
    n_workers = mo.ui.number(start=1, stop=32, step=1, value=6, label="Parallele Prozesse")
    gpu_memory_gb = mo.ui.number(
        start=0.5,
        stop=16,
        step=0.5,
        value=2,
        label="Grafikspeicher je Prozess, höchstens (GB, nur mit NVIDIA-GPU)",
    )
    mo.vstack([map_contexts, gender_rule, n_workers, gpu_memory_gb, run_lemma])
    return gender_rule, gpu_memory_gb, map_contexts, n_workers, run_lemma


@app.cell
def _(
    Path,
    assets_dir,
    gender_rule,
    glue_dir,
    gpu_memory_gb,
    in_dir,
    map_contexts,
    mo,
    n_workers,
    pl,
    run_lemma,
    source_path,
    target_path,
    time,
):
    mo.stop(not run_lemma.value, mo.md("**Lemmatisieren und ersetzen** klicken."))
    _fix_path = glue_dir / "rows_fixed.parquet"
    mo.stop(not _fix_path.exists(), mo.md("Erst Schritt 5 ausführen."))
    from pipeline_pre_lemma_pos import (
        context_mapping,
        lemmatize_kwic_hits,
        read_target_form_lemmas,
        stanza_pipeline_args,
    )

    _start = time.time()
    _target_form_lemmas = read_target_form_lemmas(in_dir / "target_forms.csv")
    _settings, _mapper = context_mapping(
        _target_form_lemmas, map_contexts.value, gender_rule.value
    )
    _lemma_cols = ["target_lemma", "context_lemmas", "context_pos_tags", "context_gender"]
    _fixes = pl.read_parquet(_fix_path)
    # changed rows with the new contexts, without the old lemma columns; row_nr passes through
    _subset = (
        pl.scan_parquet(source_path)
        .with_row_index("row_nr")
        .drop(_lemma_cols, "context_before", "context_after")
        .join(_fixes.lazy(), on="row_nr", how="inner")
        .sort("row_nr")
        .collect(engine="streaming")
    )
    _relem_path = glue_dir / "relemmatized.parquet"
    with mo.status.progress_bar(total=_subset.height, title="Lemmatisierung") as _bar:
        lemmatize_kwic_hits(
            _subset,
            dict(_target_form_lemmas),  # = target_lemma_map (TARGET_LEMMAS_FROM_STANZA off)
            _relem_path,
            worker_script=Path(__file__).resolve().with_name("lemmatize_worker.py"),
            worker_config={
                "pipeline": stanza_pipeline_args(assets_dir),
                "context_mapper": _mapper,
                "gpu_memory_gb": gpu_memory_gb.value,
                "threads": None,
            },
            n_workers=n_workers.value,
            settings=_settings,
            on_progress=lambda _n: _bar.update(increment=_n),
        )

    # replace the rows: original order, original columns and types
    _new_cols = ["context_before", "context_after", "context_lemmas", "context_pos_tags", "context_gender"]
    _src = pl.scan_parquet(source_path)
    _schema = _src.collect_schema()
    _repl = pl.scan_parquet(_relem_path).select(
        "row_nr", *[pl.col(_c).alias(f"{_c}__new") for _c in _new_cols]
    )
    _tmp = target_path.with_name(target_path.stem + ".tmp.parquet")
    (
        _src.with_row_index("row_nr")
        .join(_repl, on="row_nr", how="left", maintain_order="left")
        # replaced rows have all new columns set (contexts as strings, lemma lists as lists)
        .with_columns(
            [
                pl.coalesce(f"{_c}__new", _c).cast(_schema[_c]).alias(_c)
                for _c in _new_cols
            ]
        )
        .select(list(_schema.names()))
        .sink_parquet(_tmp)
    )
    _n_src = _src.select(pl.len()).collect().item()
    _n_new = pl.scan_parquet(_tmp).select(pl.len()).collect().item()
    assert _n_src == _n_new, f"Zeilenzahl weicht ab: {_n_src:,} vs {_n_new:,}"
    _tmp.replace(target_path)

    # glued rows per publication, before and after
    _before = select_glued(source_path).group_by("facet_1").agg(pl.len().alias("vorher"))
    _after = select_glued(target_path).group_by("facet_1").agg(pl.len().alias("nachher"))
    _total = pl.scan_parquet(target_path).group_by("facet_1").agg(pl.len().alias("zeilen"))
    _table = (
        _total.join(_before, on="facet_1", how="left")
        .join(_after, on="facet_1", how="left")
        .fill_null(0)
        .with_columns(
            (pl.col("vorher") / pl.col("zeilen")).round(4).alias("anteil_vorher"),
            (pl.col("nachher") / pl.col("zeilen")).round(4).alias("anteil_nachher"),
        )
        .sort("zeilen", descending=True)
        .collect(engine="streaming")
    )
    mo.vstack(
        [
            mo.md(
                f"**Geschrieben:** `{target_path}` ({_n_new:,} Zeilen, {_subset.height:,} ersetzt, "
                f"{(time.time() - _start) / 60:.1f} min). Verklebte Zeilen je Publikation "
                "(nachher: verbleibende Tabellen, nicht trennbare Fälle, echte lange Komposita):"
            ),
            _table,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
