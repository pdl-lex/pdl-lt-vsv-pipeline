import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import re
    from pathlib import Path

    # character normalization shared with the data import (soft hyphens, U+2011, ligatures, ...)
    from pipeline_pre_dataimport import normalize_chars

    return Path, mo, normalize_chars, pl, re


@app.cell
def _(normalize_chars, re):
    # target word list: form -> lemma (input/target_forms.csv, built by build_target_forms.py)
    # columns form;lemma;source with header, UTF-8 (with or without BOM), separator ";"
    import csv

    target_form_lemmas = {}  # form -> lemma
    with open("input/target_forms.csv", encoding="utf-8-sig", newline="") as _fh:
        for _row in csv.DictReader(_fh, delimiter=";"):
            # same character normalization as the corpus, otherwise e.g. a U+2011 hyphen never matches
            _form = normalize_chars(_row["form"].strip())
            _lemma = normalize_chars(_row["lemma"].strip())
            if not _form:
                continue
            assert not re.search(r"\s", _form), (
                f"Zielwort-Form ist kein einzelnes Token: {_form!r}"
            )
            assert target_form_lemmas.get(_form, _lemma) == _lemma, (
                f"Form {_form!r} hat zwei Lemmata: {target_form_lemmas[_form]!r}, {_lemma!r}"
            )
            target_form_lemmas[_form] = _lemma

    # data type is an immutable set, which is faster to process than a list
    target_forms = frozenset(target_form_lemmas)
    print(
        f"{len(target_forms):,} Formen, {len(set(target_form_lemmas.values())):,} Zielwort-Lemmata"
    )
    return target_form_lemmas, target_forms


@app.cell
def _(Path):
    # fixed settings for this corpus (pre-generated KWIC hits, quarters only, no speakers)
    project = "zeitenwende"
    kwic_variant = "punkt"
    slice_grid = "quarter"
    # part of all file names; pipeline_emb_ppmi.py expects <project>_<kwic_variant>_<slice_grid>
    run_id = f"{project}_{kwic_variant}"
    # language models (Stanza, spaCy), repo root
    assets_dir = Path(__file__).resolve().parents[2] / "assets"
    MISSING_FACET_VALUE = "nicht zugeordnet"
    project_meta = {"name": "Zeitenwende im Wortfeld", "source": "…"}
    bundle_facets = [{"column": "facet_1", "source": "facet_1",
                      "id": "publication", "label": "Publikation"}]
    facet_columns = ["facet_1"]
    return (
        MISSING_FACET_VALUE,
        assets_dir,
        bundle_facets,
        facet_columns,
        kwic_variant,
        project,
        project_meta,
        run_id,
        slice_grid,
    )


@app.cell
def _(Path, pl, run_id):
    # Read pre-generated list (written by the extraction in an earlier step)

    out_dir = Path("output")
    filename= "zeitenwende_wh_export_ns_ba.csv"

    kwic_hits = pl.read_csv(
        out_dir / filename,
        null_values="NA",
        schema_overrides={"facet_1": pl.String},
    )
    print(f"Geladen: {filename}, {kwic_hits.height:,} Treffer")

    # Several IDs of one newspaper become one facet value: {ID: ID to use}
    MERGED_IDS = {
        "1025483707": "997828471",  # Frankfurter Allgemeine, 2012-2020
        "1284230570": "1004872798",  # Stuttgarter Zeitung, 2023-2026
        "987589822": "102605236x",  # Süddeutsche Zeitung, 2010-2012
        "1379125278": "102605236x",  # Süddeutsche Zeitung, from 2025
        "die_zeit": "1003299733",  # Die Zeit
    }
    # one row per edition (id) as delivered, for the documentation of the dropped editions below
    _editions = kwic_hits.group_by("id").agg(
        pl.col("facet_1").first().alias("publication_id"),
        pl.col("slice").first(),
        pl.len().alias("n_hits"),
    )
    kwic_hits = kwic_hits.with_columns(pl.col("facet_1").replace(MERGED_IDS))

    # Editions that are in the corpus more than once (FAZ and Stuttgarter Zeitung digitized under
    # two IDs, Bild and others twice under the same ID): of two editions of one newspaper in the
    # same quarter, the smaller one is dropped if at least half of its different hits occur word
    # for word in the other one. Editions without such a counterpart are always kept.
    # Checked on this export (2026-12-11): nearly all pairs share either > 90 % or < 30 %.
    DUPLICATE_MIN_SHARE = 0.5

    _hits = kwic_hits.select(
        "id",
        "facet_1",
        "slice",
        pl.concat_str(
            "context_before", "target_form", "context_after", separator=" ", ignore_nulls=True
        )
        .hash()
        .alias("hit"),
    ).unique()
    _sizes = _hits.group_by("id", "facet_1").agg(pl.len().alias("n"))
    _shared = _hits.filter(pl.len().over("facet_1", "slice", "hit") > 1)
    _pairs = (
        _shared.join(_shared, on=["facet_1", "slice", "hit"], suffix="_other")
        .filter(pl.col("id") != pl.col("id_other"))
        .group_by("id", "id_other")
        .agg(pl.len().alias("n_shared"))
        .join(_sizes.select("id", "n"), on="id")
        .join(_sizes.select(id_other="id", n_other="n"), on="id_other")
        .filter(
            pl.col("n_shared")
            >= DUPLICATE_MIN_SHARE * pl.min_horizontal("n", "n_other")
        )
    )
    _counterparts = dict(
        _pairs.group_by("id").agg(pl.col("id_other")).iter_rows()
    )
    # largest edition first; an edition is dropped if a counterpart has already been kept
    _kept, _dropped = set(), []
    for _id in _sizes.sort("n", "id", descending=[True, False])["id"]:
        if _kept.isdisjoint(_counterparts.get(_id, [])):
            _kept.add(_id)
        else:
            _dropped.append(_id)
    kwic_hits = kwic_hits.filter(~pl.col("id").is_in(_dropped))

    # documentation: one row per dropped edition, with the kept edition it duplicates (the one with
    # the largest overlap) and the share of common hits (of the different hits of the smaller one).
    # id alone identifies an edition; the dropped hits are all rows of the source CSV with this id
    _dropped_editions = (
        _pairs.filter(
            pl.col("id").is_in(_dropped), pl.col("id_other").is_in(list(_kept))
        )
        .with_columns(
            (pl.col("n_shared") / pl.min_horizontal("n", "n_other"))
            .round(3)
            .alias("share")
        )
        .sort("id", "share", "id_other", descending=[False, True, False])
        .unique("id", keep="first", maintain_order=True)
        .join(_editions, on="id")
        .join(
            _editions.select(
                id_other="id", kept_publication_id="publication_id", kept_n_hits="n_hits"
            ),
            on="id_other",
        )
        .select(
            "id",
            "publication_id",
            "slice",
            "n_hits",
            pl.col("id_other").alias("kept_id"),
            "kept_publication_id",
            "kept_n_hits",
            "share",
        )
        .sort("id")
    )
    assert _dropped_editions.height == len(_dropped)
    _dropped_path = out_dir / f"dropped_editions_{run_id}.csv"
    _dropped_editions.write_csv(_dropped_path)

    print(
        f"{len(_dropped):,} doppelte Ausgaben entfernt, {len(_kept):,} behalten, "
        f"dokumentiert in {_dropped_path}"
    )
    print(
        f"{kwic_hits.height:,} Treffer, {kwic_hits['facet_1'].n_unique()} Publikationen"
    )

    # kwic_hits = kwic_hits.head(20_000)
    kwic_hits
    return kwic_hits, out_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Lemmatisierung und POS-Bestimmung

    Die Text- bzw. Kontextwörter liegen noch in ihrer regulären, das heisst gemäß Grammatik flektierten Form vor. Um sie später vergleichen zu können, müssen sie auf ihre einheitliche Grundform (z.B. "Drohnen" > "Drohne") zurückgeführt werden. Im gleichen Zuge wird auch die Wortart mit bestimmt - diese kann später zur Filterung verwendet werden. Das Lemma der Zielwörter kommt nicht vom Lemmatizer, sondern aus der Zielwortliste (siehe „Definition Zielwörter“).

    Ggw. stehen zwei Lemmatizer zur Verfügung: spaCy und Stanza, wobei Stanza innerhalb der Pipeline von spaCy genutzt wird.
    Zwischenstand: spaCy ist schneller, Stanza besser.
    """)


@app.cell(disabled=True)
def _(assets_dir):
    import spacy

    nlp = spacy.load(assets_dir / "spacy" / "de_core_news_md")
    return (nlp,)


@app.cell(disabled=True, hide_code=True)
def _(nlp, target_forms):
    # deactivated, because Stanza is preferred
    # feeds the sorted target_forms to the spacy nlp pipeline and returns the first token of the returned document as lemma.
    # Only works for single words, not for "Bundeswehr-Einsatz"

    target_lemmas_spacy = [doc[0].lemma_ for doc in nlp.pipe(sorted(target_forms))]

    ## zips original target forms and generated lemmas together
    target_lemma_map_spacy = dict(zip(sorted(target_forms), target_lemmas_spacy))
    target_lemma_map_spacy
    return (target_lemma_map_spacy,)


@app.cell(hide_code=True)
def _(kwic_hits, mo, nlp, out_dir, pl, run_id, target_lemma_map_spacy):
    # deactivated because Stanza is preferred
    # deactivated by default because it requires several minutes to run. instead, a pre-calculated list is loaded below.

    # join contexts before and after into a list
    contexts = (
        kwic_hits["context_before"] + " " + kwic_hits["context_after"]
    ).to_list()

    context_lemmas = []
    context_pos_tags = []

    # feeds all contexts to the spaCy pipeline, wrapped in a status bar
    # unwanted functionality of spaCy is disabled to increase speed
    # per context, returns a list of lemmas and a list of POS tags
    with mo.status.progress_bar(
        total=len(contexts), title="Lemmatisierung Kontext"
    ) as bar:
        for doc2 in nlp.pipe(contexts, disable=["parser", "ner", "senter"]):
            context_lemmas.append([t.lemma_ for t in doc2 if t.pos_ != "PUNCT"])
            context_pos_tags.append([t.pos_ for t in doc2 if t.pos_ != "PUNCT"])
            bar.update()

    # creates a new df with the lemmatized contexts and POS
    kwic_hits_lemmatized_spacy = kwic_hits.with_columns(
        [
            pl.Series("context_lemmas", context_lemmas),
            pl.Series("context_pos_tags", context_pos_tags),
        ]
    )

    # adds the target lemma, mapped from the target form via the dict generated above
    kwic_hits_lemmatized_spacy = kwic_hits_lemmatized_spacy.with_columns(
        pl.col("target_form").replace(target_lemma_map_spacy).alias("target_lemma")
    )

    # store results as parquet file
    kwic_hits_lemmatized_spacy.write_parquet(
        out_dir / f"kwic_hits_lemmatized_spacy_{run_id}.parquet"
    )

    kwic_hits_lemmatized_spacy


@app.cell
def _(assets_dir, target_form_lemmas, target_forms):
    import stanza

    # target lemma per form: from the target word list (target_forms.csv)
    # Before, Stanza lemmatized every form on its own (one-token sentence, no context). Tested on the
    # 2,615 forms of the list (2026-11-17): only 472 of 608 groups got a single lemma. Stanza resolves
    # inflection (Kriegen -> Krieg), but keeps gendered forms as own lemmas (Soldat*in, Soldat:in, broken
    # ones like Soldat/-inne), and does not merge spelling variants or transliterations (Kiew/Kyjiw,
    # Weißrussland -> "Weißrußland"). Kept as switch, default off.
    TARGET_LEMMAS_FROM_STANZA = False

    if TARGET_LEMMAS_FROM_STANZA:
        nlp_st = stanza.Pipeline(
            "de",
            processors="tokenize,pos,lemma",
            tokenize_pretokenized=True,
            dir=str(assets_dir / "stanza_resources"),
            download_method=None,  # offline: use only the models in assets/stanza_resources
            logging_level="WARN",
        )
        _words = sorted(target_forms)
        _doc = nlp_st(
            [[_w] for _w in _words]
        )  # every word = one "sentence" of one token
        target_lemma_map = dict(
            zip(_words, (_s.words[0].lemma for _s in _doc.sentences))
        )
    else:
        target_lemma_map = dict(target_form_lemmas)
    return stanza, target_lemma_map


@app.function
def make_context_mapper(form_lemmas, gender_rule=True):
    """
    Return a function that maps the words of a context text before it goes to Stanza.

    The returned function takes a text and returns (new_text, spans). Every whitespace token
    is split like strip_punctuation() into punctuation at the edges and a core:
    - core is a form in `form_lemmas` (the target word list): replaced by its lemma, and the
      lemma is fixed, i.e. it is used as is instead of Stanza's lemma ("Kyjiws" -> "Kiew",
      "Soldat*innen," -> "Soldat,"). spans lists (start, end, lemma) of these replacements in
      new_text.
    - gender_rule, core not in the list: a gendered form is written as the plain feminine
      form, which Stanza lemmatizes cleanly ("Bürger*innen", "Bürger:innen", "BürgerInnen" ->
      "Bürgerinnen" -> lemma "Bürgerin"; "Abgeordnete:r" -> "Abgeordnete"). Covered are the
      signs * : _ / /- · and the Binnen-I. The feminine lemma is then reduced to the masculine
      base form after Stanza, with the vocabulary of the whole run (feminine_base_map), so all
      ways of writing end up at "Bürger"; the stem alone cannot be used for that ("Kolleg*innen"
      -> "Kolleg", but the base form is "Kollege").

    Why before Stanza: Stanza's tokenizer splits gendered forms ("Soldat*innen" -> "Soldat",
    "*", "innen"; "Soldat:innen" -> "Soldat", ":innen"), so after Stanza they cannot be mapped,
    and the pieces end up as context words of their own.
    """
    import re

    token = re.compile(r"\S+")
    edges = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)  # same split as strip_punctuation()
    gender_sign = re.compile(r"^(\w*[a-zäöüß])(?:/-|[*:_/·])(in|innen)$")
    binnen_i = re.compile(r"^([A-ZÄÖÜ]\w*[a-zäöüß])(In|Innen)$")
    adj_sign = re.compile(r"^(\w*[a-zäöüß]e)[*:_/·]r$")

    def lookup(core):
        # -> (replacement, fixed lemma or None), or None if the core stays as it is
        if core in form_lemmas:
            return form_lemmas[core], form_lemmas[core]
        if gender_rule:
            for rule in (gender_sign, binnen_i):
                m = rule.match(core)
                if m:
                    return m[1] + m[2].lower(), None  # Bürger + innen
            m = adj_sign.match(core)
            if m:
                return m[1], None  # Abgeordnete
        return None

    def map_text(text):
        out, spans, pos, n = [], [], 0, 0  # n = length of the output so far
        for m in token.finditer(text):
            out.append(text[pos : m.start()])
            n += m.start() - pos
            pos = m.end()
            lead, core, trail = edges.match(m.group()).groups()
            found = lookup(core) if core else None
            if found is None:
                out.append(m.group())
                n += len(m.group())
                continue
            new, fixed = found
            out += [lead, new, trail]
            if fixed is not None:
                spans.append((n + len(lead), n + len(lead) + len(new), fixed))
            n += len(lead) + len(new) + len(trail)
        out.append(text[pos:])
        return "".join(out), spans

    return map_text


@app.function
def lemmatize_batch(
    batch, nlp, target_lemma_map, context_mapper=None, chunk=500, on_progress=None
):
    """
    Lemmatize the contexts of a batch of KWIC hits with Stanza; returns the batch with
    the columns target_lemma, context_lemmas, context_pos_tags and context_gender added
    (context_gender: Stanza's grammatical gender Masc/Fem/Neut, null if none; used by
    feminine_base_map).

    Hit and contexts are lemmatized together as one text, so that Stanza sees the whole
    sentence; afterwards each word is assigned to "before" or "after" by its character
    position, the hit itself is left out. Punctuation is skipped.

    context_mapper (see make_context_mapper) maps the context words before Stanza; words
    it replaces with a fixed lemma get that lemma, even if Stanza splits them into several
    tokens. None = contexts go to Stanza unchanged.
    """
    import polars as pl
    import stanza
    from bisect import bisect_right

    # define the various parts
    # the 'b or ""' replaces null values with empty strings
    # texts recombines the three parts
    contexts_before = [(b or "").strip() for b in batch["context_before"].to_list()]
    target_hit_forms = [(t or "").strip() for t in batch["target_form"].to_list()]
    contexts_after = [(a or "").strip() for a in batch["context_after"].to_list()]

    # map the context words (target word list, gendered forms); fixed_spans holds per text the
    # (start, end, lemma) of replaced words, as positions in the combined text
    fixed_spans = [[] for _ in contexts_before]
    if context_mapper is not None:
        for i, (b, t, a) in enumerate(
            zip(contexts_before, target_hit_forms, contexts_after)
        ):
            b, spans_b = context_mapper(b)
            a, spans_a = context_mapper(a)
            offset = (
                len(b) + 1 + len(t) + 1
            )  # start of context_after in the combined text
            contexts_before[i], contexts_after[i] = b, a
            fixed_spans[i] = spans_b + [
                (s + offset, e + offset, lem) for s, e, lem in spans_a
            ]
    texts = [
        f"{b} {t} {a}"
        for b, t, a in zip(contexts_before, target_hit_forms, contexts_after)
    ]

    # initialize empty result lists
    before_lemmas, before_pos_tags, before_genders = [], [], []
    after_lemmas, after_pos_tags, after_genders = [], [], []

    def gender(word):
        # grammatical gender from Stanza's features ("Case=Nom|Gender=Fem|Number=Sing"), or None
        for feat in (word.feats or "").split("|"):
            if feat.startswith("Gender="):
                return feat[7:]
        return None

    # inner loop: feed `chunk` texts to stanza at once. idx denotes line numbers in the batch
    for start in range(0, len(texts), chunk):
        idx = range(start, min(start + chunk, len(texts)))
        docs = nlp([stanza.Document([], text=texts[i]) for i in idx])

        # for every document, calculate the target word position
        for i, doc in zip(idx, docs):
            t_start = len(contexts_before[i]) + 1  # starts at context_before +1
            t_end = t_start + len(
                target_hit_forms[i]
            )  # ends at context_before +1 + len
            bl, bp, bg, al, ap, ag = [], [], [], [], [], []
            spans = fixed_spans[i]
            span_starts = [s for s, _, _ in spans]
            spans_done = set()

            # process tokens in the document
            for sent in doc.sentences:
                for tok in sent.tokens:  # tokens are surface forms (e.g. "zum")
                    # word with a fixed lemma from the context mapping: the first token inside its
                    # span gets the lemma, further tokens of the same span are skipped
                    k = bisect_right(span_starts, tok.start_char) - 1
                    if k >= 0 and tok.start_char < spans[k][1]:
                        if k in spans_done:
                            continue
                        spans_done.add(k)
                        w0 = next((w for w in tok.words if w.upos != "PUNCT"), None)
                        words = [
                            (
                                spans[k][2],
                                w0.upos if w0 else "X",
                                gender(w0) if w0 else None,
                            )
                        ]
                    else:
                        # words are syntactical units (e.g. "zu" + "dem"); punctuation is skipped;
                        # if no lemma is available, use original text
                        words = [
                            (w.lemma or w.text, w.upos, gender(w))
                            for w in tok.words
                            if w.upos != "PUNCT"
                        ]
                    for lemma, upos, gen in words:
                        if (
                            tok.end_char <= t_start
                        ):  # determine whether it belongs to before or after
                            bl.append(lemma)
                            bp.append(upos)
                            bg.append(gen)
                        elif tok.start_char >= t_end:
                            al.append(lemma)
                            ap.append(upos)
                            ag.append(gen)
                        # else: belongs to target word => ignore

            # append to lists
            before_lemmas.append(bl)
            before_pos_tags.append(bp)
            before_genders.append(bg)
            after_lemmas.append(al)
            after_pos_tags.append(ap)
            after_genders.append(ag)

        if on_progress:
            on_progress(len(idx))

    # list type given explicitly: a batch with only empty contexts would otherwise get List(Null)
    # and no longer match the other batches
    list_type = pl.List(pl.Utf8)
    return (
        # adds the lemmatized contexts and POS, split into before and after
        batch.with_columns(
            pl.Series("context_before_lemmas", before_lemmas, dtype=list_type),
            pl.Series("context_before_pos_tags", before_pos_tags, dtype=list_type),
            pl.Series("context_after_lemmas", after_lemmas, dtype=list_type),
            pl.Series("context_after_pos_tags", after_pos_tags, dtype=list_type),
            pl.Series("context_before_genders", before_genders, dtype=list_type),
            pl.Series("context_after_genders", after_genders, dtype=list_type),
        )
        # adds the target lemma, mapped from the target form via the dict generated above
        .with_columns(
            pl.col("target_form").replace(target_lemma_map).alias("target_lemma")
        )
        # we processed context_before and context_after separately, assuming this could be of use later
        # for the moment, we only need the joint columns, so before and after get concatenated here
        .with_columns(
            pl.concat_list("context_before_lemmas", "context_after_lemmas").alias(
                "context_lemmas"
            ),
            pl.concat_list("context_before_pos_tags", "context_after_pos_tags").alias(
                "context_pos_tags"
            ),
            pl.concat_list("context_before_genders", "context_after_genders").alias(
                "context_gender"
            ),
        )
        # also drop the separate columns
        # this way, the data structure is identical between spacy and stanza files
        # (except context_gender, which only Stanza writes)
        .drop(
            "context_before_lemmas",
            "context_before_pos_tags",
            "context_after_lemmas",
            "context_after_pos_tags",
            "context_before_genders",
            "context_after_genders",
        )
    )


@app.function
def run_lemmatize_workers(
    jobs, worker_script, config, work_dir, n_workers=1, on_progress=None
):
    """
    Lemmatize batches in `n_workers` parallel processes (lemmatize_worker.py).

    jobs: list of (function returning the batch as DataFrame, path of the part file to write).
    Every worker gets the next open batch as soon as it is done with its last one. If a worker
    fails, or the run is interrupted, all workers are stopped; parts already written stay.
    config: see lemmatize_worker.py; config and logs (worker_<n>.log) are written to work_dir.
    """
    import json
    import os
    import queue
    import subprocess
    import sys
    import threading

    n_workers = min(n_workers, len(jobs))
    if n_workers == 0:
        return
    for leftover in [*work_dir.glob("input_*.parquet"), *work_dir.glob("*.tmp")]:
        leftover.unlink()  # from an aborted run
    env = dict(os.environ)
    if n_workers > 1:
        # one CPU thread per process, otherwise the processes slow each other down
        config = {**config, "threads": 1}
        env |= {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "POLARS_MAX_THREADS": "1"}
    config_path = work_dir / "worker_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    messages = queue.Queue()  # (worker number, line); line None = process has ended

    def listen(number, process):
        for line in process.stdout:
            messages.put((number, line.strip()))
        messages.put((number, None))

    workers, logs = [], []
    open_jobs = iter(enumerate(jobs))
    n_done = 0
    try:
        for number in range(n_workers):
            log = open(work_dir / f"worker_{number}.log", "w", encoding="utf-8")
            logs.append(log)
            process = subprocess.Popen(
                [sys.executable, str(worker_script), str(config_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                env=env,
            )
            workers.append(process)
            threading.Thread(target=listen, args=(number, process), daemon=True).start()

        while n_done < len(jobs):
            number, line = messages.get()
            if line is None:
                logs[number].flush()
                log_text = (work_dir / f"worker_{number}.log").read_text(encoding="utf-8")
                raise RuntimeError(
                    f"Lemmatisierungs-Prozess {number} ist abgebrochen. Fertige Stapel bleiben "
                    f"erhalten, der nächste Start setzt dort fort.\n{log_text[-3000:]}"
                )
            if line.startswith("progress "):
                if on_progress:
                    on_progress(int(line.split()[1]))
                continue
            if line == "done":
                n_done += 1
            # "ready" or "done": hand over the next open batch
            job = next(open_jobs, None)
            if job is not None:
                job_number, (get_batch, part) = job
                source = work_dir / f"input_{job_number:06d}.parquet"
                get_batch().write_parquet(source)
                workers[number].stdin.write(f"{source}\t{part}\n")
                workers[number].stdin.flush()
    finally:
        for process in workers:
            process.terminate()
        for process in workers:
            process.wait()
        for log in logs:
            log.close()


@app.function
def lemmatize_kwic_hits(
    kwic_hits,
    target_lemma_map,
    out_path,
    worker_script,
    worker_config,
    n_workers=1,
    settings=None,
    batch_size=20_000,
    on_progress=None,
):
    """
    Lemmatize all KWIC hits batch by batch and write the result to one parquet file.

    Every batch of `batch_size` hits is written as its own part file to <out_path stem>_parts/,
    so only one batch of lemma lists is held in memory. If a run is aborted, the next run
    skips the parts already written. The parts belong to exactly one input: a fingerprint
    of kwic_hits, the batch size, the target lemma map and `settings` (a JSON-serializable
    dict describing the context mapping) is stored with them, and if it differs, the parts are
    deleted and recomputed. When all parts are done, they are combined into out_path
    (streaming) and deleted. Returns the number of batches that were computed in this run.

    The batches are computed in `n_workers` parallel processes (see run_lemmatize_workers).
    The number of processes has no influence on the result and may differ between the runs.
    """
    import functools
    import hashlib
    import json
    import shutil
    from pathlib import Path

    import polars as pl

    out_path = Path(out_path)
    parts_dir = out_path.with_name(out_path.stem + "_parts")
    meta_path = parts_dir / "meta.json"
    fingerprint = {
        "rows": kwic_hits.height,
        "batch_size": batch_size,
        "hash": hashlib.sha1(
            kwic_hits.hash_rows(seed=0).to_numpy().tobytes()
        ).hexdigest(),
        "target_lemma_map": hashlib.sha1(
            json.dumps(sorted(target_lemma_map.items()), ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest(),
        "settings": settings or {},
    }
    if parts_dir.exists():
        try:
            same_input = (
                json.loads(meta_path.read_text(encoding="utf-8")) == fingerprint
            )
        except (OSError, ValueError):
            same_input = False
        if not same_input:
            shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(fingerprint), encoding="utf-8")

    parts, jobs = [], []
    for number, start in enumerate(range(0, kwic_hits.height, batch_size)):
        part = parts_dir / f"part_{number:06d}.parquet"
        parts.append(part)
        if part.exists():  # done in an earlier, aborted run
            if on_progress:
                on_progress(min(batch_size, kwic_hits.height - start))
            continue
        jobs.append((functools.partial(kwic_hits.slice, start, batch_size), part))
    run_lemmatize_workers(
        jobs,
        worker_script,
        {**worker_config, "target_lemma_map": target_lemma_map},
        parts_dir,
        n_workers=n_workers,
        on_progress=on_progress,
    )

    # combine the parts in their order, without loading them all at once
    tmp = out_path.with_name(out_path.stem + ".tmp.parquet")
    if parts:
        pl.scan_parquet(parts).sink_parquet(tmp)
    else:  # no hits: empty file with the input columns plus the new ones
        empty = pl.List(pl.Utf8)
        kwic_hits.with_columns(
            pl.lit(None, pl.Utf8).alias("target_lemma"),
            pl.lit(None, empty).alias("context_lemmas"),
            pl.lit(None, empty).alias("context_pos_tags"),
            pl.lit(None, empty).alias("context_gender"),
        ).write_parquet(tmp)
    tmp.replace(out_path)
    shutil.rmtree(parts_dir)
    return len(jobs)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Die Lemmatisierung des Kontexts läuft in Stapeln zu 20.000 Treffern, jeder Stapel wird sofort als Teildatei gespeichert (`output/kwic_hits_lemmatized_stanza_<projekt>_<variante>_parts/`). Wird der Lauf abgebrochen, setzt der nächste Lauf beim ersten fehlenden Stapel fort. Das gilt nur, solange die KWIC-Treffer, die Zielwortliste und die Mapping-Einstellungen dieselben sind, sonst wird neu begonnen. Am Ende werden die Teile zu einer Datei zusammengeführt und gelöscht.

    **Parallele Prozesse.** Stanza lastet pro Prozess nur einen CPU-Kern aus, und eine GPU kaum. Deshalb rechnen mehrere Prozesse (`lemmatize_worker.py`) gleichzeitig an verschiedenen Stapeln. Auf das Ergebnis hat ihre Zahl keinen Einfluss, sie darf auch zwischen zwei Läufen geändert werden. Faustregel: höchstens so viele wie CPU-Kerne; mit GPU muss außerdem Prozesse × Grafikspeicher je Prozess in den Grafikspeicher passen, mit etwas Reserve. Meldungen der Prozesse stehen während des Laufs in `worker_<n>.log` im Ordner der Teildateien.

    **Mapping der Kontextwörter** (vor Stanza, beide Schalter standardmäßig an):
    * *Zielwortliste auf Kontextwörter anwenden*: Kontextwörter, die als Form in der Zielwortliste stehen, bekommen deren Lemma (`Kyjiw` → `Kiew`, `Soldat*innen` → `Soldat`). So ist ein Wort als Kontext dieselbe Dimension, unter welcher Schreibung es auch vorkommt.
    * *Gegenderte Formen außerhalb der Liste vereinheitlichen*: Formen mit Genderzeichen (`* : _ / /- ·`) und Binnen-I werden als einfache feminine Form geschrieben, bevor Stanza sie lemmatisiert (`Bürger*innen`, `BürgerInnen` → `Bürgerinnen`, Lemma `Bürgerin`; `Abgeordnete:r` → `Abgeordnete`). Auf die Grundform `Bürger` führt sie der Schritt „Movierte Feminina“ weiter unten.

    Das Mapping muss vor Stanza stattfinden, weil der Stanza-Tokenizer gegenderte Formen zerlegt (`Soldat*innen` → `Soldat` `*` `innen`, `Soldat:innen` → `Soldat` `:innen`); danach wären nur noch Bruchstücke zu sehen, die als eigene Kontextwörter in die Matrix eingingen. Die KWIC-Treffer selbst (`kwic_hits_*.csv`) bleiben unverändert.
    """)


@app.cell
def _(mo):
    run_lemma = mo.ui.run_button(label="Lemmatisierung starten")
    map_contexts = mo.ui.checkbox(
        value=True, label="Zielwortliste auf Kontextwörter anwenden"
    )
    gender_rule = mo.ui.checkbox(
        value=True,
        label="Gegenderte Formen außerhalb der Liste vereinheitlichen (Bürger*innen → Bürgerinnen)",
    )
    n_workers = mo.ui.number(
        start=1, stop=32, step=1, value=6, label="Parallele Prozesse"
    )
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
    gpu_memory_gb,
    kwic_hits,
    map_contexts,
    mo,
    n_workers,
    out_dir,
    pl,
    run_id,
    run_lemma,
    target_form_lemmas,
    target_lemma_map,
):
    # stanza lemmatization pipeline
    # not 100% identical to the spacy pipeline, contains subtle improvements
    # this cell only runs when the "Lemmatisierung starten" button above is hit
    mo.stop(
        not run_lemma.value,
        mo.md(
            "**Lemmatisierung starten** klicken, um die geladenen KWIC-Treffer zu lemmatisieren."
        ),
    )

    # arguments for stanza.Pipeline; every worker process loads its own pipeline
    _pipeline = {
        "lang": "de",
        "processors": "tokenize,mwt,pos,lemma",  # four parts, mwt stands for multi-word-tokenization, e.g. expanding "am" to "an dem"
        "tokenize_no_ssplit": True,  # every context remains "one sentence" and does not get split
        "dir": str(assets_dir / "stanza_resources"),
        "download_method": None,  # offline: use only the models in assets/stanza_resources
        "logging_level": "WARN",
    }

    # mapping of the context words before Stanza (see make_context_mapper); the settings go into
    # the fingerprint of the part files, so a changed setting starts a new run
    import hashlib as _hashlib
    import time as _time

    _settings = {
        "map_contexts": map_contexts.value,
        "gender_rule": gender_rule.value,
        # the list used for the contexts (differs from target_lemma_map with TARGET_LEMMAS_FROM_STANZA)
        "context_list": _hashlib.sha1(
            repr(sorted(target_form_lemmas.items())).encode("utf-8")
        ).hexdigest(),
    }
    _mapper = None
    if map_contexts.value or gender_rule.value:
        _mapper = {
            "form_lemmas": target_form_lemmas if map_contexts.value else {},
            "gender_rule": gender_rule.value,
        }

    # store results as parquet file, in the same folder and under the same name as read below
    # (the cell below has to be run again afterwards, it does not depend on this one)
    _out = out_dir / f"kwic_hits_lemmatized_stanza_{run_id}.parquet"
    _start = _time.time()
    with mo.status.progress_bar(
        total=kwic_hits.height, title="Lemmatisierung Kontext"
    ) as bar3:
        _n_computed = lemmatize_kwic_hits(
            kwic_hits,
            target_lemma_map,
            _out,
            # imports this notebook from disk, so unsaved changes are not seen by the workers
            worker_script=Path(__file__).resolve().with_name("lemmatize_worker.py"),
            worker_config={
                "pipeline": _pipeline,
                "context_mapper": _mapper,
                "gpu_memory_gb": gpu_memory_gb.value,
                "threads": None,
            },
            n_workers=n_workers.value,
            settings=_settings,
            on_progress=lambda _n: bar3.update(increment=_n),
        )

    print(
        f"{_n_computed} Stapel in diesem Lauf berechnet "
        f"({(_time.time() - _start) / 60:.1f} min, {n_workers.value} Prozesse), gespeichert: {_out}"
    )
    pl.read_parquet(_out, n_rows=100)


@app.cell
def _(out_dir, run_id):
    print(
        f"Will load the following pregenerated list: '{out_dir}/kwic_hits_lemmatized_stanza_{run_id}.parquet'"
    )


@app.cell
def _(out_dir, pl, run_id):
    # loads a pre-calculated list (written by the lemmatization above, or by an earlier run).
    # Replace "stanza" with "spacy" to load the spacy lemmatization.
    # lazy: the following steps stream through the file instead of loading it at once
    kwic_hits_lemmatized = pl.scan_parquet(
        out_dir / f"kwic_hits_lemmatized_stanza_{run_id}.parquet"
    )
    kwic_hits_lemmatized.head(100).collect()
    return (kwic_hits_lemmatized,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Alte Rechtschreibung (ß) in den Lemmata korrigieren
    Stanza gibt viele Lemmata in der Schreibung vor 1996 aus, auch wenn der Text sie neu schreibt: `dass` → `daß`, `Ausschuss` → `Ausschuß`, `bewusst` → `bewußt`, `Prozess` → `Prozeß` (im Bundestagslauf rund 150 Lemmata, 20.000 Tokens). Für die PPMI ist das harmlos, weil es einheitlich geschieht, aber die Nachbarwörter im Bundle stünden in alter Schreibung.

    Eine feste Regel ß → ss geht nicht: `beschließen`, `groß`, `Maßnahme`, `weiß` sind richtig, obwohl der Text `beschlossen` oder `größer` schreibt. Deshalb entscheidet der Wortschatz des Laufs:
    * Ein Lemma mit ß wird durch seine ss-Schreibung ersetzt, wenn diese in den Kontexten (Originaltext, Kleinschreibung egal) mindestens 30-mal so häufig als Wort vorkommt wie die ß-Schreibung (`Ausschuss` 1.539 : `Ausschuß` 0; `beschliessen` 0 : `beschließen` 986).
    * Der hohe Faktor schützt Paare, bei denen beide Schreibungen echte Wörter sind (`Buße`/`Busse`) und Namen (`Heß`, `Krauß`). Eine kleine Ausnahmeliste fängt Restfehler ab.
    * Lemmata, deren ss-Schreibung im Lauf nirgends als Wort vorkommt, bleiben unverändert (z. B. `mißglückt`, Bundestagslauf: wenige Dutzend Tokens).

    Die Zuordnung wird als `output/spelling_map_<projekt>_<variante>.csv` gespeichert. Der Schritt läuft vor „Movierte Feminina“ und braucht keine neue Lemmatisierung. Wörter der Zielwortliste sind nicht betroffen, sie haben ihr Lemma bereits aus der Liste.
    """)


@app.function
def spelling_map(kwic_hits_lemmatized, min_ratio=30, overrides=None):
    """
    Map context lemmas in old German orthography (ß after a short vowel, e.g. "Ausschuß", "daß")
    to the reformed spelling, using the vocabulary of the run; returns a DataFrame
    old, new, n_lemma, n_word_old, n_word_new (lazy in, eager out).

    For every lemma with "ß", the candidate is the lemma with all "ß" replaced by "ss". It is
    taken if the candidate occurs as a word in the original context texts at least `min_ratio`
    times as often as the lemma itself (case-insensitive), so correct ß lemmas whose ss form
    does not occur ("beschließen", "groß", "Maßnahme") and pairs of real words ("Buße"/"Busse")
    stay. overrides: {old: new or None}, applied last (None = keep).
    """
    import polars as pl

    lemmas = (
        kwic_hits_lemmatized.select(pl.col("context_lemmas").alias("lemma"))
        .explode("lemma")
        .filter(pl.col("lemma").str.contains("ß"))
        .group_by("lemma")
        .len()
        .collect()
    )
    # word counts of the original texts (target form included), only words with ß or ss
    text = pl.concat_str(
        [
            pl.col(c).fill_null("")
            for c in ("context_before", "target_form", "context_after")
        ],
        separator=" ",
    )
    words = (
        kwic_hits_lemmatized.select(
            text.str.to_lowercase().str.extract_all(r"\w+").alias("word")
        )
        .explode("word")
        .filter(pl.col("word").str.contains("ß|ss"))
        .group_by("word")
        .len()
        .collect()
    )
    n_word = dict(zip(words["word"], words["len"]))

    result = {}
    for lemma, count in zip(lemmas["lemma"], lemmas["len"]):
        new = lemma.replace("ß", "ss")
        n_old, n_new = n_word.get(lemma.lower(), 0), n_word.get(new.lower(), 0)
        if n_new > 0 and n_new >= min_ratio * n_old:
            result[lemma] = (new, count, n_old, n_new)
    n_lemma = dict(zip(lemmas["lemma"], lemmas["len"]))
    for old, new in (overrides or {}).items():
        if new is None:
            result.pop(old, None)
        elif old in n_lemma:
            result[old] = (
                new,
                n_lemma[old],
                n_word.get(old.lower(), 0),
                n_word.get(new.lower(), 0),
            )
    schema = {
        "old": pl.Utf8,
        "new": pl.Utf8,
        "n_lemma": pl.Int64,
        "n_word_old": pl.Int64,
        "n_word_new": pl.Int64,
    }
    return pl.DataFrame(
        [(o, *v) for o, v in result.items()], schema=schema, orient="row"
    ).sort("n_lemma", "old", descending=[True, False])


@app.cell
def _(mo):
    fix_spelling = mo.ui.checkbox(
        value=True, label="Alte Rechtschreibung (ß) in den Lemmata korrigieren"
    )
    fix_spelling
    return (fix_spelling,)


@app.cell
def _(fix_spelling, kwic_hits_lemmatized, out_dir, pl, run_id):
    # residual errors of the vocabulary rule (checked on the Bundestag run, punkt, 2026-11-20)
    SPELLING_OVERRIDES = {
        "flößen": None,  # would be "flössen"
    }

    if not fix_spelling.value:
        kwic_hits_spelling = kwic_hits_lemmatized
        print("Alte Rechtschreibung: ausgeschaltet")
    else:
        spellings = spelling_map(kwic_hits_lemmatized, overrides=SPELLING_OVERRIDES)
        spellings.write_csv(out_dir / f"spelling_map_{run_id}.csv")
        _map = dict(zip(spellings["old"], spellings["new"]))
        kwic_hits_spelling = kwic_hits_lemmatized.with_columns(
            pl.col("context_lemmas").list.eval(pl.element().replace(_map))
        )
        print(
            f"Alte Rechtschreibung: {spellings.height:,} Lemmata, "
            f"{spellings['n_lemma'].sum():,} Tokens korrigiert"
        )
    return (kwic_hits_spelling,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Movierte Feminina auf die Grundform zurückführen
    Das Geschlecht wird nicht unterschieden: Personenbezeichnungen auf *-in* (movierte Feminina) werden unter den Kontextwörtern auf die maskuline Grundform zurückgeführt (`Bürgerin` → `Bürger`, `Kollegin` → `Kollege`, `Ärztin` → `Arzt`). Zusammen mit dem Mapping vor Stanza (`Bürger*innen`, `BürgerInnen` → `Bürgerinnen` → `Bürgerin`) führen damit alle Schreibungen auf eine Dimension.

    Eine feste Regel reicht dafür nicht (Umlaut: `Ärztin` → `Arzt`; *-e*: `Kollegin` → `Kollege`; Fehltreffer: `Stein`, `Termin`, `Benzin`). Deshalb wird die Grundform im Wortschatz des Laufs gesucht:
    * Kandidat ist ein Substantiv-Lemma auf *-in*, das Stanza überwiegend als feminin bestimmt (das schließt `Stein`, `Termin`, `Benzin` aus).
    * Grundform ist der Stamm oder Stamm + *e*, erst danach dieselben ohne Umlaut, jeweils der häufigste, der im Lauf als nicht-feminines Substantiv vorkommt. Bei Komposita ohne belegte Grundform hilft das Grundwort (`Bundesfamilienministerin` → `Ministerin` → `Bundesfamilienminister`). Sonst bleibt die feminine Form.
    * Eine kleine Ausnahmeliste fängt Restfehler ab (`Polin` → `Pole` statt `Pol`; `Engin` ist ein Vorname).

    Die Zuordnung wird als `output/feminine_base_map_<projekt>_<variante>.csv` gespeichert und kann dort geprüft werden. Wörter der Zielwortliste sind nicht betroffen, sie haben ihr Lemma bereits aus der Liste. Läufe von vor 2026-11-17 haben keine Spalte `context_gender`; für sie entfällt der Schritt.
    """)


@app.function
def feminine_base_map(kwic_hits_lemmatized, overrides=None):
    """
    Map feminine person nouns on -in among the context lemmas to their masculine base form,
    using the vocabulary of the run itself; returns a DataFrame feminine, base, n_feminine, n_base
    (lazy in, eager out).

    A lemma is a candidate if it is a NOUN ending in "in" and Stanza tagged it Gender=Fem in at
    least half of its occurrences. The base is searched in two groups, the first group that has
    one wins, and within the group the most frequent: (1) stem, stem + "e" (Bürger, Kollege),
    (2) the same with the last umlaut removed (Arzt, Franzose). A base must occur as a NOUN that
    is mostly not feminine. A compound without such a base is mapped via its longest mapped head
    (Parteikollegin -> head Kollegin -> Parteikollege), the base then need not occur in the run
    (n_base 0). overrides: {feminine: base or None}, applied last (None = keep).
    """
    import polars as pl

    nouns = (
        kwic_hits_lemmatized.select(
            pl.col("context_lemmas").alias("lemma"),
            pl.col("context_pos_tags").alias("upos"),
            pl.col("context_gender").alias("gender"),
        )
        .explode("lemma", "upos", "gender")
        .filter(pl.col("upos") == "NOUN")
        .group_by("lemma")
        .agg(
            pl.len().alias("n"),
            (pl.col("gender") == "Fem").fill_null(False).mean().alias("fem_share"),
        )
        .collect()
    )
    n = dict(zip(nouns["lemma"], nouns["n"]))
    feminine = dict(zip(nouns["lemma"], nouns["fem_share"] >= 0.5))

    plain = str.maketrans("äöüÄÖÜ", "aouAOU")

    def candidates(stem):
        yield [stem, stem + "e"]
        # last umlaut removed ("Ärzt" -> "Arzt", "Bäuer" -> "Bauer", "Französ" -> "Franzos")
        i = max(stem.rfind(u) for u in "äöüÄÖÜ")
        if i >= 0:
            s = stem[:i] + stem[i].translate(plain) + stem[i + 1 :]
            yield [s, s + "e"]

    result, unmapped = {}, []
    for lemma, count in n.items():
        if not (
            lemma.endswith("in")
            and len(lemma) > 4
            and lemma[0].isupper()
            and feminine[lemma]
        ):
            continue
        for group in candidates(lemma[:-2]):
            found = [c for c in group if c in n and not feminine[c]]
            if found:
                base = max(found, key=lambda c: n[c])
                result[lemma] = (base, count, n[base])
                break
        else:
            unmapped.append(lemma)
    # compounds whose masculine form does not occur in the run: map via the longest mapped head
    # ("Bundesfamilienministerin" -> head "Ministerin" -> "Bundesfamilienminister")
    for lemma in unmapped:
        for i in range(1, len(lemma) - 4):
            head = lemma[i].upper() + lemma[i + 1 :]
            if head in result:
                base = lemma[:i] + result[head][0][0].lower() + result[head][0][1:]
                result[lemma] = (base, n[lemma], n.get(base, 0))
                break
    for fem, base in (overrides or {}).items():
        if base is None:
            result.pop(fem, None)
        elif fem in n:
            result[fem] = (base, n[fem], n.get(base, 0))
    schema = {
        "feminine": pl.Utf8,
        "base": pl.Utf8,
        "n_feminine": pl.Int64,
        "n_base": pl.Int64,
    }
    return pl.DataFrame(
        [(f, b, nf, nb) for f, (b, nf, nb) in result.items()],
        schema=schema,
        orient="row",
    ).sort("n_feminine", "feminine", descending=[True, False])


@app.cell
def _(mo):
    demove_feminines = mo.ui.checkbox(
        value=True, label="Movierte Feminina auf die Grundform zurückführen"
    )
    demove_feminines
    return (demove_feminines,)


@app.cell
def _(demove_feminines, kwic_hits_spelling, out_dir, pl, run_id):
    # input: the lemmatized hits after the spelling correction (kwic_hits_spelling)
    # residual errors of the vocabulary search (checked on the Bundestag run, punkt, 2026-11-17)
    FEMININE_OVERRIDES = {
        "Polin": "Pole",  # would be "Pol"
        "Engin": None,  # first name
    }

    if not demove_feminines.value:
        kwic_hits_contexts = kwic_hits_spelling
        print("Movierte Feminina: ausgeschaltet")
    elif "context_gender" not in kwic_hits_spelling.collect_schema().names():
        kwic_hits_contexts = kwic_hits_spelling
        print(
            "Movierte Feminina: Lauf ohne Spalte context_gender, Lemmatisierung neu starten"
        )
    else:
        feminine_bases = feminine_base_map(kwic_hits_spelling, FEMININE_OVERRIDES)
        feminine_bases.write_csv(out_dir / f"feminine_base_map_{run_id}.csv")
        _map = dict(zip(feminine_bases["feminine"], feminine_bases["base"]))
        kwic_hits_contexts = kwic_hits_spelling.with_columns(
            pl.col("context_lemmas").list.eval(pl.element().replace(_map))
        )
        print(
            f"Movierte Feminina: {feminine_bases.height:,} Lemmata, "
            f"{feminine_bases['n_feminine'].sum():,} Tokens zurückgeführt"
        )
    return (kwic_hits_contexts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Zeitscheiben
    In der weiteren Analyse werden die individuellen Texte (Reden, Artikel) nicht einzeln betrachtet (dazu böten sie viel zu wenig Kontext), sondern in Zeitscheiben zusammengefasst. Dieses Korpus enthält nur Quartale: Die Spalte `slice` ist schon im Export enthalten und wird hier nur in die Schreibweise der späteren Stufen gebracht (`2010-2` → `2010-Q2`).
    """)


@app.function
def slice_kwic_hits(kwic_hits, facet_columns=(), missing_value="nicht zugeordnet"):
    """
    Bring the quarter labels into the form used downstream ("2010-2" -> "2010-Q2") and
    replace missing facet values (null, empty) by missing_value; lazy in, lazy out.
    """
    import polars as pl

    return kwic_hits.with_columns(
        pl.col("slice").str.replace(r"^(\d{4})-([1-4])$", "${1}-Q${2}"),
        *(
            pl.col(c).cast(pl.String).str.strip_chars()
            .replace("", None).fill_null(missing_value)
            for c in facet_columns
        ),
    )


@app.cell
def _(
    MISSING_FACET_VALUE,
    facet_columns,
    kwic_hits_contexts,
    out_dir,
    pl,
    run_id,
    slice_grid,
):
    # quarter labels in the form used downstream, missing facet values replaced
    # lazy: the plan is written to parquet in streaming mode and also used for the counts below
    # (kwic_hits_contexts = lemmatized hits, old ß spellings corrected, feminine context lemmas
    # reduced to the base form)
    kwic_hits_sliced = slice_kwic_hits(kwic_hits_contexts, facet_columns, MISSING_FACET_VALUE)

    _path = out_dir / f"kwic_hits_sliced_{run_id}_{slice_grid}.parquet"
    _tmp = _path.with_name(_path.stem + ".tmp.parquet")
    kwic_hits_sliced.sink_parquet(_tmp)
    _tmp.replace(_path)

    pl.read_parquet(_path, n_rows=100)
    return (kwic_hits_sliced,)


@app.function
def shuffle_contexts(
    kwic_hits, columns=("context_lemmas", "context_pos_tags", "context_gender"), seed=42
):
    """
    Shuffle the word order within each context; lazy in, lazy out.

    Only the words of one row are permuted, never across rows. The parallel list columns
    (lemmas, POS tags, genders) get the same permutation, so they stay aligned. Columns that
    are missing (context_gender with spaCy) are skipped. Reproducible for a given seed.
    """
    import polars as pl

    names = kwic_hits.collect_schema().names()
    cols = [c for c in columns if c in names]
    # permutation per row: indices 0..n-1 sorted by a seeded hash; the indices are offset by
    # row * M before hashing, so rows of the same length get different permutations
    M = 1 << 20  # larger than any context length
    start = pl.col("_row").cast(pl.Int64) * M
    perm = pl.int_ranges(start, start + pl.col(cols[0]).list.len()).list.eval(
        pl.element().sort_by(pl.element().hash(seed=seed)) % M
    )
    return (
        kwic_hits.with_row_index("_row")
        .with_columns(perm.alias("_perm"))
        .with_columns(pl.col(c).list.gather(pl.col("_perm")) for c in cols)
        .drop("_row", "_perm")
    )


@app.cell
def _(kwic_hits_sliced, out_dir, pl, run_id, slice_grid):
    # same file as above, but with the word order shuffled within each context (control
    # condition for order-sensitive methods); counts based on bags of words are unaffected
    _path = (
        out_dir
        / f"kwic_hits_sliced_{run_id}_{slice_grid}_shuffled.parquet"
    )
    _tmp = _path.with_name(_path.stem + ".tmp.parquet")
    shuffle_contexts(kwic_hits_sliced).sink_parquet(_tmp)
    _tmp.replace(_path)

    # plain CSV copy for viewing: list columns joined with single spaces
    _csv = _path.with_suffix(".csv")
    _csv_tmp = _csv.with_name(_csv.stem + ".tmp.csv")
    (
        pl.scan_parquet(_path)
        .drop(
            [
                "target_form",
                "context_before",
                "context_after",
            ]
        )
        .with_columns(pl.col(pl.List(pl.String)).list.join(" "))
        .sink_csv(_csv_tmp)
    )
    _csv_tmp.replace(_csv)

    pl.read_parquet(_path, n_rows=100)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ko-Okkurenzen
    Für die Zählung der Ko-Okkurenzen, welche die Basis für die Vektorisierung (mittels PPMI) sind, wird keine Suche oder Schleife verwendet. Stattdessen werden zunächst alle Kontextwörter, die als Liste in den Zellen gespeichert sind,  "explodiert", also jedes in eine eigene Zeile geschrieben, wobei Zeitscheibe und Zielwort erhalten bleiben. Daraus ergibt sich zunächst eine sehr lange Liste.

    Im zweiten Schritt wird diese Liste, die jegliches Vorkommen von Zielwort und Kontextword in allen Kontexten enthält, wieder aggregiert, und zwar nach Zielwort, Kontextwort und Zeitscheibe. Im Ergebnis erhält man die Kookurrenz pro Paar pro Zeitscheibe.

    Beide Schritte laufen mit der Streaming-Engine von Polars: Die explodierte Liste wird stückweise gezählt und existiert nie vollständig im Speicher. Bei großen Korpora wären das Milliarden Zeilen.
    """)


@app.function
def count_cooc(kwic_hits_sliced, facet_columns=()):
    """
    Cooccurrence counts per slice, facet values, target lemma and context lemma, from the lazy
    sliced hits. Without facet_columns: per slice, target lemma and context lemma.

    The streaming engine counts batch by batch, so the exploded list (one row per context
    word of every hit) never exists as a whole in memory.
    """
    # context_lemmas contains all words from the context
    # only the columns needed for the count are exploded; the POS tags (exploded in parallel
    # before) do not change the number of rows
    # empty contexts may occur (e.g. in case of one-word-headlines treated as one KWIC hit). empty_as_null=False excludes them from the list - they don't contribute to occurences anyway.
    keys = ["slice", *facet_columns, "target_lemma"]
    return (
        kwic_hits_sliced.select(*keys, "context_lemmas")
        .explode("context_lemmas", empty_as_null=False)
        # group by target word, context word and slice (and facet values)
        .group_by([*keys, "context_lemmas"])
        .len()
        .rename({"context_lemmas": "context_lemma", "len": "n_cooc"})
        .collect(engine="streaming")
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Facetten.** Gezählt wird zusätzlich je Facettenwert (z. B. Fraktion oder Publikation; welche Facetten das sind, steht in der Korpus-Konfiguration unter „Einlesen der Daten“). Die Zählung je Zielwort und Zeitscheibe ist die Summe über alle Facettenwerte. Treffer ohne Facettenwert zählen als eigener Wert („nicht zugeordnet“), damit beide Zählungen dieselben Treffer enthalten. Die facettenaufgelösten Zählungen gehen nicht in die SVD ein. Im Embedding werden aus ihnen die Vektoren der Facetten-Zellen (records) berechnet und in den Raum der Aggregate projiziert.
    """)


@app.cell
def _(facet_columns, kwic_hits_sliced, pl):
    # counts per facet value; the counts per target word and slice are their sum (every hit has
    # exactly one value per facet, missing ones were set to MISSING_FACET_VALUE when slicing)
    cooc_counts_facets = count_cooc(kwic_hits_sliced, facet_columns)
    cooc_counts = cooc_counts_facets.group_by(
        ["slice", "target_lemma", "context_lemma"]
    ).agg(pl.col("n_cooc").sum())
    assert cooc_counts["n_cooc"].sum() == cooc_counts_facets["n_cooc"].sum()

    # facet values with their number of hits, for facets_schema in the bundle; most frequent first,
    # because the frontend assigns its colors in this order
    facet_values = {
        _c: (
            kwic_hits_sliced.group_by(_c)
            .len()
            .collect(engine="streaming")
            .sort(["len", _c], descending=[True, False])
            .rename({_c: "id", "len": "n_hits"})
            .to_dicts()
        )
        for _c in facet_columns
    }
    cooc_counts
    return cooc_counts, cooc_counts_facets, facet_values


@app.cell
def _(
    MISSING_FACET_VALUE,
    Path,
    bundle_facets,
    cooc_counts,
    cooc_counts_facets,
    facet_values,
    kwic_variant,
    out_dir,
    project,
    project_meta,
    run_id,
    slice_grid,
):
    import json as _json

    _name = f"{run_id}_{slice_grid}"
    _cooc_path = out_dir / f"cooc_counts_{_name}.csv"
    cooc_counts.write_csv(_cooc_path)
    print(f"Gespeichert: {_cooc_path}")

    # facet-resolved counts and the corpus metadata (project, facets), read by pipeline_emb_ppmi.py;
    # an empty facet list means: corpus without facets, no records in the bundle
    _facets_path = out_dir / f"cooc_counts_facets_{_name}.parquet"
    if bundle_facets:
        cooc_counts_facets.write_parquet(_facets_path)
        print(f"Gespeichert: {_facets_path}")
    else:
        _facets_path.unlink(missing_ok=True)

    # labels and further attributes of the facet values (optional): input/facet_values_<facet id>.csv,
    # separator ";", UTF-8, column "id" = value in the corpus, "label" = display name, any further
    # columns (e.g. "ausrichtung") are passed on to facets_schema; values without entry keep label = id
    import csv as _csv

    def _with_attributes(facet):
        _table = Path(f"input/facet_values_{facet['id']}.csv")
        _attrs = {}
        if _table.is_file():
            with open(_table, encoding="utf-8-sig", newline="") as _fh:
                for _row in _csv.DictReader(_fh, delimiter=";"):
                    _id = (_row.pop("id") or "").strip()
                    if _id:
                        _attrs[_id] = {
                            _c: _v.strip()
                            for _c, _v in _row.items()
                            if _v and _v.strip()
                        }
        _values = [
            {**_attrs.get(_v["id"], {}), **_v} for _v in facet_values[facet["column"]]
        ]
        _found = {_v["id"] for _v in _values}
        _missing = sorted(_found - set(_attrs) - {MISSING_FACET_VALUE})
        _unused = sorted(set(_attrs) - _found)
        if _table.is_file():
            print(f"{_table}: {len(_attrs)} Einträge")
            if _missing:
                print(
                    f"  im Korpus, nicht in der Tabelle (Bezeichnung = ID): {', '.join(_missing)}"
                )
            if _unused:
                print(f"  in der Tabelle, ohne Treffer im Korpus: {', '.join(_unused)}")
        return {**facet, "values": _values}

    # corpus metadata for emb and post: project (file names, meta.name, meta.source of the bundle),
    # run parameters and the facet declaration
    _declaration = {
        "project": project,
        "name": project_meta["name"],
        "source": project_meta["source"],
        "kwic_variant": kwic_variant,
        "slice_grid": slice_grid,
        "missing_value": MISSING_FACET_VALUE,
        "facets": [_with_attributes(_f) for _f in bundle_facets],
    }
    _meta_path = out_dir / f"corpus_meta_{_name}.json"
    with open(_meta_path, "w", encoding="utf-8") as _fh:
        _json.dump(_declaration, _fh, ensure_ascii=False, indent=2)
    print(f"Gespeichert: {_meta_path}")
    for _f in _declaration["facets"]:
        print(
            f"  {_f['label']}: "
            + ", ".join(f"{_v['id']} ({_v['n_hits']:,})" for _v in _f["values"])
        )

    # everything pipeline_emb_ppmi.py reads, for the copy switch at the end
    pre_output_files = [
        str(_cooc_path),
        str(out_dir / f"kwic_hits_sliced_{_name}.parquet"),
        str(_meta_path),
        *([str(_facets_path)] if bundle_facets else []),
    ]
    return (pre_output_files,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Filter
    Grundsätzlich könnte man vor Berechnung der Kookkurenzen die Liste auf unerwünschte Kontextwörter filtern, beispielsweise nach POS, Rednernamen und domänenspezifischen Stoppwörtern.
    Ein Vorteil der Filterung bereits im Pre-Processing wäre eine kleinere Matrix, und mithin weniger Speicherbedarf und Rechenzeit. Ein Nachteil könnte sein, dass die Zählung und SVD auf subtile Weise verschlechtert wird. Daher wurde entschieden, die Kookkurrenz-Zählung und Matrixzerlegung auf ungefilterten Daten durchzuführen. Im Postprocessing besteht dann die Möglichkeit, die anzuzeigenden Ankerwörter und nächsten Nachbarn zu filtern.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Output

    Als Ergebnis des Pre-Processing werden pro Projekt und KWIC-Extraktionsmethode (festes Fenster, NLTK Punkt und SoMaJo) die folgenden Dateien erzeugt. Alle liegen in `output/` und werden von dort auch wieder gelesen.

    * kwic_hits_[projekt]_[kwic_variant].csv: Treffer pro Zielwort, mit Kontext vor, Kontext nach, Zielwort, Datum und Facettenwerten (facet_1, …) des Dokuments. Ohne Facettenspalten bricht das Slicing ab: Extraktion neu starten.
    * kwic_hits_[projekt]_[kwic_variant]_shuffled.csv: Dieselbe Datei, aber die Wörter innerhalb von Kontext vor und Kontext nach jeweils getrennt zufällig vertauscht (fester Seed). Zwischen den Treffern wird nichts vertauscht.
    * dropped_editions_[projekt]_[kwic_variant].csv: Beim Einlesen entfernte doppelte Ausgaben, eine Zeile je Ausgabe (id), mit der behaltenen Ausgabe (kept_id) und dem Anteil gleicher Treffer (share).
    * kwic_hits_lemmatized_stanza_[projekt]_[kwic_variant].parquet: Lemmatisierte Version der KWIC-Treffer. Standardmäßg wird Stanza für die Lemmatisierung verwendet. Code für spaCy ist enthalten, aber deaktiviert.
    * feminine_base_map_[projekt]_[kwic_variant].csv: Zuordnung der movierten Feminina zur Grundform, zur Prüfung.
    * kwic_hits_sliced_[projekt]_[kwic_variant]_[slice_grid].parquet: Die lemmatisierten Treffer mit Zeitscheibe.
    * kwic_hits_sliced_[projekt]_[kwic_variant]_[slice_grid]_shuffled.parquet: Dieselbe Datei, aber die Wortfolge innerhalb jedes Kontexts zufällig vertauscht (Lemmata, POS-Tags und Genus parallel, fester Seed). Zwischen den Treffern wird nichts vertauscht.
    * cooc_counts_[projekt]_[kwic_variant]_[slice_grid].csv: Kookkurenzen für Slice x Zielwort x Kontextwort.
    * cooc_counts_facets_[projekt]_[kwic_variant]_[slice_grid].parquet: dieselben Kookkurrenzen, zusätzlich aufgeteilt nach Facettenwert (Spalten facet_1, …). Nur bei Korpora mit Facetten.
    * corpus_meta_[projekt]_[kwic_variant]_[slice_grid].json: Projekt (ID, Name, Quelle), Laufparameter und Deklaration der Facetten für das Bundle (Spalte, ID, Bezeichnung, Werte mit Trefferzahl, Ersatzwert für fehlende Angaben). Leere Facettenliste = Korpus ohne Facetten.

    Der Kopierschalter unten legt die Dateien, die emb liest, nach `../02_embedding/input/[kwic_variant]/`.
    """)


@app.cell
def _(mo):
    copy_switch = mo.ui.switch(
        value=True,
        label="Nach 02_embedding/input kopieren",
    )
    copy_switch
    return (copy_switch,)


@app.cell
def _(Path, copy_switch, kwic_variant, pre_output_files):
    # copy to the input of the next stage
    # output/ is this stage's workbench, ../02_embedding/input/<kwic_variant>/ is what
    # pipeline_emb_ppmi.py works on. The files of the current run (kwic_variant,
    # slice_grid) are copied.
    import shutil

    if copy_switch.value:
        _next_dir = Path(f"../02_embedding/input/{kwic_variant}")
        _next_dir.mkdir(parents=True, exist_ok=True)
        _targets = [(_src, _next_dir) for _src in pre_output_files]
        for _src, _dir in _targets:
            shutil.copy2(_src, _dir / Path(_src).name)
            print(f"kopiert nach {_dir / Path(_src).name}")
    else:
        print("nicht kopiert (Schalter aus) - liegt nur in output/")


if __name__ == "__main__":
    app.run()
