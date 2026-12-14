from __future__ import annotations
import html, json, os, re, time, unicodedata
import urllib.error, urllib.parse, urllib.request
from collections import defaultdict
from pathlib import Path

DOI_RE = re.compile(r'\b10\.\d{4,9}/[A-Za-z0-9._;()/:+\-]+', re.I)
YEAR_RE = re.compile(r'\b(?:19|20)\d{2}\b')

STUDY_PATTERNS = {
 'machine_learning':[r'\bmachine learning\b',r'\brandom forests?\b',r'\bgradient boosting\b'],
 'density_functional_theory':[r'\bdensity functional theory\b',r'\bfirst[ -]?principles\b'],
 'high_throughput':[r'\bhigh[ -]?throughput\b'],
 'descriptor_engineering':[r'\bdescriptors?\b',r'\bfeature importance\b',r'\bfeature selection\b'],
 'experimental':[r'\bexperimental(?:ly)?\b',r'\bsynthesi[sz](?:ed|ation|ing)?\b'],
}

PROPERTY_PATTERNS = {
 'band_gap': [r'\bband[ -]?gaps?\b', r'\belectronic gap\b', r'\boptical gap\b'],
 'formation_energy': [r'\bformation energ(?:y|ies)\b', r'\bformation enthalp(?:y|ies)\b'],
 'energy_above_hull': [r'\b(?:energy above|distance from) (?:the )?(?:convex )?hull\b', r'\be[_ -]?hull\b', r'\bconvex hull\b'],
 'stability': [r'\bthermodynamic stabilit\w*\b', r'\bphase stabilit\w*\b',r'\bdecomposition energ\w*\b'],
 'dielectric_constant': [r'\bdielectric constant\b',r'\brelative permittivity\b'],
 'transport': [r'\bcarrier mobilit\w*\b',r'\bcharge transport\b'],
 'crystal_structure': [r'\bcrystal structure\b',r'\bspace group\b',r'\bcrystallographic\b'],
 'structural_dimensionality': [r'\b(?:structural|electronic) dimensionalit\w*\b',r'\blow.dimension\w*\b'],
 'device_performance': [r'\bpower conversion efficiency\b',r'\bphotovoltaic performance\b'],
 'bulk_modulus': [r'\bbulk modulus\b'],
 'shear_modulus': [r'\bshear modulus\b'],
}

FAMILY_PATTERNS = {
 'lead_free_perovskite':[r'\blead[ -]?free (?:halide )?perovskites?\b',r'\bpb[ -]?free (?:halide )?perovskites?\b'],
 'lead_free_double_perovskite':[r'\blead[ -]?free (?:halide )?double perovskites?\b',r'\b(?:pb[ -]?free) (?:halide )?double perovskites?\b'],
 'lead_free_vacancy_ordered_double_perovskite':[r'\bvacancy[ -]?ordered (?:double )?perovskites?\b',r'\bcs2bx6\b'],
 'double_perovskite':[r'\bdouble perovskites?\b',r'\ba2bb[′\']?x6\b',r'\ba2mm[′\']?x6\b'],
 'hybrid_organic_inorganic':[r'\bhybrid organic[ -]?inorganic\b',r'\borganic[ -]?inorganic (?:halide )?perovskites?\b'],
 'Tin_based_perovskite':[r'\btin[ -]?based (?:halide )?perovskites?\b',r'\bsn[ -]?based (?:halide )?perovskites?\b'],
 'Ge_based_perovskite':[r'\bgermanium[ -]?based (?:halide )?perovskites?\b',r'\bge[ -]?based (?:halide )?perovskites?\b'],
 'low_dimensional_perovskite':[r'\blow[ -]?dimensional (?:halide )?perovskites?\b',r'\btwo[ -]?dimensional (?:halide )?perovskites?\b',r'\b2d (?:halide )?perovskites?\b'],
 'high_entropy_perovskite':[r'\bhigh[ -]?entropy (?:halide )?perovskites?\b']
}

lf_sub = {"Tin_based_perovskite", "Ge_based_perovskite", "lead_free_vacancy_ordered_double_perovskite"}
REVIEW_RE = re.compile(r'\b(review|perspectives?|overview|progress|recent advances)\b',re.I)
REFS_RE = re.compile(r'^\s*(references|bibliography)\s*$',re.I|re.M)

DASHES = str.maketrans({char: '-' for char in '\u2010\u2011\u2012\u2013\u2014\u2212'})  # Normalize various Unicode dashes signs to standard ASCII hyphen

_WS_RE = re.compile(r'\s+')
_HTML_TAG_RE = re.compile(r'<[^>]+>')


def clean_registry_text(value: str) -> str:
    """Clean Crossref metadata: strip HTML tags, unescape entities, NFKC normalize, collapse whitespace, standardize dashes.
    Prevents noisy markup from polluting downstream statistics and search.
    """
    text = _HTML_TAG_RE.sub('', html.unescape(str(value or '')))
    text = unicodedata.normalize('NFKC', text).translate(DASHES)
    return _WS_RE.sub(' ', text).strip()


def _journal_key(value: str) -> str:
    """Generate normalized lookup key for journal‑name matching."""
    key = clean_registry_text(value).lower()
    key = key.replace('&', ' and ')
    key = re.sub(r'[.\u00b7]', '', key)        # J. Am. Chem. Soc. -> j am chem soc
    key = _WS_RE.sub(' ', key).strip()
    key = re.sub(r'^the ', '', key)
    return key


_JOURNAL_CANONICAL_PAIRS = [
    ('Energy & Environmental Science',
     ['Energy Environ. Sci.', 'Energy Environ Sci', 'Energy and Environmental Science']),
    ('The Journal of Physical Chemistry Letters',
     ['J. Phys. Chem. Lett.', 'Journal of Physical Chemistry Letters',
      'The Journal of Physical Chemistry Letters']),
    ('The Journal of Physical Chemistry C',
     ['J. Phys. Chem. C', 'Journal of Physical Chemistry C']),
    ('The Journal of Physical Chemistry B',
     ['J. Phys. Chem. B', 'Journal of Physical Chemistry B']),
    ('The Journal of Chemical Physics', ['J. Chem. Phys.']),
    ('Journal of the American Chemical Society', ['J. Am. Chem. Soc.']),
    ('Advanced Materials', ['Adv. Mater.']),
    ('Advanced Functional Materials', ['Adv. Funct. Mater.']),
    ('Advanced Energy Materials', ['Adv. Energy Mater.']),
    ('Advanced Science', ['Adv. Sci.']),
    ('Advanced Optical Materials', ['Adv. Opt. Mater.']),
    ('Advanced Theory and Simulations', ['Adv. Theory Simul.']),
    ('Chemistry of Materials', ['Chem. Mater.']),
    ('Chemical Society Reviews', ['Chem. Soc. Rev.']),
    ('Chemical Communications', ['Chem. Commun.']),
    ('Chemistry – A European Journal',
     ['Chem. Eur. J.', 'Chemistry - A European Journal', 'Chemistry A European Journal']),
    ('Angewandte Chemie International Edition', ['Angew. Chem. Int. Ed.']),
    ('Journal of Energy Chemistry', ['J. Energy Chem.']),
    ('Journal of Materials Chemistry A', ['J. Mater. Chem. A']),
    ('Journal of Materials Chemistry C', ['J. Mater. Chem. C']),
    ('Materials Horizons', ['Mater. Horiz.']),
    ('Materials Futures', ['Mater. Futures']),
    ('Materials Today', ['Mater. Today']),
    ('Nanoscale', ['Nanoscale']),
    ('Nanoscale Advances', ['Nanoscale Adv.']),
    ('Nano Letters', ['Nano Lett.']),
    ('ACS Nano', ['ACS Nano']),
    ('ACS Energy Letters', ['ACS Energy Lett.']),
    ('ACS Applied Materials & Interfaces', ['ACS Appl. Mater. Interfaces']),
    ('Nature', ['Nature']),
    ('Nature Photonics', ['Nat. Photonics']),
    ('Nature Communications', ['Nat. Commun.']),
    ('npj Computational Materials', ['npj Comput. Mater.']),
    ('Science', ['Science']),
    ('Joule', ['Joule']),
    ('Solar Energy', ['Sol. Energy']),
    ('Solar RRL', ['Solar RRL']),
    ('Light: Science & Applications', ['Light Sci. Appl.', 'Light: Science and Applications']),
    ('Acta Crystallographica Section B Structural Science',
     ['Acta Crystallogr. B', 'Acta Crystallogr., Sect. B',
      'Acta Crystallographica Section B: Structural Science']),
    ('ChemPhysChem', ['ChemPhysChem']),
    ('Small', ['Small']),
    ('Langmuir', ['Langmuir']),
    ('Physical Review B', ['Phys. Rev. B']),
    ('Energy Storage Materials', ['Energy Storage Mater.']),
    ('Renewable and Sustainable Energy Reviews', ['Renew. Sustain. Energy Rev.']),
    ('Progress in Photovoltaics: Research and Applications',
     ['Prog. Photovolt: Res. Appl.', 'Prog. Photovolt., Res. Appl.']),
    ('Inorganic Chemistry', ['Inorg. Chem.']),
    ('Dalton Transactions', ['Dalton Trans.']),
    ('Crystal Growth & Design', ['Cryst. Growth Des.']),
]

JOURNAL_ALIASES: dict[str, str] = {
    _journal_key(alias): canonical
    for canonical, aliases in _JOURNAL_CANONICAL_PAIRS
    for alias in [canonical, *aliases]
}

def canonical_journal(raw: str) -> tuple[str, str]:
    cleaned = clean_registry_text(raw)
    if not cleaned:
        return '', 'empty'
    canonical = JOURNAL_ALIASES.get(_journal_key(cleaned))
    if canonical is None:
        return cleaned, 'unresolved'
    return canonical, ('native' if cleaned == canonical else 'alias_map')


CROSSREF_JOURNAL_API = 'https://api.crossref.org/journals/{}'


def canonical_journal_by_issn(issn: str, *, timeout: float | None = None,
                              retries: int | None = None,
                              contact: str | None = None,
                              opener=None) -> tuple[str, str]:

    timeout = CROSSREF_TIMEOUT if timeout is None else timeout
    retries = CROSSREF_RETRIES if retries is None else retries
    contact = CROSSREF_CONTACT if contact is None else contact
    issn = clean_registry_text(issn).replace(' ', '')
    if not issn:
        return '', 'no_issn'
    url = CROSSREF_JOURNAL_API.format(urllib.parse.quote(issn, safe=''))
    if contact:
        url += '?mailto=' + urllib.parse.quote(contact)
    request = urllib.request.Request(url, headers={
        'Accept': 'application/json',
        'User-Agent': f'Pbfree-metadata/1.0 (journal canonicalization; mailto:{contact or "unset"})',
    })
    send = opener or urllib.request.urlopen
    for attempt in range(retries + 1):
        try:
            with send(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode('utf-8'))
            title = clean_registry_text((payload.get('message') or {}).get('title') or '')
            if title:
                return title, 'issn'
            return '', 'issn_unavailable'
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
            if attempt < retries:
                time.sleep(min(1.0, 0.25 * (attempt + 1)))
    return '', 'issn_unavailable'


def audit_journals(rows: list[dict]) -> dict[str, list[str]]:
    unresolved: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row.get('journal_source') == 'unresolved':
            unresolved[row.get('journal') or ''].append(row.get('paper_id') or '')
    return dict(unresolved)

def _first_author(value: str) -> str:
    name = re.split(r',|;|\s+and\s+|\s+&\s+', value.strip(), maxsplit=1, flags=re.I)[0]
    name = re.sub(r'[\d*†‡§¶✉]+.*$', '', name).strip()
    name = re.sub(r'\s+[a-z]{1,2}$', '', name).strip()
    if re.search(r'\b(?:university|institute|department|school|college|laboratory|journal|editor|publisher|anonymous|unknown|elsevier|wiley|research|review|abstract|science|chemistry)\b', name, re.I):
        return ''
    words = name.split()
    if 2 <= len(words) <= 5 and all(
        (word[0].isupper() or word in {'de', 'da', 'di', 'van', 'von'})
        and all(ch.isalpha() or ch in ".-'’" for ch in word)
        for word in words
    ):
        return name
    return ''

def _author_below(lines: list[str], anchor: int | None) -> str:
    if anchor is None:
        return ''
    for line in lines[anchor+1:anchor+6]:
        return _first_author(line)
    return ''

def normalize_doi(value: str) -> str:
    m=DOI_RE.search(value or '')
    if not m:return ''
    return m.group(0).rstrip('.,;:)\u2019\u201d')

def extract_bibliographic(pages: list[str], filename: str, pdf_info: dict | None=None) -> dict:
    front='\n'.join(pages[:2])[:14000]
    lines=[re.sub(r'\s+',' ',s).strip() for s in (pages[0] if pages else '').splitlines()]
    lines=[s for s in lines if s]
    info=pdf_info or {}
    title_meta=(info.get('title') or '').strip()
    candidates=[]
    for i,line in enumerate(lines[:15]):
        if (len(line)<22 or len(line)>185 or DOI_RE.search(line) or re.match(r'^(contents|article|research article|abstract|volume|www\.|https?://|journal|copyright|©|downloaded|published|received|accepted|open access|cite this|page \d+|issn|pages|issue|number)\b',line,re.I)):
            continue
        if re.search(r'\b(university|institute|school of|department|journal homepage|science direct|contents lists)\b',line,re.I):continue
        score=len(re.findall(r'[A-Za-z]{3,}',line)) + (5 if i<12 else 0)
        if re.search(r'\b(perovskite|halide|band gap|materials|machine learning|lead.free)\b',line,re.I):score+=18
        candidates.append((score,i,line))

    title=title_meta if len(title_meta)>25 and not re.search(r'^(untitled|microsoft word|adobe|elsevier|article|document)',title_meta,re.I) else (max(candidates)[2] if candidates else '')

    doi_candidates=[]
    for line in front.splitlines():
        for match in DOI_RE.finditer(line):
            doi=normalize_doi(match.group(0))
            points=2 if re.search(r'\bdoi\b|doi\.org',line,re.I) else 0
            doi_candidates.append((points,doi))
    doi=sorted(doi_candidates,key=lambda x:-x[0])[0][1] if doi_candidates else ''
    doi_explicit = any(points == 2 and cand == doi for points, cand in doi_candidates)

    filename_year=re.search(r'_(19\d\d|20\d\d)(?:_|\.|$)', filename)
    years=YEAR_RE.findall(front[:5000])
    year=filename_year.group(1) if filename_year else (years[0] if years else '')

    title_anchor = None
    if title:
        try:
            title_anchor = next(i for i,line in enumerate(lines) if line == title)
        except StopIteration:
            pass

    author = _author_below(lines, title_anchor)
    if not author and len(pages) > 1:
        next_lines = [re.sub(r'\s+', ' ', line).strip() for line in pages[1].splitlines() if line.strip()]
        author = _author_below(next_lines, title_anchor)
    if not author:
        author = _first_author(info.get('author') or '')

    return {'title':title, 'first_author':author,'year':year,'doi':doi,
            'doi_explicit':doi_explicit,
            'extraction_method':'pdf_first_pages_heuristic', 'doi_ambiguous':len(set(x[1] for x in doi_candidates))>1}

CROSSREF_API = 'https://api.crossref.org/works/{}'
CROSSREF_TIMEOUT = 8.0
CROSSREF_RETRIES = 1
CROSSREF_MIN_TITLE_OVERLAP = 0.5
CROSSREF_MAX_YEAR_DRIFT = 1
CROSSREF_PAUSE = 0.2
CROSSREF_CONTACT = ''

_TITLE_WORD_RE = re.compile(r'[a-z]{4,}')
_TAG_RE = re.compile(r'<[^>]+>')
CACHE_MISS = object()

def _title_words(text: str) -> set[str]:
    text = unicodedata.normalize('NFKC', str(text or '')).lower()
    return set(_TITLE_WORD_RE.findall(text))

def _registry_author(authors: list[dict]) -> str:
    if not authors:
        return ''
    first = authors[0] or {}
    name = ' '.join(part.strip() for part in (first.get('given'), first.get('family')) if part and part.strip())
    return name or (first.get('name') or '').strip()

def _registry_year(message: dict) -> str:
    for key in ('issued', 'published-print', 'published-online', 'created'):
        parts = ((message.get(key) or {}).get('date-parts') or [])
        if parts and parts[0] and parts[0][0]:
            return str(parts[0][0])
    return ''

def _registry_record(message: dict) -> dict:
    titles = [clean_registry_text(t) for t in (message.get('title') or [])]
    titles = [t for t in titles if t]
    journals = [clean_registry_text(j) for j in (message.get('container-title') or [])]
    journals = [j for j in journals if j]
    raw_journal = ' '.join(journals)
    journal, journal_source = canonical_journal(raw_journal)
    issns = [clean_registry_text(i) for i in (message.get('ISSN') or [])]
    issns = [i for i in issns if i]
    return {
        'doi': (message.get('DOI') or '').strip(),
        'title': ' '.join(titles),
        'first_author': _registry_author(message.get('author') or []),
        'year': _registry_year(message),
        'journal': journal,
        'journal_raw': raw_journal,
        'journal_source': journal_source,
        'issn': issns,
        'type': (message.get('type') or '').strip(),
        'cited_by': message.get('is-referenced-by-count') or 0,
    }

def _crossref_request(doi: str, *, timeout: float, retries: int, contact: str,
                      opener=None) -> tuple[dict | None, str]:
    url = CROSSREF_API.format(urllib.parse.quote(doi, safe='/'))
    if contact:
        url += '?mailto=' + urllib.parse.quote(contact)
    headers = {
        'Accept': 'application/json',
        'User-Agent': f'Pbfree-metadata/1.0 (Crossref backfill; mailto:{contact or "unset"})',
    }
    request = urllib.request.Request(url, headers=headers)
    send = opener or urllib.request.urlopen
    status = 'unreachable'
    for attempt in range(retries + 1):
        try:
            with send(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode('utf-8'))
            message = payload.get('message') or {}
            if not message.get('DOI'):
                return None, 'not_found'
            return _registry_record(message), 'ok'
        except urllib.error.HTTPError as exc:
            status = 'not_found' if exc.code in (404, 410) else 'unreachable'
            if exc.code in (404, 410):
                return None, status
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            status = 'unreachable'
        if attempt < retries:
            time.sleep(min(1.0, 0.25 * (attempt + 1)))
    return None, status

def fetch_crossref(doi: str, *, timeout: float = CROSSREF_TIMEOUT,
                   retries: int = CROSSREF_RETRIES, contact: str = CROSSREF_CONTACT) -> dict | None:
    record, _status = _crossref_request(normalize_doi(doi), timeout=timeout,
                                        retries=retries, contact=contact)
    return record

def crossref_accepts(bib: dict, record: dict) -> tuple[bool, str]:
    local_year = str(bib.get('year') or '')[:4]
    registry_year = str(record.get('year') or '')[:4]
    if local_year.isdigit() and registry_year.isdigit():
        if abs(int(local_year) - int(registry_year)) > CROSSREF_MAX_YEAR_DRIFT:
            return False, 'year_mismatch'
    registry_words = _title_words(record.get('title'))
    if not registry_words:
        return False, 'empty_registry_title'
    local_words = _title_words(bib.get('title'))
    if not local_words:
        return (True, 'no_local_title') if bib.get('doi_explicit') else (False, 'unverified_local_title')
    overlap = len(registry_words & local_words) / len(registry_words)
    if overlap >= CROSSREF_MIN_TITLE_OVERLAP:
        return True, f'title_overlap_{overlap:.2f}'
    if len(local_words) <= 3 and bib.get('doi_explicit') and not bib.get('doi_ambiguous'):
        return True, f'weak_local_title_{overlap:.2f}'
    return False, f'title_mismatch_{overlap:.2f}'

def enrich_bibliographic(bib: dict, *, cache=None, timeout: float = CROSSREF_TIMEOUT,
                         retries: int = CROSSREF_RETRIES, contact: str = CROSSREF_CONTACT,
                         pause: float = 0.0, fetch=None) -> dict:
    out = dict(bib)
    doi = normalize_doi(out.get('doi') or '')
    if not doi:
        out['crossref_status'] = 'no_doi'
        return out

    cached = cache.get(doi) if cache is not None else CACHE_MISS
    if cached is not CACHE_MISS:
        if cached is None:
            out['crossref_status'] = 'not_found'
            return out
        record, status = cached, 'cache'
    else:
        request = fetch or (lambda target: _crossref_request(
            target, timeout=timeout, retries=retries, contact=contact))
        record, status = request(doi)
        if pause > 0:
            time.sleep(pause)
        if cache is not None and status in ('ok', 'not_found'):
            cache.put(doi, record)

    if not record:
        out['crossref_status'] = 'not_found' if status == 'not_found' else 'unreachable'
        return out

    accepted, reason = crossref_accepts(out, record)
    out['crossref_match'] = reason
    if not accepted:
        out['crossref_status'] = 'rejected'
        return out

    out['heuristic_title'] = out.get('title') or ''
    out['title'] = record.get('title') or out.get('title') or ''
    out['first_author'] = record.get('first_author') or out.get('first_author') or ''
    out['year'] = record.get('year') or out.get('year') or ''
    out['journal'] = record.get('journal') or out.get('journal') or ''
    out['journal_raw'] = record.get('journal_raw') or ''
    out['journal_source'] = record.get('journal_source') or ''
    out['issn'] = record.get('issn') or []
    out['crossref_type'] = record.get('type') or ''
    out['crossref_cited_by'] = record.get('cited_by') or 0
    out['crossref_status'] = 'verified'
    out['doi_ambiguous'] = False
    out['extraction_method'] = 'crossref+pdf_first_pages'
    return out

class CrossrefCache:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.records: dict[str, dict | None] = {}
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    self.records = loaded
            except (OSError, ValueError):
                self.records = {}

    def get(self, doi: str):
        return self.records.get(doi, CACHE_MISS)

    def put(self, doi: str, record: dict | None) -> None:
        self.records[doi] = record

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + '.tmp')
        temporary.write_text(json.dumps(self.records, ensure_ascii=False, indent=1), encoding='utf-8')
        os.replace(temporary, self.path)

    def __len__(self) -> int:
        return len(self.records)

def classify(paper_id: str, title: str, chunks: list[dict], *, max_evidence_per_label=3) -> dict:
    scored=defaultdict(lambda:defaultdict(list))
    selected=[c for c in chunks if c.get('paper_id')==paper_id]

    for tag,patterns in [('property_tags',PROPERTY_PATTERNS),('material_family',FAMILY_PATTERNS),('study_tags',STUDY_PATTERNS)]:
        for label,regexes in patterns.items():
            for c in selected:
                page=int(c.get('page') or 1)
                if page>20:continue
                txt=str(c.get('text') or '')[:1700]
                if REFS_RE.search(txt[:150]):continue
                for pat in regexes:
                    m=re.search(pat,txt.translate(DASHES),re.I)
                    if not m:continue
                    priority=4 if page==1 else (3 if page==2 else 1)
                    if m.start()>900:priority=max(1,priority-1)
                    scored[tag][label].append({'chunk_id':c['chunk_id'],'page':page,
                        'matched_text':m.group(0), 'excerpt':re.sub(r'\s+',' ',txt[max(0,m.start()-95):m.end()+115])[:240],
                        'score':priority})
            for pat in regexes:
                m=re.search(pat,title.translate(DASHES),re.I)
                if m:
                    scored[tag][label].append({'chunk_id':None,'page':1,'matched_text':m.group(0),
                        'excerpt':title[:240],'score':6,'source':'title'})

    tags={'property_tags':[], 'material_family':[], 'study_tags':[]}; evidence={};confidence={}
    for category,options in scored.items():
        chosen=[]
        for label,hits in options.items():
            hits.sort(key=lambda h:-h['score'])
            strength=max(h['score'] for h in hits)
            if strength<3 and len(set(h['chunk_id'] for h in hits))<2:continue
            chosen.append(label)
            evidence[f'{category}:{label}']=hits[:max_evidence_per_label]
            confidence[f'{category}:{label}']=('high' if strength>=6 else 'medium' if strength>=4 else 'low')
        tags[category]=sorted(chosen)
        if category == "material_family":
            if set(chosen) & lf_sub and "lead_free_perovskite" not in chosen:
                chosen.append("lead_free_perovskite")
                tags[category] = sorted(chosen)

    if len(tags.get('material_family',[]))>1 and 'perovskite_general' in tags['material_family']:
        tags['material_family'].remove('perovskite_general')

    role='review' if REVIEW_RE.search(title or '') else 'primary_candidate'

    contrast = bool(re.search(r'(?:lead[ -]?immobilization|immobilization of lead)', title, re.I))
    if contrast:
        tags["material_family"] = []
        role = 'contrast_candidate'

    return {
        **tags,
        'corpus_role':role,
        'review_required':True,
        'evidence':evidence,
        'confidence':confidence
    }
