# Dog Breed Classifier — prepoznavanje rase psa sa fotografije

[![CI](https://github.com/banep33/dog-breed-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/banep33/dog-breed-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)

End-to-end ML sistem za klasifikaciju slika: korisnik pošalje fotografiju, a servis vraća
**tri najverovatnije rase** od ukupno 120, sa kalibrisanim verovatnoćama. Model radi na
običnom procesoru, bez grafičke kartice, uz p95 latenciju ispod 50 ms.

Projekat pokriva ceo MLOps životni ciklus, ne samo model:

- **podaci** — EDA, deduplikacija preko embeddinga, grupni stratifikovani split, detekcija
  pogrešnih labela (cleanlab)
- **modelovanje** — poređenje backbone-a po Pareto frontu, linear probe i fine-tuning,
  pretraga hiperparametara (Optuna), kalibracija (temperature scaling)
- **produkcija** — ONNX izvoz sa verifikacijom, FastAPI servis bez PyTorch-a, Docker
- **operacije** — Prometheus + Grafana, 10 alarma, detekcija drifta (PSI + KS), petlja
  za ponovno labeliranje, CI na GitHub Actions

## Sadržaj

- [Rezultati](#rezultati)
- [Zašto tri odgovora, izmereno](#zašto-tri-odgovora-izmereno)
- [Arhitektura](#arhitektura)
- [Tehnologije](#tehnologije)
- [Pokretanje](#pokretanje-iz-praznog-kloniranja)
- [API](#api)
- [Kako je obezbeđeno da brojevi nisu naduvani](#kako-je-obezbeđeno-da-brojevi-nisu-naduvani)
- [Monitoring i drift](#monitoring-i-drift)
- [Poznata ograničenja](#poznata-ograničenja)

## Rezultati

Mereno na test skupu od **2.058 slika** koje model nije video ni u treningu ni pri izboru
hiperparametara. Brojke su reprodukovane kroz živi Docker kontejner (`scripts/replay.py`),
ne samo u notebook-u.

| Metrika | Vrednost | Napomena |
|---|---|---|
| **top-3 tačnost** | **98,15%** | glavna poslovna metrika, jer se prikazuju tri odgovora |
| top-1 tačnost | 90,33% | tehnička metrika |
| interval poverenja (95%) | ±0,57pp za top-3 | n = 2.058 |
| ECE posle kalibracije | 0,013 | temperature scaling, temperatura fitovana na val skupu |
| veličina modela | **16,6 MB** | ONNX FP32, EfficientNet-B0 |
| latencija p95 | **48,8 ms** | obrada u servisu, Docker, Ryzen 7 5700U, bez GPU-a |
| latencija p95 klijent do klijenta | 68,7 ms | isti test, ceo HTTP put |
| Docker image | 605 MB | bez PyTorch-a, samo ONNX Runtime |

Izabrani model je **EfficientNet-B0** sa linear probe glavom nad zamrznutim embeddinzima.
Poređenje tri kandidata je u `reports/pareto.json`.

| Model | Parametara | p95 CPU | top-1 | top-3 | ECE | Status |
|---|---|---|---|---|---|---|
| **efficientnet_b0** | 4,2M | **10,7 ms** | **90,33%** | **98,15%** | **0,013** | Pareto optimum |
| mobilenetv4_conv_medium | 8,6M | 13,1 ms | 90,23% | 97,96% | 0,023 | dominiran |
| convnext_tiny (DINOv3) | 27,9M | 68,8 ms | 84,74% | 96,50% | 0,022 | dominiran |

EfficientNet-B0 je istovremeno najmanji, najbrži, najtačniji i najbolje kalibrisan, pa
izbor nije kompromis.

## Zašto tri odgovora, izmereno

Model greši na 199 od 2.058 test slika. Od tih grešaka **82 (41,2%) su obostrane zamene**
između parova rasa, dakle model greši u oba smera. Nekoliko primera.

```
irish_wolfhound  <-> scottish_deerhound   7
eskimo_dog       <-> siberian_husky       7
cardigan         <-> pembroke             6
miniature_poodle <-> toy_poodle           6
```

Simetrija obrasca znači da se klase stvarno preklapaju, a ne da je labela slučajno
pogrešna. `toy_poodle` i `miniature_poodle` razlikuju se **samo po visini psa**, što se iz
isečene fotografije fizički ne može izmeriti. Dva fajla iz te dve klase imaju identičan
md5 heš, dakle ista slika je upisana pod dve rase.

Od 199 promašaja na prvom mestu, top-3 ipak pogađa 161, odnosno 80,9%. Potpuno promašenih
ostaje 38 slika, odnosno 1,85%. To kvantitativno opravdava prikaz tri odgovora.

## Arhitektura

```mermaid
flowchart LR
    subgraph P[Podaci]
        A[Stanford Dogs<br/>20.580 slika, 120 rasa] --> B[embeddinzi]
        B --> D[deduplikacija<br/>Union-Find, prag 0,93]
        D --> S[grupni split<br/>16.463 / 2.059 / 2.058]
        B --> CL[cleanlab<br/>876 sumnjivih labela]
    end
    subgraph T[Trening i evaluacija]
        S --> LP[linear probe<br/>EfficientNet-B0]
        H[Optuna TPE<br/>30 trial-ova] --> LP
        LP --> E[evaluacija<br/>top-1/3/5, ECE, per-class]
        E --> K[temperature scaling<br/>na val skupu]
        K --> TH[prag sigurnosti<br/>top3_mass >= 0,915]
    end
    subgraph PR[Produkcija]
        TH --> X[ONNX FP32<br/>16,6 MB]
        X --> API[FastAPI<br/>POST /predict]
        G[kapija nije pas<br/>ImageNet 151-275] --> API
        API --> DB[(SQLite dnevnik)]
        API --> M[Prometheus + Grafana<br/>12 panela, 10 alarma]
        API --> DR[drift<br/>PSI + KS]
    end
    DB --> RL[kandidati za doznačavanje]
    RL --> S
```

## Tehnologije

| Oblast | Alati |
|---|---|
| modelovanje | PyTorch, timm (EfficientNet-B0, MobileNetV4, ConvNeXt/DINOv3), scikit-learn |
| kvalitet podataka | cleanlab, Union-Find deduplikacija nad embeddinzima |
| optimizacija | Optuna (TPE sampler, MedianPruner, SQLite storage), Weights & Biases |
| serviranje | ONNX, ONNX Runtime, FastAPI, Uvicorn, SQLite |
| infrastruktura | Docker, Docker Compose, GitHub Actions |
| monitoring | Prometheus, Grafana (provisioning iz koda), PSI i Kolmogorov–Smirnov test |
| trening | Kaggle i Google Colab GPU notebook-ovi, lokalni CPU |

## Pokretanje iz praznog kloniranja

Binarni artefakti (`artifacts/`, `data/`, `runs/`) nisu u gitu, pa se prvo prave lokalno.
Bez njih `docker build` ne prolazi.

### 1. Okruženje

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

### 2. Podaci

```powershell
.\.venv\Scripts\python.exe scripts\stanford_to_kaggle.py --out data\raw
.\.venv\Scripts\python.exe scripts\eda.py
```

### 3. Embeddinzi, deduplikacija, podela

```powershell
.\.venv\Scripts\python.exe -m dogbreeds.embed --model efficientnet_b0.ra4_e3600_r224_in1k --out data\emb\efficientnet_b0
.\.venv\Scripts\python.exe -m dogbreeds.dedup --emb data\emb\efficientnet_b0 --threshold 0.93 --out data\raw\labels_grouped.csv
.\.venv\Scripts\python.exe -m dogbreeds.data --set data.labels_csv=data/raw/labels_grouped.csv
```

### 4. Trening glave, prag, izvoz

```powershell
.\.venv\Scripts\python.exe -m dogbreeds.probe --emb data\emb\efficientnet_b0 --out runs\probe_efficientnet_b0
.\.venv\Scripts\python.exe -m dogbreeds.threshold --run runs\probe_efficientnet_b0
.\.venv\Scripts\python.exe -m dogbreeds.export --checkpoint runs\probe_efficientnet_b0\best.pt --out artifacts
.\.venv\Scripts\python.exe scripts\export_notdog.py
.\.venv\Scripts\python.exe scripts\make_drift_reference.py
```

Posle ovoga u `artifacts/` postoje `model.onnx`, `model.json`, `notdog.onnx` i
`notdog.json`, a u `reports/` postoje `threshold.json` i `drift_reference.json`.

### 5. Servis

```powershell
.\.venv\Scripts\python.exe -m uvicorn service.app:app --port 8000
```

Mini frontend je na http://127.0.0.1:8000, a Swagger na http://127.0.0.1:8000/docs.
Prvi zahtev traje oko 250 ms zbog hladnog starta ONNX sesije, svaki sledeći oko 45 ms.

`app.py` je ASGI aplikacija, ne skripta. Pokreće se preko `uvicorn` i to iz korena
projekta, jer koristi paket `dogbreeds/`.

### 6. Docker i monitoring stek

```powershell
docker compose up -d --build
```

| Adresa | Šta je tamo |
|---|---|
| http://127.0.0.1:8001 | servis |
| http://127.0.0.1:3000/d/dog-breed-classifier/ | Grafana panel, 12 panela |
| http://127.0.0.1:9090/alerts | stanje 10 alarma |
| http://127.0.0.1:8001/drift?refresh=true | izveštaj o driftu |

Punjenje panela prometom i provera da detektor drifta zaista reaguje.

```powershell
.\.venv\Scripts\python.exe scripts\replay.py --url http://127.0.0.1:8001 --workers 2
.\.venv\Scripts\python.exe scripts\replay.py --url http://127.0.0.1:8001 --workers 2 --limit 600 --degrade mutno
.\.venv\Scripts\python.exe scripts\relabel_candidates.py
```

`--workers 2` nije proizvoljno. Servis zasićuje na približno dva paralelna zahteva, a na
četiri klijenta p95 skače sa 79 na 234 ms dok propusnost pada.

### Najkraći put, za Windows

| Fajl | Šta radi |
|---|---|
| `pokreni.bat` | digne servis na portu 8000 i otvori frontend |
| `testiraj.bat` | pošalje slike iz `primeri/` i ispiše odgovore |
| `monitoring.bat` | digne ceo stek i otvori Grafanu, `monitoring.bat stop` ga gasi |
| `provera.bat` | proveri lanac servis do Prometheus do Grafana i kaže gde puca |

## API

| Ruta | Šta radi |
|---|---|
| `POST /predict` | slika do tri rase sa verovatnoćama, `confident`, `is_dog`, `request_id` |
| `POST /feedback` | korisnik javlja tačnu rasu, vraća da li je bila u top-3 |
| `GET /health` | verzija modela, broj klasa, prag, stanje drifta, uptime, brojači |
| `GET /drift` | PSI i KS po obeležju u odnosu na zamrznutu referencu sa val skupa |
| `GET /breeds` | spisak 120 rasa |
| `GET /metrics` | Prometheus |
| `GET /` | mini frontend sa drag and drop poljem |

Primer odgovora.

```json
{
  "request_id": "0f2c...",
  "predictions": [
    {"breed": "cocker_spaniel", "probability": 0.991},
    {"breed": "golden_retriever", "probability": 0.003},
    {"breed": "dandie_dinmont", "probability": 0.002}
  ],
  "confident": true,
  "is_dog": true,
  "dog_score": 0.93,
  "signals": {"max_prob": 0.991, "top3_mass": 0.996, "entropy": 0.08,
              "threshold": 0.915, "signal": "top3_mass"},
  "model_version": "probe_efficientnet_b0",
  "latency_ms": 44.6
}
```

Validacija ulaza ide pre bilo kakvog računanja. Nepodržan tip vraća 415, fajl veći od
dozvoljenog 413, prazan fajl i nedekodljiva slika 400, prekoračen timeout 504.

## ML životni ciklus po fazama

| Faza | Gde |
|---|---|
| labeliranje podataka | `dogbreeds/labelcheck.py` sa cleanlab, `dogbreeds/dedup.py` za parove sa istom slikom i različitom labelom |
| treniranje | `dogbreeds/probe.py` za linear probe, `dogbreeds/train.py` za pun fine-tuning |
| evaluacija | `dogbreeds/evaluate.py` i `dogbreeds/metrics.py`, top-1/3/5, log-loss, ECE, per-class, konfuzije |
| pronalaženje najboljih hiperparametara | `dogbreeds/hpo.py`, Optuna TPE sa MedianPruner-om, `reports/hpo_probe.json` |
| monitoring u produkciji | `docker-compose.yml`, `monitoring/`, `dogbreeds/drift.py`, ruta `GET /drift` |
| kontinualno unapređivanje | `POST /feedback`, `scripts/relabel_candidates.py`, `.github/workflows/ci.yml` |

## Kako je obezbeđeno da brojevi nisu naduvani

**Deduplikacija pre podele.** Stanford Dogs sadrži serije fotografija istog psa iz iste
sesije. Ako jedna padne u train a druga u test, model na testu pamti umesto da
generalizuje. Slike se grupišu Union-Find algoritmom nad parovima čija kosinusna sličnost
prelazi 0,93, pa cela grupa ide u isti skup. Prag je izabran tabelom, ne osećajem
(`reports/dedup.json`). Posle podele proverene su četiri invarijante. Nula grupa curi
između skupova, nula zajedničkih identifikatora, sve 120 klasa postoji u svakom skupu,
srednje odstupanje stratifikacije 0,026pp.

**Test skup se ne dira.** Learning rate, hiperparametri, temperatura kalibracije i prag
sigurnosti biraju se isključivo na val skupu. Test je izmeren jednom.

**Intervali poverenja uz svaku razliku.** Na 2.058 slika interval za top-3 je ±0,57pp.
Nijedna odluka u projektu nije doneta na razlici manjoj od intervala.

**Paritet puta za serviranje.** `tests/test_probe_parity.py` proverava da pun PyTorch
model i glava nad keširanim embeddingom daju iste logite. Ta provera je otkrila da je
normalizacija embeddinga tiho kvarila deployment put, pri čemu su predikcije ostajale
tačne a sve verovatnoće postajale 1,000.

**Verifikacija izvezenog artefakta.** `dogbreeds/export.py` poredi svaki izvezen model sa
FP32 referencom i briše ga ako se ne slaže, pa artefakt koji ne radi ne može tiho da
završi u `artifacts/`.

## Monitoring i drift

Tačnost u produkciji se ne može meriti, jer korisnik pošalje sliku i ne kaže koja je rasa.
Zato se prati da li se raspodela onoga što model vidi i izbacuje pomerila u odnosu na dan
kad je model izmeren.

Referenca se pravi jednom, iz val skupa, kroz isti produkcioni put, i zamrzava u
`reports/drift_reference.json`. Servis svakih 30 sekundi poredi poslednja 24 sata sa tom
referencom i izlaže rezultat kao Prometheus gauge.

Prate se dve mere, namerno različite po prirodi. PSI poredi udele po binovima i ima
ustaljene granice, gde je ispod 0,10 stabilno a iznad 0,25 drift. KS je najveća razlika
dve kumulativne raspodele, ne zavisi od binovanja i daje p-vrednost.

Alarm nije isporučen neproveren. Kroz servis je pušteno 600 namerno zamućenih slika, što
oponaša stvaran uzrok drifta kada deo korisnika pređe na lošiju kameru.

| | čist promet | 22% zamućenih |
|---|---|---|
| top-1 | 90,33% | 75,67% |
| top-3 | 98,15% | 90,33% |
| udeo odgovora uz upozorenje | 3,94% | 25,0% |
| PSI za `top3_mass` | 0,006 | 0,038, dakle još uvek stabilno |
| KS za `top3_mass` | 0,028 (p = 0,66) | **0,087 (p = 2,7e-05)** |

PSI nad deset kvantilnih binova nije osetljiv na delimično zagađenje prometa, a KS jeste.
Da je alarm bio samo na PSI, pad tačnosti od 8pp prošao bi nezapaženo. Zato alarm na KS
ima dvostruki uslov, praktični `D > 0,05` i statistički `p < 0,01`.

Urađena je i negativna kontrola. Na čistom test skupu od 2.158 zahteva sva obeležja su
stabilna, najgori PSI je 0,068. Detektor koji pali alarm na podacima iz iste raspodele bio
bi isključen prve nedelje.

## Petlja kontinualnog unapređivanja

Model pogađa 98,15% u top-3, pa bi nasumično uzimanje 500 novih slika dalo oko 490 koje
model već zna. `scripts/relabel_candidates.py` zato bira po prioritetu.

| Prioritet | Razlog | Nađeno u 2.158 zahteva |
|---|---|---|
| 1 | korisnik ispravio, tačna rasa nije bila ni u top-3 | 18 |
| 2 | korisnik ispravio, bila u top-3 ali ne prva | 41 |
| 3 | nisko poverenje, bez ispravke | 57 |
| 4 | kapija rekla da nije pas, korisnik nije reagovao | 19 |
| | **ukupno** | **135, odnosno 6,3% prometa** |

Izlaz je `reports/relabel_candidates.csv`, spreman za Label Studio.

Nalaz je da doznačavanje ovde ne pomaže mnogo. Parovi rasa koje su korisnici ispravljali
isti su oni koje je cleanlab prijavio nad trening podacima, dakle nije reč o lošim
labelama nego o klasama koje se iz jedne fotografije ne razlikuju.

> Promet u bazi je **simuliran** skriptom `scripts/replay.py` nad test skupom, nije od
> pravih korisnika. Tačni odgovori dolaze iz `test.csv`, ispravke se šalju za 30% grešaka
> i 2% tačnih odgovora, jer ni pravi korisnici ne prijavljuju svaku grešku.

## Testovi i CI

38 testova, svi prolaze. Testovi su pisani nad invarijantama, a ne nad tim da kod ne puca.

| Fajl | Šta štiti |
|---|---|
| `tests/test_smoke.py` | ceo pipeline nad lažnim podacima |
| `tests/test_dedup.py` | Union-Find i traženje parova |
| `tests/test_probe_parity.py` | paritet puta za serviranje, čuva od normalizacije koja kvari logite |
| `tests/test_service.py` | ugovor ruta i validacija ulaza |
| `tests/test_drift.py` | invarijante PSI i KS, PSI identičnih raspodela je nula, KS ne alarmira na dva uzorka iz iste raspodele |

CI (`.github/workflows/ci.yml`) ima tri posla razdvojena po brzini. Posao `monitoring`
proverava `docker compose config`, `promtool check rules` i dashboard JSON. Posao `servis`
instalira samo `requirements-service.txt` i tvrdi da se `torch` **ne** učitava u
produkcionom putu, jer bi inače Docker image skočio sa 605 MB na oko 2,5 GB. Posao
`testovi` pušta pun pytest.

CI namerno ne gradi Docker image, jer `Dockerfile` kopira `artifacts/` koji nije u gitu.
Build sa praznim artefaktima dao bi zelen status koji ništa ne dokazuje.

## Poznata ograničenja

**Curenje iz ImageNet-a nije razdvojeno od efekta nadgledanog treninga.** EfficientNet-B0
i MobileNetV4 pretrenirani su na ImageNet-1k koji sadrži upravo ovih 120 rasa kao klase,
pa su njihovi feature-i trenirani sa labelama za baš ovaj problem. DINOv3 nikad nije video
nijednu labelu i zaostaje 5,6pp. Moguća su dva objašnjenja, curenje iz ImageNet-a ili to
da linear probe sistematski favorizuje nadgledane reprezentacije. Razdvojilo bi ih merenje
na spoljnom test skupu iz drugog izvora, što nije rađeno.

**INT8 kvantizacija ne radi i ne isporučuje se.** Svih 11 isprobanih konfiguracija daje
tačnost na nivou slučajnog pogađanja. Uzrok je izmeren alatom `qdq_loss_debug`, gde 97 od
240 tenzora, odnosno 40%, ima negativan SQNR, dakle šum kvantizacije je veći od signala.
Depthwise konvolucije i SiLU aktivacije u EfficientNet-u prave ekstremna odstupanja po
kanalima, a statička kvantizacija aktivacija radi po tenzoru i to ne može da predstavi.
Pomoglo bi quantization-aware training. Nije rađeno jer FP32 model već ispunjava budžet
dvostruko, 16,6 MB naspram granice od 50 MB i p95 48,8 ms naspram granice od 100 ms.

**Tri veličine pudlice i dve veličine šnaucera se ne mogu razdvojiti.** Razlika je visina
psa, koja u isečenoj fotografiji ne postoji. Spajanje klasa je izmereno i podiže top-1 sa
90,33% na 90,72%, ali nije primenjeno jer bi sistem izgubio granularnost od 120 rasa.

**Kapija za slike koje nisu psi kalibrisana je jednostrano.** Prag 0,6755 izabran je tako
da prođe 99% poznatih pasa. Koliko slika bez psa pogrešno prođe nije izmereno, jer nemamo
negativan skup. Za to treba 100 do 200 slika bez psa.

**Alertmanager nije dignut.** Alarmi se pale i vide se na `/alerts` i u Grafani, ali
obaveštenje ne stiže na mejl ni na Slack, jer za to treba SMTP nalog ili webhook.

**Servis zasićuje na približno dva paralelna zahteva** na osam jezgara sa četiri ONNX
niti. Za veći promet treba više replika sa manje niti po replici, ne jedna replika sa
više niti.

## Struktura

```
dogbreeds/            biblioteka
  config.py           YAML plus override iz komandne linije
  data.py             podela train/val/test, Dataset, transformacije
  embed.py            ekstrakcija embeddinga, vraca SIROVE feature
  dedup.py            Union-Find, trazenje parova, sweep praga
  probe.py            linear probe plus uracunata standardizacija
  model.py            timm model, grupe parametara, zamrzavanje
  train.py            pun fine-tuning plus Optuna hook
  metrics.py          top-k, log-loss, ECE, temperature scaling
  evaluate.py         test metrike, per-class, konfuzije, kalibracija
  labelcheck.py       cleanlab, trazenje pogresnih labela
  hpo.py              Optuna TPE plus pruning, prostori probe i finetune
  threshold.py        izbor praga sigurnosti na val skupu
  notdog.py           kapija nije pas, ImageNet klase 151 do 275
  export.py           ONNX, INT8, benchmark, verifikacija artefakta
  inference.py        produkcioni Predictor, bez torch-a
  drift.py            PSI plus KS, zamrznuta referenca, bez torch-a

service/              FastAPI servis, bez torch-a
  app.py              rute
  config.py           podesavanja preko env promenljivih
  store.py            SQLite dnevnik predikcija i povratnih informacija
  static/index.html   frontend

scripts/              pomocne skripte, od preuzimanja podataka do replay-a prometa
monitoring/           prometheus.yml, alerts.yml, Grafana provisioning i dashboard
configs/              baseline.yaml i varijante putanja
notebooks/            EDA i Kaggle fine-tuning
tests/                38 testova
reports/              svi izmereni rezultati u JSON formatu
```

Van gita su `data/`, `runs/`, `artifacts/`, `optuna.db`, `primeri/` i lične beleške, jer
su binarni ili se reprodukuju iz koda.

## Okruženje

Python 3.14.5. Ključne verzije su torch 2.14.1+cpu, timm 1.0.30, onnxruntime 1.31.0,
optuna 5.0.0, cleanlab 2.9.0, fastapi 0.143.0. Razvijano i mereno na AMD Ryzen 7 5700U sa
osam jezgara, bez NVIDIA grafičke kartice.

Za duge poslove na laptopu vredi ograničiti broj niti.

```powershell
$env:OMP_NUM_THREADS="4"; $env:MKL_NUM_THREADS="4"
```

## Autor

**Bane Pavlović** — [GitHub @banep33](https://github.com/banep33) · banepavlovic33@gmail.com
