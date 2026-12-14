# Week 10 — NLP: Word Embeddings

## Stappen in natural language processing

1. Tokenisatie
2. Vectorisatie
3. Word embedding (woordverankering)
4. Transformer model (deep learning) trainen
5. Transformer model, voorspellen
6. Output terug omzetten naar tekst

- We beschouwen **eenvoudige tokenisatie**: een token is exact 1 woord.
- Deze les beperkt zich tot **stappen 1, 2 en 3**; in plaats van een deep learning model (stap 4) bekijken we **klassiekere modellen**.

> GPT = generative pre-trained Transformer; een deep learning model dat onder chatGPT en andere zit.

## Preprocessing met NLTK

- NLTK biedt de toolkits voor de eerste stap van de pipeline; tokenmodellen laad je **eenmalig** met `nltk.download(...)`.
- **Tokenisatie**: tekst splitsen in zinnen en woorden; data: `punkt`.
- **Stopwoorden**: woorden zonder eigen betekenis (de, en, een) verwijderen; data: `stopwords`.
- **Normalisatie**: lowercasing, lemmatisatie en stemming; data: `wordnet`.
- **POS tagging**: een label toekennen zoals werkwoord of zelfstandig naamwoord.

```python
import nltk
nltk.download("punkt")       # tokenisatiemodellen
nltk.download("stopwords")  # stopwoordenlijsten

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

zin = "In onze tuin jaagt de kat op een muis"
tokens = word_tokenize(zin.lower())
woorden = [w for w in tokens if w not in stopwords.words("dutch")]
```

- Dezelfde NLTK-tokenizer gebruiken we straks vóór Word2Vec.

## Woorden worden vectoren

- Computers en algoritmes kunnen **niet overweg met woorden**; ze hebben een systeem nodig om woorden om te zetten naar **vectoren** in een hoogdimensionale vectorruimte.
- Dit heb je nodig **vóór** je de data aan een ander model (typisch een neural net) geeft.
- Elk woord krijgt een vector met **evenveel dimensies** als de embedding, bv. "Ik heb een kat":

| woord | d1 | d2 | d3 |
|---|---|---|---|
| Ik | -1 | 0 | 1 |
| heb | 0 | 1 | 0 |
| een | 2 | -1 | 0 |
| kat | 0 | 0 | -1.9 |

*Dimensie van de embedding = lengte van de vector.*

### Makkelijkste optie: one-hot encoding

- One-hot encoding kennen we al van **categorische variabelen**; het werkt **in theorie**, maar niet in de praktijk.
- De dimensie van de embedding moet **even groot** zijn als het aantal woorden in de dictionary:

| woord | d1 | d2 | d3 |
|---|---|---|---|
| kat | 1 | 0 | 0 |
| hond | 0 | 1 | 0 |
| muis | 0 | 0 | 1 |

> 📌 Dat **schaalt niet**: bij een groot woordenboek wordt elke vector enorm lang.

- Er is **geen enkel verband** tussen de vectoren; de computer kan niet leren dat *Rome* zich tot *Italië* verhoudt zoals *Parijs* tot *Frankrijk*. Het model **capteert geen betekenis**.

## Betekenis via context

- Kan een vector 'betekenis' hebben? Zonder context **niet**: bv. het woord *tezgüino*.
- Via zinnen zoals "Er staat een fles ___ op tafel", "Iedereen houdt van ___", "___ maakt je dronken", "___ wordt gemaakt van graan" → conclusie: *tezgüino* is een **alcoholische drank** gemaakt uit graan.
- Welke woorden passen in deze contexten? *tezgüino* en *wijn* passen in de meeste, *motorolie* in enkele, *luid* in geen enkele.
- **Conclusie**: woorden die in **veel dezelfde contexten** voorkomen zijn qua betekenis **gelijkaardig**; de woord-vector moet dus **informatie over context** bevatten.

## Count-based methoden

- Geef een **grote voorbeeldtekst** (een corpus) en stel de hele **contextmatrix** op; pas dan **dimensionaliteitsreductie** toe op deze **enorme en heel ijle (sparse)** matrix.
- Similariteit tussen woorden via **cosinus similariteit**.
- **Cosinus similariteit** tussen 2 datapunten $\boldsymbol{x}$, $\boldsymbol{y}$ met $n$ features:

$$S_c(\boldsymbol{x}, \boldsymbol{y}) = \frac{\sum_i x_i y_i}{|\boldsymbol{x}| \, |\boldsymbol{y}|}$$

  - **Efficiënt** in sparse matrices dankzij de vele nullen; het is de **cosinus van de hoek** tussen de 2 vectoren. Hoe dichter de richtingen, hoe **dichter dit getal bij 1** ligt.
  - Zie ook de les over recommender systemen.

### Wat is context?

- Context = de woorden **vóór en ná** een bepaald woord in een zin. Bv. "In onze tuin jaagt de **kat** op een muis" → een **2-sized window** rond *kat*; een groter venster heet 3-context, 5-context, ...
- Tel voor elke context **hoe vaak** een woord daarin voorkomt in het corpus → dat levert een embedding op.

### PMI: pointwise mutual information

$$PMI(\text{woord}, \text{context}) = \log \frac{P(\text{woord} \mid \text{context})}{P(\text{woord})}$$

- $P$ staat voor *probability* (kans).
- **Positieve PMI**: woord en context komen **vaker** samen voor dan verwacht; **negatieve PMI**: **minder vaak** dan verwacht. Hoe positiever, hoe **sterker de samenhang**.
- Bv. uit een klein corpus: *wijn* en *tezgüino* horen bij *drinken* en *gemaakt*; *bank* enkel bij *geld*; *motorolie* bij geen enkele context.

| woord | drinken | geld | gemaakt |
|---|---|---|---|
| wijn | 2.2 | -3.1 | 0.4 |
| tezgüino | 1.5 | -1.0 | 1.0 |
| bank | -1.2 | 2.0 | 0.3 |
| motorolie | -0.9 | -2.0 | -1.1 |

### PPMI: positive PMI

- Zet alle **negatieve getallen op 0** → de matrix wordt **nooit negatief**; enkel de **positieve samenhangen** blijven over.
- Dit is de huidige **state-of-the-art** voor embeddings vóór een neural net.

| woord | drinken | geld | gemaakt |
|---|---|---|---|
| wijn | 2.2 | 0 | 0.4 |
| tezgüino | 1.5 | 0 | 1.0 |
| bank | 0 | 2.0 | 0.3 |
| motorolie | 0 | 0 | 0 |

## Bag-of-words

- Het **simpelste model**: een document wordt een **onordelijke zak** (bag) van woorden.
- Enkel **hoe vaak** een woord voorkomt telt; de **volgorde** doet er niet toe. Elk document krijgt zo een **telvector** over het hele woordenboek.
- Het is de **eenvoudigste vorm van vectorisatie** (stap 2 van de pijplijn).
- Bv. doc 1 "de kat jaagt op de muis" → vector (2, 1, 1, 1, 1, 0); doc 2 "de hond jaagt de kat" → vector (2, 1, 1, 0, 0, 1).

| term | doc 1 | doc 2 |
|---|---|---|
| de | 2 | 2 |
| kat | 1 | 1 |
| jaagt | 1 | 1 |
| op | 1 | 0 |
| muis | 1 | 0 |
| hond | 0 | 1 |

```python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(zinnen)
```

- Resultaat: een **sparse matrix** — één rij per zin/document — een **document-term matrix** (aantal per term). Het is ook de **basis van TF-IDF**.

### Beperkingen van bag-of-words

- **Geen volgorde**: "de hond jaagt de kat" en "de kat jaagt de hond" zien er identiek uit.
- **Geen betekenis**: *wijn* en *drank* zijn twee volledig onafhankelijke kolommen.
- **Sparse en lang**: elke vector is even lang als het hele woordenboek.
- De vector hoort bij een **document**, niet bij een woord.

> Word2Vec (volgende sectie) leert per **woord** een **dense** vector die wél context en betekenis vasthoudt.

### Bag-of-words versus Word2Vec

| | bag-of-words | Word2Vec |
|---|---|---|
| niveau | document | woord |
| vector | tellen van termen | iteratief leren |
| vorm | sparse & lang | dense & kort |
| betekenis | geen | via context |
| volgorde | verloren | bewaard via window |

- Bag-of-words is **eenvoudig** en snel, een prima baseline; Word2Vec is krachtiger, maar vraagt **meer data en tuning**.

## Vectorisatie met TF-IDF

- **TF-IDF** = **T**erm **F**requency – **I**nverse **D**ocument **F**requency.
- **TF** (term frequency): hoe vaak een term in een document voorkomt; **IDF** (inverse document frequency): hoe zeldzaam de term over het hele corpus is.

$$TFIDF(t, d) = TF(t, d) \cdot \log\frac{N}{DF(t)}$$

- $N$ = aantal documenten; $DF(t)$ = aantal documenten waarin term $t$ voorkomt.
- Zeldzame, betekenisvolle woorden krijgen een **groot gewicht**; veelvoorkomende woorden (de, en, van) **weinig gewicht**.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)
```

- Resultaat: een **sparse gewogen matrix** per document, ideaal als input voor cosinus similariteit of BM25.

## Word2Vec

- Informatie over context willen we **in de woord-vector** krijgen; woorden worden 'geleerd' om te 'weten' **in welke context** ze voorkomen — via een **iteratief (stapsgewijs) proces**:
  1. Neem een **groot corpus** tekst.
  2. Ga over de tekst, **woord per woord**, met een sliding window van contextwoorden.
  3. Bereken voor het centrale woord de **kansen op de contextwoorden**.
  4. Pas de **vector van dat woord** aan.
- Elke stap verschuift het venster **één woord verder**.

### Skip-Gram en CBOW

- Word2Vec kent **twee modellen**.
- **Skip-Gram** (focus van deze les): geef het **centrale woord**, voorspel de **contextwoorden** → per paar de kans $P(w_{t+j} \mid w_t)$.
- **CBOW** (continuous bag-of-words) doet het **omgekeerde**: contextwoorden → centraal woord.
- Bv. "In onze tuin jaagt de kat op een muis" met centraal woord *jaagt* ($w_t$) en een 2-sized window → context *tuin*, *de*, *kat*, *op*. Elk rijtje is **1 trainingsvoorbeeld** van Skip-Gram; doel per paar: $P(w_{t+j} \mid w_t)$ zo **hoog** mogelijk, de cost zo **laag** mogelijk.

| centraal woord $w_t$ | contextwoord $w_{t+j}$ |
|---|---|
| jaagt | tuin |
| jaagt | de |
| jaagt | kat |
| jaagt | op |

| | Skip-Gram | CBOW |
|---|---|---|
| input | centraal woord | contextwoorden |
| target | contextwoorden | centraal woord |
| tempo | trager (update per paar) | sneller |
| zeldzame woorden | beter | zwakker |
| frequente woorden | goed | erg goed |

> In Gensim kies je Skip-Gram met `sg=1`; zonder `sg` wordt **CBOW** getraind.

### Objective function: likelihood en cost

$$L(\theta) = \prod_{t=1}^{T} \prod_{-m \le j \le m,\ j \neq 0} P(w_{t+j} \mid w_t, \theta)$$

$$J(\theta) = -\frac{1}{T} \log L(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{j} \log\big(P(w_{t+j} \mid w_t, \theta)\big)$$

- $T$ = lengte van het corpus; $m$ = grootte van het sliding window; $\theta$ = te optimaliseren parameters — **de word embeddings**.
- Deze **cost functie** wil Word2Vec minimaliseren. Leeswijzer: "ga over alle tekst", "met een sliding window van grootte m", "bereken de kans op het contextwoord gegeven het centrale woord".

### De kans berekenen: softmax

- Elk woord heeft **2 vectoren** in de embedding: als **centraal woord** $v_w$, als **contextwoord** $u_w$.

$$P(w_{t+j} \mid w_t) = \frac{\exp\big(u_{w_{t+j}}^{\mathsf T} \cdot v_{w_t}\big)}{\sum_{w \in V} \exp\big(u_w^{\mathsf T} \cdot v_{w_t}\big)}$$

- Dot product van de vectoren = "hoe gelijkaardig zijn ze"; normalisatie over **heel het woordenboek**. Dit is een **softmax** functie — komt vaak terug in NLP (en in deep learning).
- Bv. $P(\text{tuin} \mid \text{jaagt})$: $u_{\text{tuin}}$ = context vector, $v_{\text{jaagt}}$ = 'centrale' vector.

### Training

- Trainen = een **zo goed mogelijke word embedding** vinden (de parameters): de cost functie zo **laag mogelijk** over een heel corpus.
- **Gradient descent** — woord per woord, per paar 'centraal woord + contextwoord':

$$\theta^{\text{nieuw}} = \theta^{\text{oud}} - \alpha \nabla_\theta J(\theta)$$

  - $\alpha$ = de leerratio.
- Voor het paar "tuin jaagt":

$$J_{t,j}(\theta) = -\big(u_{\text{tuin}}^{\mathsf T} \cdot v_{\text{jaagt}}\big) + \log \sum_{w \in V} \exp\big(u_w^{\mathsf T} \cdot v_{\text{jaagt}}\big)$$

  - Hangt enkel af van alle contextvectoren en **1 centrale woordvector** (*jaagt*); effect: *tuin* en *jaagt* komen **dichter** bij elkaar, alle andere woorden **verder weg**.
- De procedure **werkt**, maar is **inefficiënt**: bij elke stap moet **heel het vocabularium** geüpdatet worden.

### Negative sampling

- Neem een **willekeurige deelselectie** van de contextwoorden en beperk de 'negatieve updates' tot die **subset** — vandaar de naam.
- Steunt op: een willekeurig woord heeft **bijna nooit iets** te maken met het centrale woord.

### Hyperparameters en code

- **Skip-Gram** (centraal woord → contextwoorden) met negative sampling.
- Hyperparameters:

| parameter | aanbevolen |
|---|---|
| negative samples | kleine datasets **15–20**, grote datasets **2–5** |
| embedding dimensionaliteit | **300** (varianten zoals 100 of 50) |
| sliding window (context) | **5–10** |

- Kleine windows geven **inwisselbare** woorden, grote windows **verwante** woorden.

```python
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

tokenized_corpus = [word_tokenize(sentence.lower()) for sentence in corpus]
model = Word2Vec(sentences=tokenized_corpus, vector_size=100,
                 window=5, min_count=1, workers=4, sg=1)
```

- `vector_size` en `window` zijn de hyperparameters van hierboven; `sg=1` selecteert **Skip-Gram**, zonder `sg` traint Gensim **CBOW**.
- Corpus eerst **lowercase en tokeniseren** met NLTK.

### Verdieping

- **'The Illustrated Word2Vec'** van Jay Alammar (2019) legt het algoritme uit met heldere visualisaties: https://jalammar.github.io/illustrated-word2vec/

## Andere embeddings: GloVe en fastText

- **GloVe** (global vectors) leert vectoren uit **wereldwijde co-occurrence statistieken**: bouwt een matrix met hoe vaak woorden **samen voorkomen** en herleidt die met **dimensionaliteitsreductie** tot vectoren. Vergelijkbaar resultaat als Word2Vec, met een **andere trainingsaanpak**.
- **fastText** leert naast elk woord ook **subwoorden** (char n-grams); een woord wordt de **som van zijn subwoorden**. Zo kunnen **onbekende woorden** (OOV) toch een vector krijgen — handig voor talen met veel **vervoegingen en verbuigingen**.

### Overzicht van embedding methoden

| methode | aanpak | pluspunt |
|---|---|---|
| bag-of-words | telvector per document | eenvoudig en snel |
| count-based / PPMI | contextmatrix | betekenis via context |
| TF-IDF | gewogen telling | relevantie per document |
| Word2Vec | neurale context | dense en semantische relaties |
| GloVe | globale co-occurrence | snel en goed bij groot corpus |
| fastText | subwoorden | kan onbekende woorden aan |

## Transformer embeddings

- Klassieke embeddings geven **1 vaste vector per woord**; **transformer embeddings** (bv. BERT) geven een vector **per context**.
- Bv. *bank* in "de leuning van de bank" en in "het geld op de bank" krijgt een **andere vector**.
- **Pre-trained** op gigantische corpora; het model zelf train je niet.
- Dit is **stap 4** in de NLP-pijplijn (deep learning), hier ter kennisname.
- De transformerarchitectuur komt uit de paper **'Attention Is All You Need'** (Vaswani et al., 2017): https://arxiv.org/abs/1706.03762

> Klassieke embeddings zitten óók als **eerste laag** in transformer modellen.

## Semantic space

- **Nearest neighbours**: woorden met gelijkaardige betekenis liggen dicht bij elkaar.
- **Lineariteit** van de vectorruimte:

$$\text{King} - \text{Man} + \text{Woman} \approx \text{Queen}$$

- Een eigenlijk **bijna ongelooflijk resultaat**.

## Best practises (Week 10)

- Gebruik **nooit one-hot encoding** als word embedding: het schaalt niet en capteert geen betekenis.
- Count-based, **PPMI** en **TF-IDF** leveren sparse vectoren; TF-IDF weegt op zeldzaamheid.
- Word2Vec: kies **Skip-Gram** (`sg=1`) en hyperparameters bewust — window **5–10**, dimensie **300**, negative samples **2–5** tot **15–20**.
- Lowercase en tokeniseer het corpus **consequent** vóór het trainen (NLTK).

## Kernpunten

- NLP-pipeline: **preprocessing → tokenisatie → vectorisatie → embedding**.
- Bag-of-words / count-based / PPMI / TF-IDF leveren **statistische** vectoren; Word2Vec leert **iteratief** via softmax-kansen.
- **GloVe** en **fastText**: andere manieren om dense embeddings te leren; fastText kent ook onbekende woorden.
- **Transformer embeddings** zijn contextueel en passen in stap 4 (deep learning).




