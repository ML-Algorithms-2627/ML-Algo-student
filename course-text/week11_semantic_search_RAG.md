# Week 11 — Semantic Search & RAG

## Herhaling week 10

- NLP-pipeline: tokenisatie → vectorisatie → word embedding.
- **Word2Vec**: elk woord een dense vector via context (skip-gram).
- Count-based methoden en **PPMI**: een sparse contextmatrix.
- **TF-IDF**: weegt termen op zeldzaamheid, basis voor BM25.
- Dense embeddings leggen **betekenis** vast: gelijkaardige woorden liggen dicht bij elkaar.

## Van woord naar document

- Week 10: één **vector per woord**; vandaag: één **vector per document of chunk**.
- **Document-embedding modellen** (SBERT) leunen op dezelfde ideeën.
- Klassieke embeddings zijn **statisch**, transformer-embeddings **contextueel**.

> De overstap van woord- naar document-vectoren is de kern van deze les.

## Van woorden naar documenten

- Tot nu toe kregen **woorden** een vector; voor RAG krijgen hele **documenten** (of tekst-chunks) een vector.
- **Eenvoudig**: het **gemiddelde** van de woordvectoren:

$$d = \frac{1}{N} \sum_{i=1}^{N} \text{embedding}(w_i)$$

- Bv. document "de kat jaagt de muis" → het gemiddelde van de woordvectoren geeft een document-vector. Het gemiddelde is **snel en simpel**, maar **vervaagt** per woord de specifieke betekenis.
- Beter: een gespecialiseerd **document-embedding model** (bv. SBERT via `sentence-transformers`).

### Document-embedding model (SBERT)

- Een gespecialiseerd model leert **per document of chunk** één dense vector.
- Word2Vec-vectoren zijn **statisch**, SBERT-embeddings zijn **contextueel**; SBERT is getraind met tekstparen die qua betekenis dicht moeten liggen.

| methode | niveau | vector |
|---|---|---|
| word2vec gemiddeld | woorden → document | som / gemiddelde |
| SBERT | document / chunk | direct geleerd |

## Semantic search

- Embed **alle documenten** én de **query** met **dezelfde** functie.
- **Cosinus similariteit** zoekt de documenten die **qua betekenis** het dichtst liggen — geen keyword matching, wel zoeken op **betekenis**.
- **Top-k** = de **meest relevante documenten**.
- Sorteer de cosinus-scores **aflopend** en neem de **top-k** (bv. bij k=3 enkel de drie hoogste scores).

## BM25: klassieke retrieval

- **BM25** sorteert documenten op relevantie voor de **zoektermen**, bouwend op het **TF-IDF**-idee, met **twee toevoegingen**:
  - **lengtenormalisatie**: korte documenten scoren hoger dan lange.
  - **saturatie**: hoe vaker een term voorkomt, hoe minder extra gewicht — de termfrequentie-curve wordt na een punt **vlak** (het eerste voorkomen telt het meest, het tiende bijna niet meer).

$$score(D,Q) = \sum_{t \in Q} IDF(t) \cdot \frac{f(t,D)\,(k_1+1)}{f(t,D) + k_1\,(1-b+b\,\frac{|D|}{avgdl})}$$

- $f(t,D)$ = hoe vaak term $t$ in document $D$ voorkomt; $k_1$ en $b$ = parameters voor **saturatie** en **lengtenormalisatie**.

### Hybride zoeken

- BM25 pakt **eigennamen, codes en exacte termen**; embeddings pakt **synoniemen en parafrases**.
- Samen scoren ze vaak beter dan elk apart: **hybride zoeken** = BM25 (keywords) + embeddings (betekenis).

## RAG: retrieval-augmented generation

- Combineer **semantic search** met een LLM:
  1. **Retrieval**: semantic search haalt de top-k **context** op bij de vraag.
  2. **Generation**: die context gaat in de **prompt** van een LLM.
  3. De LLM antwoordt **op basis van de opgehaalde documenten**.
- De opgehaalde chunks plak je in de prompt; het antwoord moet **gestaafd** zijn door die context — **zonder relevante context weigert** het model te antwoorden.
- Voordeel: een LLM kan over **jouw documenten** antwoorden, zonder (her)trainen.
- De **chunkgrootte** en **top-k** bepalen hoe goed de context aansluit.

## LangChain: framework voor LLM-apps

- **LangChain** biedt herbruikbare bouwstenen voor RAG-pijplijnen:
  - **loaders**: documenten inlezen en splitsen
  - **embedding modellen**: vectoren maken van tekst
  - **vector stores**: index van embeddings voor semantic search
  - **retrievers**: de top-k context ophalen
  - **chains**: prompt en LLM koppelen
- De stappen zijn **dezelfde** als in de notebook, enkel verpakt in componenten.

```python
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = TextLoader("documenten.txt")
docs = loader.load_and_split()

embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embedder)

context = db.similarity_search("Hoe werkt word2vec?", k=3)
```

- Laden, inbedden en doorzoeken in **drie blokken**.

### LangChain versus handmatige code

| | handmatig in de notebook | LangChain |
|---|---|---|
| inlezen / splitsen | functie `chunk_text` | `TextLoader` + splitters |
| embedden | `SentenceTransformer.encode` | `HuggingFaceEmbeddings` |
| index + retriever | cosinus top-k | `FAISS` + `similarity_search` |
| prompt + LLM | `enrich_prompt` | chain |

- LangChain **verpakt** wat je handmatig al deed.

## Best practises (Week 11)

- Gebruik een **document-embedding model** (SBERT) in plaats van enkel het gemiddelde van woorden.
- Kies de juiste **chunkgrootte** en **overlap** (zie de week10-oefeningen).
- Combineer **BM25 + embeddings** voor betere retrieval (hybride).
- Controleer dat het LLM-antwoord **gestaafd** is door de context; weiger bij geen antwoord.

## Kernpunten

- Van woorden naar **documenten**: gemiddelde van woordvectoren of een **document-embedding model** (SBERT).
- **Semantic search** zoekt op betekenis via cosinus en top-k.
- **BM25** zoekt op keywords, met lengtenormalisatie en saturatie; **hybride** combineert beide.
- **RAG** = retrieval (top-k context) + generation (prompt + LLM).
- **LangChain** verpakt de pijplijn in herbruikbare componenten.

