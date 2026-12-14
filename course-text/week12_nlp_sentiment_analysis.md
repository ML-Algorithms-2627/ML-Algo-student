# Week 12 — NLP: Text Classification / Sentiment Analysis

## Herhaling week 11

- **Document-embedding modellen** (SBERT): één vector per document of chunk.
- **Semantic search**: zoekt op betekenis via cosinus similariteit en top-k.
- **BM25** zoekt op keywords, met lengtenormalisatie en saturatie.
- **Hybride zoeken**: BM25 (keywords) + embeddings (betekenis).
- **RAG** = retrieval (top-k context) + generation (prompt + LLM).
- **LangChain** verpakt de pipeline in componenten.

## Sentiment analyse

- De taak om, gegeven een tekst, in te schatten **waar de tekst over gaat**, door er labels op te kleven: **positief** of **negatief**.
- Typevoorbeeld: **reviews van Amazon** — een model voorspelt of zo'n review positief of negatief is.

## Soorten classificatie van tekst

- **Binary class**: 2 klasses, elke tekst valt in 1 van de 2 — voorbeeld: spam/ham.
- **Multiclass**: meer dan 2 klasses, exact 1 klasse.
- **Single-label**: exact 1 label per tekst.
- **Multilabel**: meer dan 2 labels, meerdere per item zijn mogelijk — denk aan 'tags' op sociale media, of topics over een onderwerp.
- Wij focussen op **single-label**.

## Voorbeeld: DBPedia Dataset 2014

- Classificeert encyclopedie-entries met **1 label**.
- De Cambridge-entry krijgt het label **'city'**: *tekst over Cambridge → classifier → label 'city'*.

## Werking

- De classifier neemt een document $(x_1, \dots, x_n)$; $x_i$ is een token, de output is een label $k$.
- De tokens worden omgezet in een **vector**; daarmee rekent de classifier.

## Drie klassieke tekst classifiers

1. **Naive Bayes** (herhaling)
2. **Maximum Entropy Classifier** (= logistic regression)
3. **Support Vector Machine (SVM)** voor tekst

## Naive Bayes (herhaling)

### Conditionele kans

- $P(A|B)$: voorwaardelijke kans — de kans op A als B al is gebeurd: $P(A|B) = \frac{P(A \& B)}{P(B)}$.

### Regel van Bayes

- $P(A|B) = \frac{P(B|A)\,P(A)}{P(B)}$
- In de context van ML: B is de data/feiten, A is een classificatielabel → we willen $P(\text{label} \mid \text{data})$ berekenen.

### Spam voorbeeld: moneytransfer?

- $P(\text{mt} \mid \text{spam}) = 0.4$, $P(\text{mt} \mid \neg \text{spam}) = 0.0001$, $P(\text{spam}) = 0.45$.
- Bayes berekent de kans per label; de classifier kiest het label met de **grootste kans**: spam.

### Meerdere woorden screenen

- Vermenigvuldig de kansen van **elk token**.
- Vergelijk de tellers voor spam en niet-spam; kies het label met de **grootste teller**.

### Bag of Words (BOW)

- De plaats van een woord doet er **niet toe**; je telt wel **hoe vaak** elk woord voorkomt.
- BOW is een soort **embedding**, eenvoudiger dan de cosine-similarity uit les 10 — daar deed de **volgorde** van woorden er wél toe.
- Stroom: *zin → woorden → tellen → BOW-vector*.

### Kansen niet gekend?

- Leer ze zelf uit **vorige emails** met hun label:
  - $P(y=k)$: de verhouding **documenten** met label $k$ (geteld per mail).
  - $P(x_i \mid y=k) = \frac{\#(x_i, y=k)}{\sum_j \#(x_j, y=k)}$ met $\#(x_i, y=k)$ = hoe vaak token $x_i$ in label $k$ voorkomt.
- Let op: deze kans telt **per token (voorkomen)**, niet per mail — de kans dat een willekeurig token uit klasse $k$ gelijk is aan $x_i$. Een woord dat 5× in één mail staat, telt dus 5× mee.

**Werken met een voorbeeld:**

- Training: 10 emails, waarvan **4 spam** en **6 niet-spam**:
  - $P(\text{spam}) = \frac{4}{10} = 0.4$; $P(\neg \text{spam}) = \frac{6}{10} = 0.6$.
- In de 4 spam-mails: samen **100 tokens**, waarvan "gratis" **30×** en "koop" **20×**:
  - $P(\text{gratis} \mid \text{spam}) = \frac{30}{100} = 0.3$; $P(\text{koop} \mid \text{spam}) = \frac{20}{100} = 0.2$.
- Elke kans is gewoon **tellen en delen** → zo schat je ze uit data.
- Let op het verschil in tellen: $P(\text{spam}) = \frac{4}{10}$ telt **mails**; $P(\text{gratis} \mid \text{spam}) = \frac{30}{100}$ telt **tokens**.

### Probleem: nulkansen

- Als $P(x_i \mid y=k) = 0$ wordt het hele product 0.
- Oplossing: tel een klein getal $\delta$ bij — dit heet **Laplace smoothing**:

$$P(x_i \mid y=k) = \frac{\delta + \#(x_i, y=k)}{\sum_j (\delta + \#(x_j, y=k))}$$

- De grootte van $\delta$ wordt bepaald met **cross-validatie**.

**Waarom is dat nodig? Zelfde voorbeeld:**

- Lees $P(\text{crypto} \mid \text{spam})$ als: de kans dat een **willekeurig token** uit een spam-mail het woord "crypto" is — we tellen dus **per token (voorkomen)**, niet per mail.
- In de 4 spam-mails (samen **100 tokens**) stond "crypto" **0 keer** → $P(\text{crypto} \mid \text{spam}) = \frac{0}{100} = 0$.
- Het volledige product wordt dan $0$, ook al lijken de andere woorden op spam.

**Met smoothing $\delta = 1$** (vocabulaire $V = 10$ woorden):

- Noemer: $\sum_j (1 + \#(x_j, \text{spam})) = 100 + 1 \cdot 10 = 110$.
- $P(\text{crypto} \mid \text{spam}) = \frac{1 + 0}{110} \approx 0.009$; $P(\text{gratis} \mid \text{spam}) = \frac{1 + 30}{110} \approx 0.28$.
- Geen nul meer in de teller → het product blijft zinvol, en "crypto" krijgt enkel een klein, reëel kansje.

### Waarom 'naief'?

- De kansen van woorden zijn **niet onafhankelijk**; woorden beïnvloeden elkaar eigenlijk wél.
- In de praktijk werkt de classifier **vrij goed** → daarom negeren we dat.

### Naive Bayes in code

```python
from nltk.classify import NaiveBayesClassifier

naive_bayes_classifier = NaiveBayesClassifier.train(train_set)
# de library verwacht als trainingset tupels: (featureset, label)
```

## Maximum Entropy Classifier (= logistic regression)

### Algemeen

- Features $h = (f_0, f_1, \dots, f_n)$ van de input; BOW is een optie, $f_0 = 1$ per conventie.
- Gewichten $w_i$ per feature, per klasse; inproduct $w_k h$ per klasse $k$.

### Kansen

$$P(y=k \mid h) = \frac{\exp(w_k h)}{\sum_i \exp(w_i h)}$$

- Opnieuw een **softmax** functie.
- Stroom: *features h → gewichten per klasse → inproduct → softmax kansen → label k*.

### Training

- Kies de gewichten zodat de trainingdata **optimaal** past in de kansverdeling:

$$w^* = \arg\max_w \sum_i \log\big(P(y = y_i \mid x_i)\big)$$

  - $y_i$ is het **juiste, gekende** label van tekst $x_i$.
- Achterliggend wordt **gradient descent** gebruikt.

### Waarom de log?

- $\frac{d}{dx}\log f(x) = \frac{1}{f(x)} \cdot \frac{df}{dx}$ (kettingregel voor afgeleiden).
- Als $f(x)$ klein is, vergroot die factor de afgeleide → dat **versnelt gradient descent**.
- Het log maakt van een **product een som**: numeriek stabieler.

### Maximum Entropy in code

- Maximaliseren van de **log-likelihood** = minimaliseren van de **cross-entropy loss**.
- Maximaliseren doe je door de tegengestelde functie te minimaliseren.

## Naive Bayes versus Maximum Entropy

| | Naive Bayes | Maximum Entropy |
|---|---|---|
| **Voordeel** | heel simpel, heel snel, makkelijk interpreteerbaar | redelijk simpel, makkelijk interpreteerbaar, niet 'naief' |
| **Nadeel** | 'naief', BOW kan te simpel zijn | langzamer om te trainen, vectorisatie zelf te doen |

## SVM voor sentiment analysis

- Een SVM kan ook **multiclass** classificatie, niet **multilabel** — zie de SVM-les uit week 2.
- Indien je multilabel wilt: maak voor **elk label een aparte SVM**.
- Basis features:
  - **Bag Of Words**
  - **Bag Of n-grams**: n woorden worden samengenomen als 1 token.
- Stroom: *tekst → Bag of Words / n-grams → SVM*.

## Best practises (Week 12)

- Kies single-label classificatie als elk document exact één label heeft; gebruik multilabel-technieken alleen voor **tagging**.
- Gebruik BOW (of bag-of-n-grams) als features; BOW negeert de woordvolgorde — kies dit **bewust**.
- Voeg smoothing ($\delta$) toe bij Naive Bayes om nulkansen te vermijden.
- Heel simpel en snel? **Naive Bayes**. Meer kwaliteit? **Maximum Entropy of SVM**.

## Kernpunten

- Text classificatie: binary / multiclass / multilabel; hier **single-label**.
- Naive Bayes: generatief, BOW, product met **Laplace-smoothing** $\delta$; 'naief', maar snel en effectief.
- Maximum Entropy = **logistic regression**: softmax, getraind via **log-likelihood**.
- SVM met BOW of bag-of-n-grams als derde klassieke optie.

