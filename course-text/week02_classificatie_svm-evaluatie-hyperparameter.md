# Week 2 — Classificatie deel 2: Support Vector Machines

## Herhaling KNN

- **Voordeel**: zeer snelle training (lazy learner — enkel data opslaan).
- **Nadeel**: bij grote datasets **trage classificatie**, omdat er veel berekend moet worden voor een nieuw datapunt.

> Vandaag bekijken we een classifier die **trager traint**, maar **zeer snel classificeert**: de SVM.

## Large margin classification

- **Startprobleem**: lineair separabele data (twee klassen, bv. gele en blauwe bloemen). We willen die klassen onderscheiden met een **lineaire** scheiding — dat betekent later **heel snelle classificatie**.
- Eerst stel je de vraag: is de data **lineair separeerbaar?**
  - **Ja** → de lineaire classifier (SVM) volstaat.
  - **Nee** → dan hebben we **kernels** nodig (later in de les).
- Voor lineair separabele data zijn er **veel mogelijke scheidingslijnen** — welke is de beste?
- **"Beste" optie**: de scheiding tussen de twee uiterste cases zo **groot mogelijk** maken — *large margin classification*. Dit lukt helaas niet altijd (zie soft margin).

```python
from sklearn.svm import SVC

svm_clf = SVC(kernel="linear", C=0.25)
svm_clf.fit(X, y)
```

- De marge wordt bepaald door enkel de punten **op de rand** — de **support vectors**.

### Decision boundary weergeven (ter illustratie)

```python
def plot_svc_decision_boundary(svm_clf, xmin, xmax):
    w = svm_clf.coef_[0]
    b = svm_clf.intercept_[0]
    # Op het beslissingsvlak: w0*x0 + w1*x1 + b = 0
    # => x1 = -w0/w1 * x0 - b/w1
    x0 = np.linspace(xmin, xmax, 200)
    decision_boundary = -w[0] / w[1] * x0 - b / w[1]
    margin = 1/w[1]
    gutter_up = decision_boundary + margin
    gutter_down = decision_boundary - margin
    svs = svm_clf.support_vectors_
    plt.plot(x0, decision_boundary, "k-", linewidth=2, zorder=-2)
    plt.plot(x0, gutter_up, "k--", linewidth=2, zorder=-2)
    plt.plot(x0, gutter_down, "k--", linewidth=2, zorder=-2)
    plt.scatter(svs[:, 0], svs[:, 1], s=180, facecolors='#AAA', zorder=-1)
```

> Code ter **illustratie**, niet te kennen — mag je altijd gebruiken indien nodig.

## Soft-margin classification

- Bij niet-separabele data is perfect scheiden **niet mogelijk** — we zoeken een **compromis**:
  - een zo **breed mogelijke marge**, en
  - zo **weinig mogelijke "overtredingen"** van die marge.
- Die afweging wordt gestuurd door de parameter **C**: hoe kleiner C, hoe meer fouten worden getolereerd.

| C | Marge | Fouten getolereerd | Risico |
|---|-------|--------------------|--------|
| klein | breed | veel | underfitting |
| groot | smal | weinig | overfitting |

> Kies **C** via **cross-validatie**, niet "op het gevoel".

## Niet-lineaire data: kernels

- Voorbeeld: de *moons*-dataset — **2 categorieën**, **niet separabel**, maar er zit wel **structuur** in.
- **Poging 1**: lineair SVM → duidelijk **geen goede fit**.
- **Poging 2**: lineair SVM + **polynomiale features** — er worden nieuwe **kolommen** toegevoegd (feature engineering, bv. polynomen tot de 3e graad) → betere fit.
- **Poging 3**: SVM met **similariteitsfuncties** — we kijken naar punten die 'dicht bij mekaar liggen' (bv. de Gaussische RBF) → nog beter.
- **Doel van de kernel**: zorgen dat de dataset in een **hogere dimensie** wél separabel is. Concreet voor de moons-dataset: je wil minstens **één extra dimensie** zodat er nu wél een **lineaire scheiding** (een vlak) gemaakt kan worden. Eens de kernel gekozen, doet de classifier **zelf al het andere werk**: hij werkt dan alsof hij een lineaire classifier in hogere dimensie is.
- **Kernel trick**: efficiënter omdat de kernel (een non-lineaire operator) **niet uitgerekend** wordt, maar enkel de **inproducten** tussen die features — dankzij geavanceerde wiskunde kan dit efficiënt gebeuren.

### Wanneer SVM gebruiken?

- **Niet-lineaire datasets** — in de praktijk is bijna niets "vanzelf" lineair.
- **Niet al te grote datasets**.
- Ze zijn onderhevig aan **scaling** — gebruik zeker een `StandardScaler`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

svm_clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1))
```

## Evaluatie van modellen

| | Regressie | Classificatie |
|---|---|---|
| Standaard | $R^2$ | Cross-validatie |
| Fouten | MAE / MSE / RMSE | Confusion matrix (zeker bij scheve labelverdeling), Precision, Recall, F1 |
| Aandachtspunt | geen specifieke | multilabel classificatie en labelverdeling |

- **Cross-validation (K-fold)**: de data wordt in $K$ delen gesplitst; elk deel doet één keer dienst als testset, het gemiddelde over de $K$ folds geeft een **robuuste evaluatie**. Zie ook `scikit-learn.org/stable/modules/cross_validation.html`.
- **Confusion matrix**: toont per klasse het **echte label (rij)** en het **voorspelde label (kolom)** — je ziet meteen of een bepaalde klasse slechter voorspeld wordt. In het ideale geval bevat de **diagonaal** zoveel mogelijk data. Zie ook `en.wikipedia.org/wiki/Confusion_matrix`.
- **Precisie**: $P = \frac{TP}{TP + FP}$ — van alles wat we positief noemden, hoeveel was terecht?
- **Recall**: $R = \frac{TP}{TP + FN}$ — van alle echt positieven, hoeveel vonden we?
- **F1-score**: $F_1 = \frac{2PR}{P + R}$ — een harmonisch gemiddelde van beide.

## Hyperparameters & Pipelines

- **GridSearchCV / RandomizedSearchCV**: automatisch de **beste waarde van parameters** vinden — in ons geval 'C':

```python
param_grid = {'C': [0.001, 0.01, 0.1, 1, 10, 100]}
grid_search = GridSearchCV(svm_clf, param_grid, cv=5, scoring='accuracy')
```

- De GridSearchCV moet je daarna **fitten op je data**; de beste parameters vind je in het `best_estimator_`-object:

```python
grid_search.fit(X_train, y_train)
grid_search.best_estimator_
```

- **Niet-numerieke data** (labels, categorieën — geen onderling verband): gebruik **One-Hot encoding** en vervang de categorieën door de geëncodeerde kolommen:

```python
from sklearn.preprocessing import OneHotEncoder
enc = OneHotEncoder(handle_unknown='ignore', sparse=False, drop='first')
encoded_categorical = enc.fit_transform(X_categorical)
```

> Dit kan ook direct met een **preprocessor** in een pipeline.

- **Pipelines**: scalen, train-test split, model trainen, grid search, … kan allemaal in één `Pipeline` gestoken worden, zodat preprocessing en model **altijd dezelfde stappen** doorlopen — het voorkomt ook **data leakage**.

## Best practises (Week 2)

- **Schaal je data (StandardScaler) vóór SVM** — SVM's zijn onderhevig aan scaling.
- Stem C af via (Grid/Randomized)SearchCV met cross-validatie; lage C = toleranter, hoge C = meer overfitting-risico.
- Gebruik Pipelines zodat preprocessing en model altijd dezelfde stappen doorlopen (voorkomt data leakage).
- Evalueer classificatie met confusion matrix + precision/recall/F1, niet enkel accuracy, zeker bij scheve labels.
- Encode categorische features met One-Hot encoding (met `handle_unknown='ignore'`).

## Kernpunten

- SVM zoekt de grootst mogelijke marge; soft margin (C) tolereert overtredingen.
- Kernels maken niet-lineaire data lineair separabel in hogere dimensie, efficiënt via de kernel trick.
- Evaluatie: R²/MAE/MSE/RMSE voor regressie; confusion matrix, precision/recall/F1, cross-validatie voor classificatie.
- One-Hot encoding + Pipelines zijn standaardgereedschap voor realistische datasets.