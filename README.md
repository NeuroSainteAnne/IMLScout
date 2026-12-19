# IML-Scout

Estimation de l'**âge** et du **sexe** à partir des deux **scouts** (topogrammes / mis-en-place) d'un scanner corps entier : une vue de **face** et une vue de **profil**. Le modèle a été entraîné sur des scanners **post-mortem** (PMCT) ; voir [Acquisition des images d'entraînement](#acquisition-des-images-dentraînement). L'outil produit :

- une **image de synthèse JPEG** : les deux scouts avec les cartes Grad-CAM (zones utilisées par le réseau), la distribution de l'âge probable avec son intervalle à 95 %, et le sexe prédit ;
- un fichier **JSON** avec tous les résultats chiffrés ;
- en option, la synthèse au format **DICOM** (Secondary Capture rattachée à l'étude d'origine), pour la renvoyer vers un PACS ou Orthanc.

> ⚠️ Outil d'aide à l'expertise. Les résultats sont des estimations statistiques et doivent être interprétés par un professionnel.

## Sommaire

- [Installation](#installation)
- [Modèles](#modèles)
- [Acquisition des images d'entraînement](#acquisition-des-images-dentraînement)
- [Utilisation en ligne de commande](#utilisation-en-ligne-de-commande)
- [Résultats](#résultats)
- [Utilisation depuis Python](#utilisation-depuis-python)
- [Configuration](#configuration)
- [Fonctionnement](#fonctionnement)
- [Tests](#tests)
- [Différences avec le module Orthanc d'origine](#différences-avec-le-module-orthanc-dorigine)
- [Référence](#référence)

## Installation

Python 3.9 ou plus récent.

```bash
git clone https://github.com/NeuroSainteAnne/IMLScout.git
cd IMLScout
git lfs pull                      # récupère les fichiers du modèle (voir plus bas)
python -m venv .venv
source .venv/bin/activate         # Windows : .venv\Scripts\activate
```

Sur une machine sans GPU, installez d'abord la version CPU de PyTorch, beaucoup plus légère :

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Puis installez IML-Scout :

```bash
pip install -e .
```

La commande `imlscout` est alors disponible (équivalent : `python -m imlscout`).

> Si l'import de `cv2` échoue avec une erreur `libGL.so.1` (serveur sans interface graphique), remplacez OpenCV par sa version sans interface :
> `pip uninstall -y opencv-python && pip install opencv-python-headless`

## Modèles

Deux fichiers sont nécessaires, à placer dans le dossier [`models/`](models/) :

| Fichier | Contenu |
|---|---|
| `models/iml-scout-model.pth` | réseau Inception v3 ([timm](https://github.com/huggingface/pytorch-image-models), PyTorch) qui prédit l'âge et le sexe à partir d'un scout |
| `models/iml-scout-quantilemodel.pkl` | 999 régressions quantiles linéaires (`QuantileRegressor` de scikit-learn) donnant la distribution de l'âge réel pour un âge prédit |

Ces fichiers sont gros : ils sont suivis par **Git LFS** (configuré dans [`.gitattributes`](.gitattributes)). Pour les ajouter au dépôt :

```bash
git lfs install
cp /chemin/vers/iml-scout-model.pth /chemin/vers/iml-scout-quantilemodel.pkl models/
git add models/*.pth models/*.pkl
git commit -m "Ajout des modèles"
git push
```

Si vous clonez le dépôt sans Git LFS, les fichiers récupérés ne sont que des « pointeurs » : IML-Scout le détecte et vous demande de lancer `git lfs pull`.

Vous pouvez aussi garder les modèles ailleurs et indiquer leur chemin avec `--model` / `--quantile-model`, les variables d'environnement `IMLSCOUT_MODEL` / `IMLSCOUT_QUANTILE_MODEL`, ou un fichier de configuration.

> 🔒 Les fichiers `.pth` et `.pkl` sont des fichiers *pickle* : les charger exécute du code. Ne chargez que des fichiers de confiance.
> Si le modèle a été entraîné sur des données de patients, préférez un dépôt **privé**.

Versions vérifiées avec les modèles actuels : PyTorch 2.16, timm 1.0.32, scikit-learn 1.10. Le réseau est sauvegardé comme un modèle *timm* complet : `timm` doit être installé (il fait partie des dépendances). Les régressions quantiles ont été sauvegardées avec scikit-learn 1.2.2 ; comme ce sont de simples modèles linéaires, leurs prédictions sont identiques avec les versions récentes (vérifié), et l'avertissement de version de scikit-learn est donc masqué.

## Acquisition des images d'entraînement

Le modèle a été entraîné sur des **scouts corps entier de scanners post-mortem (PMCT)** (voir l'[article](#référence)), acquis sur deux scanners General Electric Medical Systems (Buc, France) :

| Période | Scanner | Détecteurs | Longueur d'exploration |
|---|---|---|---|
| jusqu'en juillet 2023 | LightSpeed VCT | 64 | 170 cm |
| à partir d'août 2023 | Revolution EVO | 64 | 200 cm |

Les paramètres d'acquisition sont identiques sur les deux machines :

| Paramètre | Vue de face | Vue de profil |
|---|---|---|
| Tension | 120 kV | 120 kV |
| Courant | 10 mA | 20 mA |

Conséquences pour l'utilisation :

- les résultats ne sont validés que pour des scouts **corps entier** acquis dans ces conditions. Sur d'autres scanners ou constructeurs, avec d'autres paramètres (kV, mA), sur des scouts partiels (thorax ou abdomen seuls) ou chez des sujets vivants, les performances ne sont pas connues : interprétez les résultats avec prudence ;
- la normalisation par percentiles du prétraitement atténue les différences de dose et de contraste entre acquisitions, mais ne les supprime pas ;
- la sélection automatique des scouts (`--dicom-dir`) utilise en priorité les balises privées GE `(0027,1050)`/`(0027,1051)` présentes sur ces scanners pour retenir le scout le plus long ; pour les autres constructeurs, elle se rabat sur `Rows × PixelSpacing`.

## Utilisation en ligne de commande

### Deux scouts donnés explicitement

```bash
imlscout --frontal scout_face.dcm --lateral scout_profil.dcm --output resultats/
```

### Un dossier DICOM d'une étude (sélection automatique)

```bash
imlscout --dicom-dir /chemin/vers/etude/ --output resultats/ --dicom
```

IML-Scout parcourt le dossier, garde les images dont l'`ImageType` contient `LOCALIZER`, détermine la vue (face / profil) d'après `ImageOrientationPatient` et retient, pour chaque vue, le scout le plus long (balises privées GE `(0027,1050)`/`(0027,1051)`, sinon `Rows × PixelSpacing`). Le dossier doit contenir **une seule étude**.

> ⚠️ **Utilisez les scouts DICOM d'origine**, tels qu'envoyés par le scanner (par exemple exportés depuis Orthanc), et non des copies exportées d'un PACS ou d'une visionneuse. Le cadrage de l'image influence fortement le résultat : sur deux cas réels, des fichiers dont le corps apparaissait 3 à 6 % plus petit ont décalé l'âge prédit de 2 à 6 ans, alors que les DICOM reçus par Orthanc redonnaient exactement les résultats du module d'origine. En cas de doute, comparez les fichiers avec [`scripts/diagnostic.py`](#diagnostic--comparer-deux-installations).

### Formats d'entrée acceptés

| Format | Remarque |
|---|---|
| DICOM | format recommandé (données brutes du scanner) |
| PNG / TIFF 16 bits | conserve la dynamique ; l'image doit être orientée tête en haut |
| JPEG / PNG 8 bits | accepté, mais la perte de dynamique peut dégrader le résultat |
| `.npy` | tableau NumPy 2D, tête en haut |

### Options

| Option | Rôle |
|---|---|
| `-f`, `--frontal` | scout de face |
| `-l`, `--lateral` | scout de profil |
| `-d`, `--dicom-dir` | dossier DICOM d'une étude, à la place de `-f`/`-l` |
| `-o`, `--output` | dossier de sortie (défaut : dossier courant) |
| `--prefix` | préfixe des fichiers produits (défaut : PatientID, ou nom du fichier de face) |
| `--dicom` | écrit aussi la synthèse en DICOM (entrées DICOM uniquement) |
| `--no-gradcam` | sans cartes Grad-CAM (plus rapide) |
| `--json` | affiche le résultat complet en JSON |
| `-c`, `--config` | fichier de configuration JSON |
| `--model`, `--quantile-model` | chemins des fichiers du modèle |
| `--device` | `cpu` (défaut), `cuda`, `cuda:0` ou `auto` |
| `-v`, `--verbose` | messages détaillés |

Exemple de sortie console :

```text
Age estimé : 42.8 ans (IC 95 % : 31 - 56)
Sexe estimé : Femme (probabilité élevée >95%)
JPEG  : resultats/123456_imlscout.jpg
DICOM : resultats/123456_imlscout.dcm
JSON  : resultats/123456_imlscout.json
```

Le code de retour est `0` en cas de succès, `1` en cas d'erreur (fichier introuvable, scout manquant…).

## Résultats

### Image de synthèse (`<prefix>_imlscout.jpg`, 800 × 600 px)

- **à gauche** : scouts de face et de profil normalisés, avec les cartes Grad-CAM superposées : **bleu** = zones utilisées pour l'âge, **rouge** = zones utilisées pour le sexe. Sous chaque vue : l'âge (bleu) et le sexe (rouge) prédits par cette vue seule ;
- **en haut à droite** : densité de l'âge probable ; la zone colorée est l'intervalle à 95 % ;
- **en bas à droite** : sexe prédit et niveau de probabilité.

### Fichier JSON (`<prefix>_imlscout.json`)

```json
{
  "version": "1.0.0",
  "age": {
    "estimate": 42.83,
    "ci95": [31.0, 56.0],
    "frontal": 41.9,
    "lateral": 44.2
  },
  "sex": {
    "prediction": "F",
    "confidence": "high",
    "probability": 98.7,
    "strict": "F",
    "text": "Femme (probabilité élevée >95%)",
    "score": 4.2934,
    "score_frontal": 3.1,
    "score_lateral": 3.4
  },
  "warnings": [],
  "inputs": {"frontal": "...", "lateral": "...", "patient_id": "123456"},
  "outputs": {"jpeg": "...", "dicom": "...", "json": "..."}
}
```

| Champ | Signification |
|---|---|
| `age.estimate` | âge estimé (années) = `AgeLRF × âge_face + AgeLRP × âge_profil` |
| `age.ci95` | intervalle à 95 % (quantiles 2,5 % et 97,5 % des régressions quantiles), borné à [0, 100] |
| `sex.prediction` | `F`, `M`, ou `I` (zone indéterminée) |
| `sex.confidence` | `high`, `low`, ou `null` si indéterminé |
| `sex.probability` | probabilité (%) du sexe prédit (sigmoïde du score) |
| `sex.strict` | `F` ou `M` seulement si la probabilité est élevée, sinon `I` (correspond au code utilisé dans le nom des fichiers de contrôle du module d'origine) |
| `sex.score` | score combiné = `SexLRF × score_face + SexLRP × score_profil` (> 0 : femme, < 0 : homme) |
| `warnings` | avertissements : vues inversées (d'après l'orientation DICOM), scout trop court… |

### DICOM (`--dicom`)

Secondary Capture RVB placée dans la **même étude** que les scouts (mêmes patient et `StudyInstanceUID`), dans une nouvelle série : `SeriesNumber = 1001 + numéro de série du scout`, `SeriesDescription = "IML-SCOUT - " + description du scout`. Le fichier peut être envoyé au PACS, par exemple avec `storescu` (DCMTK) ou l'API REST d'Orthanc :

```bash
curl -X POST http://localhost:8042/instances --data-binary @resultats/123456_imlscout.dcm
```

## Utilisation depuis Python

```python
from imlscout import IMLScout, load_config, render_synthesis, save_jpeg

scout = IMLScout(load_config())          # charge les modèles une seule fois
analysis = scout.analyze("face.dcm", "profil.dcm")

p = analysis.prediction
print(p.age, p.age_ci95_low, p.age_ci95_high)
print(p.sex, p.sex_confidence, p.sex_text)
print(p.to_dict())                       # même contenu que le JSON

image = render_synthesis(analysis)       # PIL.Image
save_jpeg(image, "synthese.jpg")
```

`analyze()` accepte des chemins de fichiers, des objets `ScoutImage` ou des tableaux NumPy 2D. Pour un dossier DICOM : `frontal, lateral = imlscout.find_scouts("etude/")`.

### Intégration dans Orthanc (module OAI)

Le module d'origine peut déléguer tout le calcul à ce paquet :

```python
from imlscout import IMLScout, ScoutImage, load_config, render_synthesis, synthesis_to_dicom

class IMLScoutModule:
    def __init__(self, config):
        # config = contenu de oai_imlscout.json (mêmes noms de paramètres)
        self.scout = IMLScout(load_config(overrides=config))

    def synthesis(self, ds_face, ds_profil):
        analysis = self.scout.analyze(ScoutImage(ds_face.pixel_array, dataset=ds_face),
                                      ScoutImage(ds_profil.pixel_array, dataset=ds_profil))
        image = render_synthesis(analysis)
        return synthesis_to_dicom(image, ds_face), analysis.prediction
```

## Configuration

Les paramètres par défaut sont ceux du module d'origine. Pour les modifier, copiez [`config.example.json`](config.example.json) et passez-le avec `--config`. Le fichier `oai_imlscout.json` d'Orthanc est accepté tel quel (commentaires `//` compris ; les clés propres à OAI sont ignorées). Dans un fichier de configuration, les chemins relatifs des modèles sont relatifs au fichier.

| Paramètre | Défaut | Rôle |
|---|---|---|
| `imlscoutmodel` | `models/iml-scout-model.pth` | réseau |
| `quantilemodel` | `models/iml-scout-quantilemodel.pkl` | régressions quantiles |
| `AgeLRF`, `AgeLRP` | 0.624940, 0.376669 | poids de l'âge face / profil |
| `SexLRF`, `SexLRP` | 0.836406, 0.500140 | poids du score de sexe face / profil |
| `threshold_F_weak` | 2.3 | score ≥ seuil : femme (probabilité basse) |
| `threshold_F_strong` | 3.5 | score ≥ seuil : femme (probabilité élevée) |
| `threshold_M_weak` | 0.0 | score ≤ seuil : homme (probabilité basse) |
| `threshold_M_strong` | -1.01 | score ≤ seuil : homme (probabilité élevée) |
| `global_mean`, `global_std` | -0.3948, 0.7056 | standardisation des images (statistiques d'entraînement) |
| `minimal_row_number` | 100 | en dessous de ce nombre de lignes, le scout est jugé trop court (avertissement) |

Entre `threshold_M_weak` et `threshold_F_weak` (0 < score < 2,3), le sexe est **indéterminé**.

Ordre de priorité : options de la ligne de commande > variables d'environnement > fichier de configuration > valeurs par défaut.

## Fonctionnement

1. **Prétraitement** de chaque scout (identique à l'entraînement, voir [`preprocessing.py`](src/imlscout/preprocessing.py)) :
   - normalisation par percentiles : 5ᵉ percentile → -1, 95ᵉ percentile → +1 ;
   - mise à l'échelle dans un cadre de **1024 × 256** pixels (lignes × colonnes), puis remplissage (valeur du 5ᵉ percentile) ou recadrage centré ;
   - écrêtage à [-5, 5] puis standardisation (`global_mean`, `global_std`).
2. **Réseau** Inception v3 (timm) à une entrée (niveaux de gris) et deux sorties : âge et score de sexe (logit). Les deux vues sont prédites séparément puis combinées par les poids `AgeLR*` / `SexLR*`.
3. **Intervalle d'âge** : les régressions quantiles (999 quantiles) donnent la distribution de l'âge réel sachant l'âge prédit ; l'intervalle à 95 % va du quantile 2,5 % au quantile 97,5 %, et la courbe affichée en est une estimation par noyau. Les quantiles étant ajustés séparément, deux quantiles voisins peuvent légèrement se croiser (moins de 0,5 an entre 30 et 60 ans, jusqu'à 4-5 ans aux âges extrêmes) ; le calcul est conservé tel quel, comme dans le module d'origine.
4. **Sexe** : le score combiné est comparé aux quatre seuils ; la probabilité affichée est la sigmoïde du score.
5. **Grad-CAM** sur les couches `Mixed_6e`, `Mixed_7a`, `Mixed_7b`, `Mixed_7c` pour visualiser les régions déterminantes.

Durée indicative sur CPU (4 cœurs) : 5 à 10 secondes par patient, Grad-CAM compris ; le chargement des modèles n'a lieu qu'une fois par processus.

## Structure du dépôt

```text
iml-scout/
├── models/                   # fichiers du modèle (Git LFS)
├── src/imlscout/
│   ├── cli.py                # ligne de commande
│   ├── config.py             # paramètres et lecture de la configuration
│   ├── loading.py            # lecture des scouts, sélection automatique en DICOM
│   ├── preprocessing.py      # prétraitement des images
│   ├── model.py              # chargement des modèles, prédiction, Grad-CAM
│   ├── synthesis.py          # image de synthèse
│   └── dicom_export.py       # export DICOM Secondary Capture
├── scripts/diagnostic.py     # comparaison de deux installations
├── tests/                    # tests (avec un réseau aléatoire, sans les vrais modèles)
├── config.example.json
└── pyproject.toml
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

Les tests n'ont pas besoin des vrais modèles : ils utilisent un réseau Inception v3 timm aléatoire et de fausses régressions quantiles de même structure. Si les vrais modèles sont présents dans `models/`, `tests/test_real_model.py` vérifie en plus leur chargement et leur cohérence (ces tests sont ignorés en CI, où les fichiers LFS ne sont pas téléchargés). Ils vérifient notamment que le prétraitement donne exactement le même résultat que le code d'origine. Ils sont lancés automatiquement par GitHub Actions à chaque push ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

### Diagnostic : comparer deux installations

Si deux machines donnent des résultats différents pour les mêmes scouts, lancez sur chacune, avec les mêmes fichiers :

```bash
python scripts/diagnostic.py --model /chemin/iml-scout-model.pth face.dcm profil.dcm
```

Le script affiche les versions des bibliothèques, l'empreinte SHA-256 du modèle, les caractéristiques DICOM et une empreinte des pixels de chaque scout (avant et après prétraitement), et les sorties brutes du réseau. Il ne nécessite pas d'installer IML-Scout (seulement numpy, scikit-image, pydicom, torch et timm) et fonctionne avec pydicom 2 ou 3. La première ligne qui diffère indique la cause.

Vérifié : avec les mêmes entrées, l'ancienne pile du serveur (Python 3.10, torch 2.1.2, timm 0.9.12, scikit-image 0.22, pydicom 2.3, numpy 1.26) et une pile récente (Python 3.13, torch 2.16, timm 1.0.32, scikit-image 0.26, pydicom 3.0, numpy 2.5) donnent un prétraitement identique au bit près et les mêmes sorties du réseau.

## Différences avec le module Orthanc d'origine

Les calculs (prétraitement, combinaison, seuils, intervalle d'âge, image) sont identiques. Changements :

- **autonome** : plus de dépendance à Orthanc ni au module `tools` ; utilisable en ligne de commande ou comme bibliothèque ;
- **compatibilité PyTorch ≥ 2.6** : `torch.load(..., weights_only=False)`, sans quoi le modèle ne se charge plus ;
- **fuite mémoire corrigée** : les figures matplotlib n'étaient jamais fermées (problème dans un serveur qui tourne en continu) ; l'image est maintenant dessinée sans l'état global de `pyplot` ;
- **pas d'état partagé** entre deux analyses (`self.saved_scout`), ce qui évite de mélanger deux patients en cas d'appels concurrents ;
- `autorescale` : priorité des opérateurs `and`/`or` corrigée et valeur `256` codée en dur remplacée par la cible (sans effet avec les paramètres utilisés) ;
- division par zéro évitée sur une image uniforme ; erreur explicite si les modèles sont absents ou si Git LFS n'a pas été utilisé ;
- la sélection automatique des scouts accepte des orientations DICOM approximatives (tolérance de 0,1) et n'exige plus les balises privées GE ;
- avertissements si les vues semblent inversées ou si un scout est trop court ;
- Grad-CAM calculé en 2 passes au lieu de 4 (même résultat) ;
- sorties supplémentaires : JSON, DICOM au choix.

## Référence

Le modèle et sa validation sont décrits dans l'article suivant ; merci de le citer si vous utilisez IML-Scout :

> Provost C, Richard M-E, Delabarde T, Hmeydia G, Le Berre A, Ben Hassen W, Naggara O, Hamza L, Ludes B, Oppenheim C, Benzakoun J. **Age and sex estimation using post-mortem CT scout view.** *International Journal of Legal Medicine*. 2026;140(4):2349-2362. https://doi.org/10.1007/s00414-026-03772-7

Le fichier [`CITATION.cff`](CITATION.cff) active aussi le bouton **« Cite this repository »** de GitHub, qui fournit cette référence aux formats APA et BibTeX.

```bibtex
@article{Provost_2026,
  title     = {Age and sex estimation using post-mortem CT scout view},
  author    = {Provost, Corentin and Richard, Marie-Edith and Delabarde, Tania and Hmeydia, Ghazi
               and Le Berre, Alice and Ben Hassen, Wagih and Naggara, Olivier and Hamza, Lilia
               and Ludes, Bertrand and Oppenheim, Catherine and Benzakoun, Johanna},
  journal   = {International Journal of Legal Medicine},
  volume    = {140},
  number    = {4},
  pages     = {2349--2362},
  year      = {2026},
  publisher = {Springer},
  doi       = {10.1007/s00414-026-03772-7}
}
```
