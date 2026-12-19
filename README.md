# Visual Anomaly Detection — Industrial Quality Inspection

Projet universitaire (sujet 16) : détecter les anomalies d'images industrielles en apprenant uniquement sur des images normales.

L'application utilise **Next.js / React / TypeScript**, une **API FastAPI**, les modèles Python Scikit-Learn et un suivi **MLflow local**. L'interface Streamlit a été remplacée. Aucun cahier des charges original n'est présent dans le dépôt : la conformité aux quatre phases repose sur le résumé fourni.

## Démarrer

Depuis la racine, avec Python 3.11 et Node.js 20.9 minimum (Node 24 utilisé pour la vérification) :

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
    npm.cmd --prefix app ci
    npm.cmd --prefix app run build
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_services.ps1

Si .venv existe déjà, réutiliser cet environnement. Les artefacts entraînés sont issus de Python **3.11.9** ; leur chargement exige les versions enregistrées. Avec un autre environnement, réentraîner les modèles.

| Service | Adresse |
|---|---|
| Interface Next.js | http://127.0.0.1:3000 |
| Documentation de l'API | http://127.0.0.1:8000/docs |
| MLflow | http://127.0.0.1:5000 |

Le script démarre les trois services en arrière-plan et uniquement sur l'interface locale. Les ports sont configurables avec -WebPort, -ApiPort et -MlflowPort. Les journaux et les identifiants des processus sont dans reports/services/.

Pour arrêter uniquement les processus créés par ce script :

    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/stop_services.ps1

Le script vérifie aussi leur date de création pour éviter de terminer un processus dont l'identifiant aurait été réutilisé.

## Utiliser l'interface

1. Choisir **Analyse locale** pour l’inspection par zones. Les collections **Baseline** et **Validation synthétique** permettent de comparer les anciens modèles.
2. Sélectionner la catégorie réelle de l'objet : bottle, zipper, cable, etc.
3. Importer une image par glisser-déposer ou choisir un exemple MVTec.
4. Lancer l’inspection. En cas d’alerte, les cadres rouges indiquent les zones suspectes estimées par ResNet18.
5. Cliquer sur **Voir de près** ou sur un numéro de zone pour centrer le zoom. Le bouton **Cadre estimé** permet de masquer puis de rétablir le cadrage.
6. Pour un exemple annoté, activer **Contour MVTec** afin de comparer le cadre au contour de référence turquoise. Ce contour reste consultable si le modèle a manqué le défaut. Il n’existe pas pour les images importées.

Les onglets **Résultats** et **Modèles & suivi** permettent de comparer les expériences, filtrer et trier les mesures par catégorie, examiner les paramètres et ouvrir MLflow.

Les scores expriment un écart à la normale. La décision affichée porte sur l’image entière. Pour les exemples MVTec, l’interface indique aussi les défauts manqués et les fausses alertes après l’inspection.

### Interpréter le cadrage

La carte des écarts locaux de ResNet18 sert à isoler jusqu’à six régions dépassant un niveau calibré sur des images normales. Chaque région est délimitée selon son propre pic : un défaut fort ne masque plus un défaut faible. Pour une vis, la transformation géométrique inverse ramène la carte dans le repère de la photo. L’API renvoie les rectangles dans `localization.boxes` avec `x` et `y` au coin supérieur gauche, puis `width` et `height`, en fractions des dimensions de l’image. Le fichier JSON exporté contient ces coordonnées. Un cadre peut inclure du fond, couvrir une partie du défaut ou viser une zone saine.

Pour les collections classiques et la grille spécialisée, le modèle spatial auxiliaire propose un cadrage uniquement après une alerte, si la collection spatiale est installée. Les décisions de la collection choisie restent inchangées. Une mention indique quand le score auxiliaire est sous son propre seuil. Une réponse spatiale uniforme ne produit aucun cadre.

L’interface demande les contours de référence séparément, à la demande et après la prédiction. L’API de prédiction ne reçoit ni l’identifiant MVTec ni le masque. Les annotations n’interviennent ni dans les scores ni dans le cadrage estimé.

Les images importées sont traitées via des fichiers temporaires, sans être ajoutées au dataset ni enregistrées dans MLflow. Les modèles de confiance sont choisis dans les collections du projet ; l'API ne permet pas d'importer un fichier modèle arbitraire.

### Grilles et ruptures locales

La sélection de la catégorie **Grille** dans l'interface active la collection **Grille · Analyse locale** lorsqu'elle est disponible. À 512 × 512 pixels, elle compare les motifs répétés au centre et sur les bords et mesure la forme des mailles avant d'appliquer Isolation Forest et One-Class SVM. Les seuils sont calibrés sur des grilles normales réservées. Les résultats MVTec de cette collection sont exploratoires, car ce test a déjà été consulté.

Pour régénérer les modèles et leurs rapports, exécuter depuis la racine :

    .\.venv\Scripts\python.exe -m src.benchmark --data-root data/raw/mvtec_ad --profile grid_edges --categories grid --height 512 --width 512 --validation-fpr 0.10

### Analyse locale pour les 15 catégories

La collection **Analyse locale** utilise les caractéristiques de trois étages de ResNet18 figé. Chaque catégorie dispose de 150 images normales au maximum. Le détecteur compare chaque zone aux régions normales les plus proches et calibre ses seuils sur les autres normales réservées à la validation. Les trois zones les plus atypiques déterminent le score. Il aligne les vis par leur axe et écarte le fond pour les vis, capsules, comprimés, écrous et noisettes. Sélectionner **Grille** dans la liste des catégories active le détecteur spécialisé sur les mailles.

L'extracteur ResNet18 s'exécute avec OpenCV. Placer les [poids du zoo ONNX](https://huggingface.co/onnxmodelzoo/resnet18-v1-7/blob/e7cb849/resnet18-v1-7.onnx) dans `models/resnet18-v1-7.onnx`. Le programme vérifie leur SHA-256 avant chargement. Pour reconstruire les banques et les rapports à partir des manifestes existants :

    .\.venv\Scripts\python.exe -m src.local_benchmark --spatial --workers 2

Redémarrer les services après la génération des 15 modèles et des rapports dans `models/mvtec_spatial` et `reports/mvtec_spatial`. L’API utilise cette collection en priorité, puis l’ancienne collection `mvtec_local` si elle est disponible. Le test MVTec ayant déjà été consulté, les comparaisons de cette collection sont exploratoires.

### Modèles classiques sur ResNet18

La collection **Classiques + ResNet18** entrane Isolation Forest et One-Class SVM sur l'ampleur des écarts locaux mesurés par le modèle spatial : moyenne des 1, 3, 10, 30 et 100 zones les plus atypiques, et médiane. Elle dépend de `models/mvtec_spatial` et doit être reconstruite après lui. L'option `--profile resnet18` produit la variante « image entière » (réponse maximale de chaque canal) dans `mvtec_resnet`. Ses scores apparaissent aussi sous ceux de l'analyse locale, pour comparaison. Pour la reconstruire dans des dossiers vides :

    .\.venv\Scripts\python.exe -m src.deep_baselines

Le choix du descripteur a utilisé des images de test : ces résultats sont exploratoires.

## Architecture

    visual-anomaly-detection/
    ├── app/                         # Application Next.js
    │   ├── src/app/page.tsx          # Inspection, résultats, modèles et suivi
    │   ├── src/app/InspectionImage.tsx # Cadrage, zoom et comparaison aux annotations
    │   ├── src/app/api/[...path]/    # Proxy serveur vers FastAPI
    │   ├── src/app/globals.css       # Interface responsive
    │   ├── src/lib/types.ts          # Contrats HTTP TypeScript
    │   └── package-lock.json         # Dépendances web figées
    ├── src/
    │   ├── api.py                   # API FastAPI locale
    │   ├── preprocessing.py         # OpenCV : lecture et taille d'image
    │   ├── feature_extraction.py    # HOG + LBP historiques
    │   ├── representation.py        # Représentation enrichie versionnée
    │   ├── dataset.py               # MVTec, splits et manifestes vérifiés
    │   ├── extract_dataset.py       # Extraction contrôlée de l'archive
    │   ├── pipeline.py              # CLI d'extraction de caractéristiques
    │   ├── train.py                 # Apprentissage sur normales uniquement
    │   ├── models.py                # Scores calibrés et persistance
    │   ├── benchmark.py             # Comparaison des 15 catégories
    │   ├── optimization.py          # Sélection sur validation synthétique
    │   ├── refine.py                # Sélection, calibration, puis évaluation
    │   ├── evaluate.py              # Métriques par image
    │   ├── predict.py               # Inférence partagée CLI/API
    │   ├── tracking.py              # Suivi MLflow local
    │   └── reporting.py             # Comparaisons et graphique
    ├── data/raw/                    # Données originales non versionnées
    ├── data/processed/              # Exports générés non versionnés
    ├── models/                      # Bundles par catégorie
    ├── reports/                     # Mesures réelles, essais, audits et figures
    ├── notebooks/
    ├── tests/
    ├── scripts/                     # Démarrage et arrêt des services locaux
    ├── requirements.txt             # Dépendances Python directes
    └── requirements-lock.txt        # Environnement Python validé

Le navigateur appelle seulement les routes /api de Next.js. Le proxy serveur transmet les requêtes à FastAPI ; l'adresse privée du backend n'est pas intégrée au client. Aucun CORS ouvert n'est nécessaire.

Les modèles, données et rapports déjà produits ont été conservés pendant la migration de l'interface.

## Les quatre phases

| Phase | Implémentation |
|---|---|
| Prétraitement | Lecture des images 8 bits avec OpenCV, redimensionnement à 128 × 128 par défaut |
| Caractéristiques | HOG + LBP, ou descripteurs enrichis de texture et couleur |
| Apprentissage | StandardScaler et estimateur ajustés uniquement sur les normales d'entraînement |
| Inférence | Même représentation sauvegardée, score élevé = anomalie, décision si score strictement supérieur au seuil |

Chaque catégorie possède deux modèles indépendants : **Isolation Forest** et **One-Class SVM**. Quinze catégories donnent trente modèles par expérience.

### Représentations

- **baseline** : niveaux de gris avant redimensionnement, HOG + histogramme LBP uniforme, soit 8 110 caractéristiques à 128 × 128.
- **hybrid** : HOG plus grossier, LBP multi-échelle dans plusieurs régions, propriétés GLCM, quantiles d'intensité et statistiques de couleur BGR.
- **sobel** applique un noyau Sobel 3 × 3 sur les deux axes après le redimensionnement en niveaux de gris. HOG utilise la magnitude du gradient et LBP utilise l'image en niveaux de gris. Le profil s'active avec `--profile sobel` dans `src.benchmark`, `src.train` et `src.pipeline`.

La taille d'image et la version du descripteur sont sauvegardées avec les modèles. Les transformations propres à une image n'apprennent aucune statistique sur le test.

La conversion en gris perd les défauts chromatiques ; le redimensionnement peut atténuer les petits défauts et déformer les proportions. Aucune performance industrielle n'est garantie par ces représentations.

## Données et séparation

Télécharger MVTec AD depuis sa [page officielle](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), en respectant ses conditions. Aucun téléchargement automatique n'est effectué.

Arborescence d'une catégorie :

    data/raw/mvtec_ad/bottle/
    ├── train/good/*.png
    ├── test/good/*.png
    ├── test/<type_defaut>/*.png
    └── ground_truth/<type_defaut>/*_mask.png

À partir de l'archive déjà téléchargée :

    .\.venv\Scripts\python.exe -m src.extract_dataset --archive data/raw/mvtec_anomaly_detection.tar.xz --destination data/raw/mvtec_ad

L'extraction conserve l'archive, refuse les chemins dangereux et les liens, et vérifie les fichiers existants sans les remplacer.

Créer un manifeste d'une catégorie :

    .\.venv\Scripts\python.exe -m src.dataset --data-root data/raw/mvtec_ad --category bottle --validation-fraction 0.2 --seed 42 --output reports/bottle_splits.json

Seul train/good est partagé entre entraînement et validation ; le test officiel reste intact. Les masques ne sont jamais indexés comme images d'entrée.

Les manifestes conservent chemins relatifs, étiquettes, splits et empreintes des fichiers et des pixels décodés. Les doublons exacts sont refusés, même au sein d'un split. Les quasi-doublons et les photos différentes d'une même pièce nécessiteraient des contrôles supplémentaires et des métadonnées de lot.

Le rechargement vérifie les empreintes : une image ajoutée, modifiée ou supprimée invalide l'expérience. Les pixels du test sont lus pour cette vérification d'intégrité, sans être utilisés pour l'ajustement des modèles.

Les 3 629 normales d'origine sont réparties en **2 900 pour l'entraînement** et **729 pour la validation**. Le test comporte **1 725 images**, dont 467 normales et 1 258 anomalies.

## Expérience baseline

Lancer les quinze catégories avec les paramètres fixés :

    .\.venv\Scripts\python.exe -u -m src.benchmark --data-root data/raw/mvtec_ad --mlflow

Pour reprendre avec les mêmes paramètres :

    .\.venv\Scripts\python.exe -u -m src.benchmark --data-root data/raw/mvtec_ad --resume --mlflow

Chaque catégorie utilise ses propres scalers, estimateurs et seuils. Les paramètres par défaut sont : 200 arbres, graine 42, SVM RBF avec nu=0.05 et gamma=scale. Le seuil est le quantile empirique higher de niveau 0.95 sur les normales de validation.

La cible nominale de 5 % de fausses alertes n'est pas une garantie sur de nouvelles données. Le paramètre nu du SVM n'est pas le seuil final d'alerte.

## Sélection et calibration séparées

    .\.venv\Scripts\python.exe -u -m src.refine --data-root data/raw/mvtec_ad --mlflow

Ajouter --resume pour reprendre le même protocole interrompu.

Le protocole est figé dans reports/mvtec_refined/run.json :

1. Les estimateurs et scalers apprennent exclusivement sur les normales d'entraînement.
2. Les normales de validation sont séparées par image source : **362 pour la sélection** et **367 pour la calibration**.
3. Rayures, patches de luminosité et copies locales de patches sont générés en mémoire à partir des seules sources de sélection.
4. Douze candidats par catégorie comparent deux profils, deux réglages Isolation Forest et quatre réglages One-Class SVM. Le profil commun maximise la moyenne des meilleures AUROC synthétiques des deux familles.
5. Après la sélection, les seuils sont calibrés exclusivement sur les normales de calibration, avec une cible nominale de **10 %**, contre 5 % pour la baseline.
6. Les sélections des quinze catégories sont sauvegardées avant la première évaluation des modèles affinés.

Les 180 essais synthétiques sont des proxies : une bonne AUROC synthétique ne garantit pas une meilleure détection de vrais défauts. Le test officiel ayant déjà été consulté pendant la baseline, la nouvelle comparaison est **exploratoire**. Les résultats du test ne servent pas à sélectionner de nouveaux réglages dans ce protocole.

## Résultats réellement mesurés

Moyennes non pondérées sur les quinze catégories :

| Expérience | Modèle | AUROC | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| Baseline | Isolation Forest | 0.6517 | 0.8761 | 0.2620 | 0.3792 |
| Baseline | One-Class SVM | 0.7403 | 0.8877 | 0.4000 | 0.5059 |
| Validation synthétique | Isolation Forest | 0.6371 | 0.8298 | 0.3879 | 0.4839 |
| Validation synthétique | One-Class SVM | 0.7015 | 0.8239 | 0.5848 | 0.6609 |

Le rappel et le F1 augmentent, mais la précision et l'AUROC diminuent. Le changement de seuil participe à ce compromis. Certaines catégories se dégradent fortement, notamment screw avec le SVM ; les résultats défavorables sont conservés.

- [Résultats baseline](reports/mvtec_baseline/summary.md)
- [Résultats de la sélection](reports/mvtec_refined/summary.md)
- [Comparaison complète](reports/mvtec_refined/comparison.md)
- [Graphique par catégorie](reports/mvtec_refined/comparison.png)

Les rapports JSON contiennent les scores par image, décisions, seuils et matrices de confusion. Les CSV donnent une ligne par catégorie et modèle.

L'AUROC utilise les scores continus ; précision, rappel et F1 utilisent les seuils figés. Les métriques indéfinies restent null avec une raison ; elles ne sont pas remplacées par zéro. Les moyennes indiquent le nombre de catégories disponibles. Les scores des catégories ne sont pas mélangés dans une AUROC globale.

Cette baseline classique ne constitue pas un système prêt pour le contrôle qualité réel. Un nouveau test indépendant est nécessaire pour confirmer la généralisation. Les masques ne sont pas utilisés et aucune métrique de localisation n'est calculée.

## MLflow

MLflow utilise **mlflow.db** (SQLite) et **mlartifacts/**, localement. Aucun compte cloud n'est requis.

Chaque expérience comprend une exécution principale et trente sous-exécutions : **62 exécutions pour les deux expériences**, dont 60 modèles. Dans Experiments, choisir VAD — Baseline ou VAD — Validation synthétique, puis ouvrir les sous-exécutions par catégorie et modèle.

Sont enregistrés :

- réglages des estimateurs, représentation, effectifs et cible de calibration ;
- métriques réelles test_auroc, test_precision, test_recall et test_f1 ;
- synthetic_validation_auroc, explicitement séparée des métriques réelles ;
- modèles .joblib, rapports, manifestes, versions et empreintes ;
- essais synthétiques, sources, fichier de dépendances et comparaison graphique.

Les bundles sont des artefacts MLflow ; ils ne sont pas des entrées d'un registre distant. Charger uniquement des fichiers de confiance avec src.models.load_bundle.

Exporter les rapports existants sans réentraîner :

    .\.venv\Scripts\python.exe -m src.tracking --report-dir reports/mvtec_baseline --model-dir models/mvtec_baseline --experiment-name "VAD — Baseline"

L'export complet est réutilisé pour les mêmes rapports dans la même expérience.

## API et développement web

Principales routes FastAPI, accessibles via le proxy Next.js :

| Route | Usage |
|---|---|
| GET /api/health | État de l'API |
| GET /api/catalog | Collections et catégories réellement disponibles |
| GET /api/models/{collection}/{category} | Paramètres, seuils et provenance |
| GET /api/results/{collection} | Métriques et lignes des rapports |
| GET /api/examples/{category} | Exemples du test déjà évalué |
| POST /api/predict | Image multipart, collection et catégorie |

Collections : baseline et refined. Limite d'image : 10 Mo. Les images invalides, les catégories inconnues et les chemins hors dataset sont refusés.

Pour développer, lancer dans deux terminaux :

    .\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
    npm.cmd --prefix app run dev

La configuration privée du proxy est décrite dans [app/.env.example](app/.env.example). Les requêtes périmées sont annulées lors d'un changement d'image ou de catégorie pour éviter d'afficher une ancienne décision.

## Vérification

    .\.venv\Scripts\python.exe -m pip check
    .\.venv\Scripts\python.exe -m pytest -q
    npm.cmd --prefix app run typecheck
    npm.cmd --prefix app run build

**147 tests Python réussis**, vérification TypeScript et build Next.js de production réussis. Les tests Python utilisent des images synthétiques ; ils ne garantissent pas les performances industrielles.

Le contrôle HTTP de bout en bout a envoyé une vraie image zipper à travers Next.js puis FastAPI et retrouvé exactement les scores sauvegardés, pour les deux expériences. Les trente lignes de résultats de chaque expérience et les soixante modèles du catalogue ont été contrôlés.

La vérification visuelle automatisée du navigateur était indisponible dans l'environnement de travail ; le rendu reste à examiner manuellement dans le navigateur. Deux avertissements de dépréciation de dépendances (Starlette/httpx et MLflow/SQLAlchemy) sont non bloquants.

Pour l'inférence CLI :

    .\.venv\Scripts\python.exe -m src.predict --model models/mvtec_refined/zipper.joblib --image data/raw/mvtec_ad/zipper/test/good/000.png

Pour entraîner et évaluer les modèles Sobel sur les 15 catégories MVTec AD :

    .\.venv\Scripts\python.exe -m src.benchmark --data-root data/raw/mvtec_ad --profile sobel

Les modèles sont enregistrés dans `models/mvtec_sobel` et les rapports dans `reports/mvtec_sobel`. Exemple de prédiction avec le modèle `bottle` :

    .\.venv\Scripts\python.exe -m src.predict --model models/mvtec_sobel/bottle.joblib --image data/raw/mvtec_ad/bottle/test/good/000.png

Les données et les artefacts générés sont exclus du suivi par .gitignore. Les sources des expériences initiales conservées dans MLflow reflètent leur environnement d'origine ; la migration Next.js ne réentraîne ni ne modifie les modèles.
